"""Reference-clip selection: the cleanest, most expressive 5–15 s utterance.

Zero-shot TTS (GPT-SoVITS / F5 / CosyVoice) copies prosody, cadence *and*
recording artefacts from its reference clip, so the anchor must be clean,
full-band, continuous speech with natural pitch movement.

Scoring is two-stage: cheap signal statistics rank every candidate, then
pYIN pitch tracking (slow) runs only on the top few.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rvau.pipeline.common import Span
from rvau.pipeline.slicer import frame_energy_db

PITCH_TOP_K = 24


@dataclass
class ClipFeatures:
    snr_db: float
    clip_ratio: float
    rolloff_hz: float
    longest_pause_s: float
    speech_ratio: float
    duration_s: float
    f0_std_semitones: float | None = None
    voiced_ratio: float | None = None
    median_f0_hz: float | None = None


@dataclass
class ScoredClip:
    source: str
    span: Span
    features: ClipFeatures
    score: float
    parts: dict[str, float] = field(default_factory=dict)
    slice_files: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"source": self.source, "start": round(self.span.start, 3),
                "end": round(self.span.end, 3), "score": round(self.score, 4),
                "parts": {k: round(v, 3) for k, v in self.parts.items()},
                "features": asdict(self.features), "slice_files": self.slice_files}


def _ramp(x: float, lo: float, hi: float) -> float:
    """0 at lo, 1 at hi, clamped (works for hi < lo too)."""
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _stft_power(audio: np.ndarray, n_fft: int = 2048, hop: int = 1024) -> np.ndarray:
    if audio.size < n_fft:
        audio = np.pad(audio, (0, n_fft - audio.size))
    n = 1 + (audio.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = audio.astype(np.float64)[idx] * np.hanning(n_fft)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (frames, bins)


def speech_bandwidth_hz(audio: np.ndarray, sr: int, n_fft: int = 2048) -> float:
    """Highest frequency where speech frames stand >= 6 dB above the noise floor.

    A plain spectral roll-off rewards hiss (noise is full-band); comparing
    loud frames against the quietest frames measures *usable* bandwidth, so
    phone-band or MP3-lowpassed sources score low and noisy ones don't cheat.
    """
    p = _stft_power(audio, n_fft)
    frame_e = p.sum(axis=1)
    order = np.argsort(frame_e)
    k = max(1, len(order) // 20)
    noise = p[order[:k]].mean(axis=0)
    speech = p[order[len(order) // 2:]].mean(axis=0)
    # Smooth over ~200 Hz so single harmonics don't decide the edge.
    w = max(1, int(200 / (sr / n_fft)))
    kernel = np.ones(w) / w
    noise = np.convolve(noise, kernel, mode="same")
    speech = np.convolve(speech, kernel, mode="same")
    ok = (speech > 4.0 * noise) & (speech > speech.max() * 1e-7)
    if not ok.any():
        return 0.0
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    return float(freqs[np.flatnonzero(ok).max()])


def basic_features(audio: np.ndarray, sr: int) -> ClipFeatures:
    e = frame_energy_db(audio, sr)
    speech_level = float(np.percentile(e, 90))
    # Noise floor from the quietest 3 % of 10 ms frames (breaths, gaps
    # between words); utterances are mostly speech, so p10 would be speech.
    floor = float(np.percentile(e, 3))
    active = e > speech_level - 25.0
    # Longest run of inactive frames = longest internal pause.
    longest = 0
    run = 0
    for a in active:
        run = 0 if a else run + 1
        longest = max(longest, run)
    return ClipFeatures(
        snr_db=speech_level - floor,
        clip_ratio=float(np.mean(np.abs(audio) >= 0.999)),
        rolloff_hz=speech_bandwidth_hz(audio, sr),
        longest_pause_s=longest * 0.01,
        speech_ratio=float(np.mean(active)),
        duration_s=audio.size / sr,
    )


def pitch_features(audio: np.ndarray, sr: int) -> tuple[float, float, float]:
    """(F0 std in semitones, voiced ratio, median F0) via pYIN at 16 kHz."""
    import librosa
    import soxr

    y = soxr.resample(audio, sr, 16_000) if sr != 16_000 else audio
    f0, voiced, _ = librosa.pyin(y, fmin=60.0, fmax=700.0, sr=16_000,
                                 frame_length=1024, hop_length=160)
    vf = f0[voiced & np.isfinite(f0)]
    if vf.size < 20:
        return 0.0, float(np.mean(voiced)), 0.0
    semis = 12 * np.log2(vf / np.median(vf))
    # Trim octave errors before measuring spread.
    semis = semis[np.abs(semis) < 12]
    return float(np.std(semis)), float(np.mean(voiced)), float(np.median(vf))


def score_features(f: ClipFeatures) -> tuple[float, dict[str, float]]:
    parts = {
        "snr": _ramp(f.snr_db, 15.0, 50.0),
        "bandwidth": _ramp(f.rolloff_hz, 4_000.0, 11_000.0),
        "no_clipping": _ramp(f.clip_ratio, 1e-3, 0.0),
        "continuity": _ramp(f.longest_pause_s, 1.5, 0.4) * _ramp(f.speech_ratio, 0.45, 0.75),
        # Ideal 7–12 s: long enough for cadence, short enough for TTS prompts.
        "duration": min(_ramp(f.duration_s, 5.0, 7.0), _ramp(f.duration_s, 15.0, 12.0)),
    }
    weights = {"snr": 0.30, "bandwidth": 0.15, "no_clipping": 0.10, "continuity": 0.15,
               "duration": 0.10}
    if f.f0_std_semitones is not None:
        # Monotone (<1 st) reads flat; >6 st is usually shouting or tracking errors.
        parts["expressivity"] = min(_ramp(f.f0_std_semitones, 1.0, 3.5),
                                    _ramp(f.f0_std_semitones, 8.0, 6.0))
        parts["voicing"] = _ramp(f.voiced_ratio or 0.0, 0.3, 0.6)
        weights["expressivity"] = 0.15
        weights["voicing"] = 0.05
    total_w = sum(weights.values())
    return sum(parts[k] * w for k, w in weights.items()) / total_w, parts


@dataclass(frozen=True)
class Candidate:
    source: str          # dataset-relative id of the source recording
    audio_path: Path     # pre-normalisation clean vocal stem
    span: Span
    slice_files: tuple[str, ...]


def build_candidates(slices: list[tuple[str, Path, Span, str]], min_s: float = 5.0,
                     max_s: float = 15.0, max_join_gap_s: float = 0.6) -> list[Candidate]:
    """Single slices >= min_s plus adjacent pairs/triples forming 5–15 s.

    ``slices`` items: (source id, stem path, span, slice filename), in time order
    per source.
    """
    out: list[Candidate] = []
    by_src: dict[str, list[tuple[Path, Span, str]]] = {}
    for src, path, span, name in slices:
        by_src.setdefault(src, []).append((path, span, name))
    for src, items in by_src.items():
        items.sort(key=lambda t: t[1].start)
        for i in range(len(items)):
            path, first, _ = items[i]
            end = first.end
            names: list[str] = []
            for j in range(i, min(i + 3, len(items))):
                if j > i and items[j][1].start - end > max_join_gap_s:
                    break
                end = items[j][1].end
                names.append(items[j][2])
                dur = end - first.start
                if dur > max_s:
                    break
                if dur >= min_s:
                    out.append(Candidate(src, path, Span(first.start, end), tuple(names)))
    return out


def rank_candidates(cands: list[Candidate], top_k_pitch: int = PITCH_TOP_K,
                    with_pitch: bool = True) -> list[ScoredClip]:
    scored: list[tuple[ScoredClip, np.ndarray, int]] = []
    for c in cands:
        with sf.SoundFile(str(c.audio_path)) as f:
            sr = f.samplerate
            a, b = c.span.to_frames(sr)
            f.seek(a)
            audio = f.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
        feats = basic_features(audio, sr)
        s, parts = score_features(feats)
        scored.append((ScoredClip(c.source, c.span, feats, s, parts, list(c.slice_files)),
                       audio, sr))
    scored.sort(key=lambda t: t[0].score, reverse=True)
    if with_pitch:
        for clip, audio, sr in scored[:top_k_pitch]:
            std, vr, med = pitch_features(audio, sr)
            clip.features.f0_std_semitones = std
            clip.features.voiced_ratio = vr
            clip.features.median_f0_hz = med
            clip.score, clip.parts = score_features(clip.features)
        head = sorted((t[0] for t in scored[:top_k_pitch]), key=lambda c: c.score, reverse=True)
        return head + [t[0] for t in scored[top_k_pitch:]]
    return [t[0] for t in scored]
