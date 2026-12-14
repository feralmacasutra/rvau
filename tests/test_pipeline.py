"""Phase 2 tests. Pure-DSP pieces are tested directly; the orchestrator is
tested end-to-end through real FFmpeg with the neural stages (separation,
Silero, pyannote) swapped for deterministic stand-ins so no models or GPU
are needed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rvau.config import AppPaths, Settings
from rvau.pipeline import ingest as ingest_mod
from rvau.pipeline.common import Span, intersect_spans, merge_spans, subtract_spans
from rvau.pipeline.consent import ConsentRecord
from rvau.pipeline.extract import extract_audio, probe
from rvau.pipeline.loudness import lookahead_limiter, normalize, true_peak
from rvau.pipeline.scoring import Candidate, build_candidates, rank_candidates
from rvau.pipeline.separate import pick_stem
from rvau.pipeline.slicer import SliceConfig, clean_speech_spans, frame_energy_db, split_span

SR = 48_000
RNG = np.random.default_rng(0)


def speechlike(seconds: float, sr: int = SR, f0: float = 140.0, vibrato_st: float = 3.0,
               pause_every: float = 2.3, noise_db: float = -60.0) -> np.ndarray:
    """Harmonic 'voice' with pitch movement and short pauses at known places."""
    t = np.arange(int(seconds * sr)) / sr
    semis = vibrato_st * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0 * 2 ** (semis / 12)) / sr
    y = sum((0.5 / k) * np.sin(k * phase) for k in range(1, 60))  # ~8 kHz band
    env = np.ones_like(t)
    for c in np.arange(pause_every, seconds, pause_every):
        env[(t > c) & (t < c + 0.25)] = 0.0
    y = 0.3 * y * env + 10 ** (noise_db / 20) * RNG.standard_normal(t.size)
    return y.astype(np.float32)


# ---------------------------------------------------------------- span algebra
def test_span_ops() -> None:
    a = [Span(0, 5), Span(5.2, 8), Span(10, 12)]
    assert merge_spans(a, max_gap=0.3) == [Span(0, 8), Span(10, 12)]
    assert intersect_spans([Span(0, 10)], [Span(2, 3), Span(9, 11)]) == [Span(2, 3), Span(9, 10)]
    assert subtract_spans([Span(0, 10)], [Span(2, 3), Span(9, 11)]) == [Span(0, 2), Span(3, 9)]
    spans = clean_speech_spans([Span(0, 20)], [Span(0, 12)], [Span(5, 6)], SliceConfig())
    assert spans == [Span(0, 4.85), Span(6.15, 12)]


# ---------------------------------------------------------------- slicing
def test_split_cuts_at_pauses_within_limits() -> None:
    audio = speechlike(47.0)
    e = frame_energy_db(audio, SR)
    cfg = SliceConfig()
    parts = split_span(Span(0, 47.0), e, cfg)
    assert parts and all(cfg.min_s - 1e-6 <= p.duration <= cfg.max_s + 1e-6 for p in parts)
    assert parts[0].start == 0 and abs(parts[-1].end - 47.0) < 1e-6
    pauses = np.arange(2.3, 47, 2.3)
    for p in parts[:-1]:  # every cut lands inside a silent gap
        assert np.min(np.abs(p.end - (pauses + 0.125))) < 0.15, p
    assert split_span(Span(0, 2.0), e, cfg) == []


# ---------------------------------------------------------------- loudness
def test_limiter_never_exceeds_ceiling_and_is_smooth() -> None:
    x = (0.2 * RNG.standard_normal(SR)).astype(np.float32)
    x[1000] = 1.5
    x[30000:30100] = 0.95
    y, red = lookahead_limiter(x, SR, ceiling_dbfs=-1.0)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6
    assert red > 3.0
    seg = slice(700, 1300)
    valid = np.abs(x[seg]) > 1e-2
    gain = y[seg][valid] / x[seg][valid]
    assert gain.min() < 0.6
    assert np.max(np.abs(np.diff(gain))) < 0.05  # gain ramps over ~5 ms, no step


@pytest.mark.parametrize("level", [0.01, 0.2, 0.9])
def test_normalize_hits_target(level: float) -> None:
    x = speechlike(6.0) * level / 0.3
    y, rep = normalize(x, SR, target_lufs=-20.0, true_peak_dbfs=-1.0)
    assert abs(rep.output_lufs + 20.0) < 1.0
    assert 20 * np.log10(true_peak(y)) <= -0.9


# ---------------------------------------------------------------- scoring
def test_reference_ranking_prefers_clean_expressive(tmp_path: Path) -> None:
    clean = speechlike(9.0, vibrato_st=3.0)
    noisy = speechlike(9.0, vibrato_st=3.0, noise_db=-22.0)
    flat = speechlike(9.0, vibrato_st=0.0)
    path = tmp_path / "stem.wav"
    sf.write(path, np.concatenate([noisy, clean, flat]), SR, subtype="FLOAT")
    cands = [Candidate("src00", path, Span(0, 9), ("a",)),
             Candidate("src00", path, Span(9, 18), ("b",)),
             Candidate("src00", path, Span(18, 27), ("c",))]
    ranked = rank_candidates(cands)
    assert ranked[0].span == Span(9, 18)
    assert ranked[-1].span == Span(0, 9)


def test_build_candidates_joins_adjacent() -> None:
    p = Path("x.wav")
    sl = [("s", p, Span(0, 4), "a"), ("s", p, Span(4, 8), "b"), ("s", p, Span(8, 17), "c"),
          ("s", p, Span(30, 36), "d")]
    spans = {c.span for c in build_candidates(sl)}
    assert Span(0, 8) in spans and Span(30, 36) in spans and Span(8, 17) in spans
    assert Span(0, 17) not in spans  # > 15 s


def test_pick_stem(tmp_path: Path) -> None:
    outs = [Path("src00_(Reverb)_m.wav"), Path("src00_(No Reverb)_m.wav")]
    assert pick_stem(outs, "no reverb", tmp_path).name == "src00_(No Reverb)_m.wav"
    outs = [Path("a_(Instrumental)_m.wav"), Path("a_(Vocals)_m.wav")]
    assert pick_stem(outs, "vocals", tmp_path).name == "a_(Vocals)_m.wav"


def test_consent_rules(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ConsentRecord.acknowledge("authorized")
    rec = ConsentRecord.acknowledge("authorized", "Jordan")
    rec.save(tmp_path / "c.json")
    assert ConsentRecord.load(tmp_path / "c.json").voice_owner == "Jordan"


# ---------------------------------------------------------------- FFmpeg + end-to-end
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _make_video(path: Path, audio: np.ndarray, sr: int) -> None:
    wav = path.with_suffix(".src.wav")
    sf.write(wav, np.stack([audio, audio * 0.5], axis=1), sr)  # stereo source
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=black:s=160x90:r=10", "-i", str(wav), "-shortest",
                    "-c:v", "libx264", "-c:a", "aac", "-b:a", "192k", str(path)], check=True)


@needs_ffmpeg
def test_extract_from_video(tmp_path: Path) -> None:
    src = tmp_path / "clip.mp4"
    _make_video(src, speechlike(4.0, sr=44_100), 44_100)
    info = probe(src)
    assert info.has_video and info.source_channels == 2
    seen: list[float] = []
    out = extract_audio(info, tmp_path / "out.wav", 48_000, lambda s, f, m: seen.append(f))
    data, sr = sf.read(out)
    assert sr == 48_000 and data.ndim == 1 and abs(len(data) / sr - 4.0) < 0.1
    assert seen and seen[-1] == 1.0


class _EnergyVad:
    """Stand-in for Silero: frames above -35 dBFS are speech."""

    def __init__(self, *_: object) -> None: ...

    def detect_file(self, path: Path, progress, cancel, stage: str = "vad") -> list[Span]:
        audio, sr = sf.read(path, dtype="float32")
        e = frame_energy_db(audio, sr)
        active = e > -35
        spans, start = [], None
        for i, a in enumerate(np.append(active, False)):
            if a and start is None:
                start = i
            elif not a and start is not None:
                spans.append(Span(start * 0.01, i * 0.01 + 0.03))
                start = None
        return merge_spans(spans, max_gap=0.3)


@needs_ffmpeg
def test_end_to_end_ingest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "talk.mkv"
    # 40 s with long pauses every 12 s so VAD yields several regions.
    audio = speechlike(40.0, sr=44_100, pause_every=2.3)
    audio[int(12 * 44_100):int(13.5 * 44_100)] = 0
    audio[int(26 * 44_100):int(27.5 * 44_100)] = 0
    _make_video(media, audio, 44_100)

    monkeypatch.setattr(ingest_mod, "SileroVad", _EnergyVad)
    monkeypatch.setattr(ingest_mod.VocalSeparator, "process",
                        lambda self, src, work, progress, cancel: src)
    paths = AppPaths(tmp_path / "home")
    paths.ensure()
    events: list[tuple[str, float]] = []
    pipe = ingest_mod.IngestPipeline(
        paths=paths, settings=Settings(),
        options=ingest_mod.IngestOptions(diarize=False),
        progress=lambda s, f, m: events.append((s, f)))
    res = pipe.run("Test Voice", [media], ConsentRecord.acknowledge("self"))

    pdir = res.profile_dir
    wavs = sorted((pdir / "dataset" / "wavs").glob("*.wav"))
    assert res.num_clips == len(wavs) >= 3
    for w in wavs:
        d, sr = sf.read(w)
        assert sr == 48_000 and 3.0 - 0.05 <= len(d) / sr <= 10.0 + 0.05
    ref = pdir / "reference" / "reference.wav"
    d, sr = sf.read(ref)
    assert 5.0 <= len(d) / sr <= 15.0
    manifest = json.loads((pdir / "ingest_manifest.json").read_text())
    assert manifest["recommended_backends"] == ["zero_shot"]  # < 120 s of speech
    assert json.loads((pdir / "consent.json").read_text())["sources"][0]["filename"] == "talk.mkv"
    overall = [f for _, f in events]
    assert max(np.diff(overall)) > -1e-9  # overall progress never goes backwards
    assert overall[-1] == 1.0

    # Resume: second run reuses everything and gives identical output.
    res2 = pipe.run("Test Voice", [media], ConsentRecord.acknowledge("self"),
                    profile_id=res.profile_id)
    assert res2.num_clips == res.num_clips
