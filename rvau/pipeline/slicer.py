"""Turn clean-speech spans into 3–10 s training utterances.

Long spans are cut at the quietest point (pauses, breaths) inside the
allowed window, never mid-word on a fixed grid. Short tails are merged
back or rebalanced so nothing useful is thrown away.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from rvau.pipeline.common import Span, intersect_spans, merge_spans, subtract_spans

ENERGY_HOP_S = 0.01
ENERGY_WIN_S = 0.03


@dataclass
class SliceConfig:
    min_s: float = 3.0
    max_s: float = 10.0
    target_s: float = 7.0          # preferred cut point when energy is flat
    overlap_guard_s: float = 0.15  # extra margin removed around overlapped speech
    join_gap_s: float = 0.35       # gaps shorter than this are bridged before slicing


def frame_energy_db(audio: np.ndarray, sr: int, hop_s: float = ENERGY_HOP_S,
                    win_s: float = ENERGY_WIN_S) -> np.ndarray:
    """Short-time RMS in dBFS, one value per hop."""
    hop = max(1, int(sr * hop_s))
    win = max(hop, int(sr * win_s))
    if audio.size < win:
        return np.array([20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-9)], dtype=np.float64)
    n = 1 + (audio.size - win) // hop
    # Cumulative-sum RMS: O(N), no strided copies, fine for 10-minute spans.
    sq = np.concatenate(([0.0], np.cumsum(audio.astype(np.float64) ** 2)))
    starts = np.arange(n) * hop
    rms = np.sqrt((sq[starts + win] - sq[starts]) / win)
    return np.asarray(20 * np.log10(rms + 1e-9))


def split_span(span: Span, energy_db: np.ndarray, cfg: SliceConfig,
               hop_s: float = ENERGY_HOP_S) -> list[Span]:
    """Split one span. ``energy_db`` covers exactly this span from its start."""
    if span.duration < cfg.min_s:
        return []
    if span.duration <= cfg.max_s:
        return [span]

    cuts: list[float] = []  # offsets (s) relative to span.start
    pos = 0.0
    total = span.duration
    while total - pos > cfg.max_s:
        lo = pos + cfg.min_s
        hi = min(pos + cfg.max_s, total - cfg.min_s)
        if hi <= lo:
            # Remainder can't be split into two legal parts: split evenly.
            hi = lo = pos + (total - pos) / 2
        cut = _quietest(energy_db, lo, hi, pos + cfg.target_s, hop_s)
        cuts.append(cut)
        pos = cut

    bounds = [0.0, *cuts, total]
    return [Span(span.start + a, span.start + b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)
            if b - a >= cfg.min_s - 1e-6]


def _quietest(energy_db: np.ndarray, lo: float, hi: float, prefer: float, hop_s: float) -> float:
    i0 = max(0, int(lo / hop_s))
    i1 = min(len(energy_db), max(i0 + 1, int(hi / hop_s)))
    if i1 <= i0:
        return lo
    seg = energy_db[i0:i1]
    # Within 3 dB of the minimum counts as "equally quiet"; among those pick
    # the frame closest to the preferred length for evenly sized clips.
    quiet = np.flatnonzero(seg <= seg.min() + 3.0)
    times = (quiet + i0) * hop_s
    return float(times[np.argmin(np.abs(times - prefer))])


def clean_speech_spans(vad: list[Span], target: list[Span] | None, overlaps: list[Span],
                       cfg: SliceConfig) -> list[Span]:
    """VAD ∩ target speaker − (overlapped speech ± guard)."""
    speech = merge_spans(vad, max_gap=cfg.join_gap_s)
    if target is not None:
        speech = intersect_spans(speech, merge_spans(target, max_gap=cfg.join_gap_s))
    guarded = [Span(max(0.0, o.start - cfg.overlap_guard_s), o.end + cfg.overlap_guard_s)
               for o in overlaps]
    return subtract_spans(speech, guarded)


def plan_slices(audio_path: Path, spans: list[Span], cfg: SliceConfig) -> list[Span]:
    """Compute final utterance spans by reading only the needed audio."""
    out: list[Span] = []
    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        for sp in spans:
            if sp.duration < cfg.min_s:
                continue
            if sp.duration <= cfg.max_s:
                out.append(sp)
                continue
            a, b = sp.to_frames(sr)
            f.seek(a)
            audio = f.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
            out.extend(split_span(sp, frame_energy_db(audio, sr), cfg))
    return out
