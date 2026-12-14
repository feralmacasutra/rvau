"""Silero VAD over arbitrarily long files.

The isolated vocal track is read from disk in windows (default 10 min) at
16 kHz with a small overlap, so memory stays flat for multi-hour inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from rvau.pipeline.common import (
    CancelToken,
    IngestError,
    ProgressFn,
    Span,
    import_failure,
    merge_spans,
    null_progress,
)

VAD_SR = 16_000


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 300      # pauses shorter than this stay inside one utterance
    speech_pad_ms: int = 80        # keep consonant onsets / breath tails
    window_s: float = 600.0
    overlap_s: float = 5.0


def read_mono_resampled(path: Path, start_s: float, dur_s: float, target_sr: int) -> np.ndarray:
    """Read [start, start+dur) from a WAV/FLAC, downmix and resample."""
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        f.seek(min(int(start_s * sr), f.frames))
        data = f.read(int(dur_s * sr), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if sr != target_sr and mono.size:
        mono = soxr.resample(mono, sr, target_sr, quality="HQ")
    return np.ascontiguousarray(mono, dtype=np.float32)


class SileroVad:
    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad
        except Exception as exc:  # ImportError, or OSError from a DLL
            raise IngestError(import_failure("silero-vad", exc)) from exc
        self._torch: Any = torch
        self._get_ts = get_speech_timestamps
        # ONNX variant: ~2x faster on CPU and keeps the GPU free for separation.
        self._model = load_silero_vad(onnx=True)

    def detect_array(self, audio_16k: np.ndarray) -> list[Span]:
        c = self.config
        ts = self._get_ts(
            self._torch.from_numpy(audio_16k), self._model, sampling_rate=VAD_SR,
            threshold=c.threshold, min_speech_duration_ms=c.min_speech_ms,
            min_silence_duration_ms=c.min_silence_ms, speech_pad_ms=c.speech_pad_ms,
            return_seconds=False,
        )
        return [Span(t["start"] / VAD_SR, t["end"] / VAD_SR) for t in ts]

    def detect_file(self, path: Path, progress: ProgressFn = null_progress,
                    cancel: CancelToken | None = None, stage: str = "vad") -> list[Span]:
        duration = sf.info(str(path)).duration
        c = self.config
        spans: list[Span] = []
        start = 0.0
        while start < duration:
            if cancel is not None:
                cancel.raise_if_cancelled()
            win = min(c.window_s + c.overlap_s, duration - start)
            audio = read_mono_resampled(path, start, win, VAD_SR)
            self._model.reset_states()
            for s in self.detect_array(audio):
                spans.append(Span(s.start + start, s.end + start))
            progress(stage, min(1.0, (start + win) / duration), "Detecting speech")
            start += c.window_s
        # Overlapping windows produce duplicate/abutting spans: merge them.
        return merge_spans(spans, max_gap=c.min_silence_ms / 1000.0)
