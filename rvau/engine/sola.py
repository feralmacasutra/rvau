"""Real-time block conversion with SOLA (Synchronized Overlap-Add).

Every hop the model re-converts a window = [left context | block | crossfade
| search] and returns at least ``block + crossfade + search`` output samples.
Consecutive outputs overlap, but neural vocoders do not reproduce the
overlap sample-exactly: phase drifts by a few ms between calls. Naïve
concatenation clicks; a plain crossfade at a fixed position comb-filters.

SOLA fixes both: the tail kept from the previous hop (``sola_buffer``) is
slid across the first ``crossfade + search`` samples of the new output, the
offset with maximum *normalised* cross-correlation is chosen, and the two
are blended there with an equal-amplitude sin² crossfade. Onsets after
silence fade in; offsets drain the kept tail instead of cutting it.

Latency contributed here = block + crossfade + search (the model must look
that far back to produce an aligned overlap).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class LiveModel(Protocol):
    """A streaming voice-conversion model running at the bus sample rate."""

    name: str

    def realloc(self, block: int, extra: int, crossfade: int, search: int) -> None:
        """Prepare buffers. All sizes are in bus-rate samples."""

    def infer(self, block: np.ndarray) -> np.ndarray:
        """Push one input block; return >= block+crossfade+search output samples."""

    def reset_context(self) -> None:
        """Forget history (called when the noise gate closes)."""

    def set_params(self, pitch: int, index_rate: float, formant: float) -> None: ...

    def close(self) -> None: ...


def sin2_windows(n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    fade_in = np.sin(0.5 * np.pi * t) ** 2
    return fade_in.astype(np.float32), (1.0 - fade_in).astype(np.float32)


class SolaStream:
    def __init__(self, block: int, crossfade: int, search: int) -> None:
        if crossfade <= 0 or block <= 0 or search < 0:
            raise ValueError("block and crossfade must be > 0, search >= 0")
        self.block, self.crossfade, self.search = block, crossfade, search
        self.fade_in, self.fade_out = sin2_windows(crossfade)
        self._ones = np.ones(crossfade, dtype=np.float64)
        self.sola_buffer = np.zeros(crossfade, dtype=np.float32)
        self._tail_remaining = 0
        self.last_offset = 0

    @property
    def needed(self) -> int:
        return self.block + self.crossfade + self.search

    def find_offset(self, audio: np.ndarray) -> int:
        """argmax over k in [0, search] of <a[k:k+C], buf> / ||a[k:k+C]||."""
        seg = audio[: self.crossfade + self.search].astype(np.float64)
        ref = self.sola_buffer.astype(np.float64)
        num = np.correlate(seg, ref, mode="valid")                     # len search+1
        den = np.sqrt(np.convolve(seg * seg, self._ones, mode="valid") + 1e-8)
        return int(np.argmax(num / den))

    def process(self, audio: np.ndarray) -> np.ndarray:
        a = np.asarray(audio, dtype=np.float32)
        if a.size < self.needed:
            a = np.pad(a, (0, self.needed - a.size))
        onset = not np.any(self.sola_buffer)
        offset = 0 if onset else self.find_offset(a)
        self.last_offset = offset
        a = a[offset:]
        out = a[: self.block].copy()
        cf = self.crossfade
        if onset:
            out[:cf] *= self.fade_in
        else:
            out[:cf] = out[:cf] * self.fade_in + self.sola_buffer * self.fade_out
        self.sola_buffer = a[self.block: self.block + cf].copy()
        self._tail_remaining = cf
        return out

    def silence(self) -> np.ndarray:
        """Output for a gated block: drain the held tail once, then zeros."""
        out = np.zeros(self.block, dtype=np.float32)
        if self._tail_remaining:
            start = self.crossfade - self._tail_remaining
            n = min(self.block, self._tail_remaining)
            out[:n] = self.sola_buffer[start:start + n] * self.fade_out[start:start + n]
            self._tail_remaining -= n
        if not self._tail_remaining:
            self.sola_buffer[:] = 0.0
        return out


@dataclass
class LiveConfig:
    sample_rate: int = 48_000
    block_ms: float = 80.0
    extra_ms: float = 200.0       # left context the model sees (not output latency)
    crossfade_ms: float = 20.0
    search_ms: float = 12.0
    gate_db: float = -50.0        # noise gate threshold (input RMS, dBFS)
    gate_hold_ms: float = 250.0   # keep converting this long after speech drops

    def frames(self, ms: float) -> int:
        return int(round(self.sample_rate * ms / 1000.0))

    @property
    def block(self) -> int:
        # Multiple of 10 ms keeps 16 kHz feature hops aligned for RVC/Seed-VC.
        hop = self.sample_rate // 100
        return max(hop, (self.frames(self.block_ms) // hop) * hop)

    @property
    def algorithmic_latency_ms(self) -> float:
        return 1000.0 * (self.block + self.frames(self.crossfade_ms) +
                         self.frames(self.search_ms)) / self.sample_rate


@dataclass
class BlockStats:
    input_db: float
    gate_open: bool
    infer_ms: float
    sola_offset: int


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


class LiveConverter:
    """Noise gate + model + SOLA. Call ``process`` once per block from ONE thread."""

    def __init__(self, model: LiveModel, config: LiveConfig | None = None) -> None:
        self.model = model
        self.cfg = config or LiveConfig()
        c = self.cfg
        self.block = c.block
        self.sola = SolaStream(self.block, c.frames(c.crossfade_ms), c.frames(c.search_ms))
        model.realloc(self.block, c.frames(c.extra_ms), self.sola.crossfade, self.sola.search)
        self._hold_left = 0
        self._gate_was_open = False
        self.infer_ms_avg = 0.0

    def set_gate(self, gate_db: float) -> None:
        self.cfg.gate_db = gate_db

    def process(self, block: np.ndarray) -> tuple[np.ndarray, BlockStats]:
        if block.size != self.block:
            raise ValueError(f"expected {self.block} samples, got {block.size}")
        level = rms_db(block)
        if level >= self.cfg.gate_db:
            self._hold_left = self.cfg.frames(self.cfg.gate_hold_ms)
        else:
            self._hold_left = max(0, self._hold_left - self.block)
        gate_open = level >= self.cfg.gate_db or self._hold_left > 0
        if not gate_open:
            if self._gate_was_open:
                self.model.reset_context()
            self._gate_was_open = False
            return self.sola.silence(), BlockStats(level, False, 0.0, 0)
        self._gate_was_open = True
        t0 = time.perf_counter()
        y = self.model.infer(block)
        dt = (time.perf_counter() - t0) * 1000.0
        self.infer_ms_avg = dt if self.infer_ms_avg == 0 else 0.9 * self.infer_ms_avg + 0.1 * dt
        out = self.sola.process(y)
        return out, BlockStats(level, True, dt, self.sola.last_offset)


class PassthroughModel:
    """Identity 'conversion' with the same windowing as a real model.

    Used for the Bypass-with-identical-latency mode, for testing the router
    without a GPU, and as a reference: SOLA over it reproduces the input
    exactly, delayed by crossfade + search.
    """

    name = "passthrough"

    def __init__(self) -> None:
        self._hist = np.zeros(1, dtype=np.float32)
        self._need = 1

    def realloc(self, block: int, extra: int, crossfade: int, search: int) -> None:
        self._need = block + crossfade + search
        self._hist = np.zeros(extra + self._need, dtype=np.float32)

    def infer(self, block: np.ndarray) -> np.ndarray:
        n = block.size
        self._hist[:-n] = self._hist[n:]
        self._hist[-n:] = block
        return self._hist[-self._need:].copy()

    def reset_context(self) -> None:
        self._hist[:] = 0.0

    def set_params(self, pitch: int, index_rate: float, formant: float) -> None: ...

    def close(self) -> None: ...
