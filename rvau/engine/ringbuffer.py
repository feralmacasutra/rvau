"""Single-producer / single-consumer float32 ring buffer for audio threads.

No locks: the producer only advances ``_w`` and the consumer only advances
``_r``. Each is a Python int replaced in one bytecode store (atomic under
the GIL), and the data region is written *before* the index is published,
so the consumer never sees a half-written block. That keeps the PortAudio
callback free of anything that can block (locks, allocation-heavy work).

Indices are monotonic counters (never wrapped), so "full" and "empty"
are unambiguous: fill = _w - _r.
"""

from __future__ import annotations

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._w = 0  # total samples ever written   (producer-owned)
        self._r = 0  # total samples ever read      (consumer-owned)
        self._clear_req = 0  # producer-side request; consumer applies it
        self._clear_seen = 0
        self._skip_total = 0  # producer-side: samples the consumer should skip
        self._skip_done = 0   # consumer-side
        self.overflows = 0   # samples dropped because the buffer was full
        self.underruns = 0   # read calls that had to pad with silence

    # ---------------------------------------------------------------- state
    @property
    def fill(self) -> int:
        return self._w - self._r

    @property
    def free(self) -> int:
        return self.capacity - self.fill

    # ---------------------------------------------------------------- producer
    def write(self, data: np.ndarray, drop_oldest: bool = False) -> int:
        """Append samples. If full: drop the *new* tail (default) or, with
        ``drop_oldest``, keep only the newest ``capacity`` samples (used for
        the mic input so a stalled consumer resumes on fresh audio)."""
        x = np.asarray(data, dtype=np.float32).ravel()
        n = x.size
        if n == 0:
            return 0
        if n > self.capacity:
            self.overflows += n - self.capacity
            x = x[-self.capacity:]
            n = self.capacity
        free = self.free
        if n > free:
            if drop_oldest:
                # Ask the consumer to skip ahead; we never move _r ourselves.
                self.request_skip(n - free)
            else:
                self.overflows += n - free
                x = x[:free]
                n = free
                if n == 0:
                    return 0
        start = self._w % self.capacity
        first = min(n, self.capacity - start)
        self._buf[start:start + first] = x[:first]
        if first < n:
            self._buf[:n - first] = x[first:]
        self._w += n  # publish
        return n

    def request_skip(self, n: int) -> None:
        """Any thread: ask the consumer to drop the n oldest samples (latency trim)."""
        if n > 0:
            self._skip_total += n

    def request_clear(self) -> None:
        """Producer/any thread: ask the consumer to discard everything buffered."""
        self._clear_req += 1

    # ---------------------------------------------------------------- consumer
    def _apply_requests(self) -> None:
        if self._clear_req != self._clear_seen:
            self._clear_seen = self._clear_req
            self._r = self._w
        pending = self._skip_total - self._skip_done
        if pending:
            self._skip_done += pending
            skip = min(pending, self.fill)
            self.overflows += skip
            self._r += skip

    def read_into(self, out: np.ndarray, pad: bool = True) -> int:
        """Fill ``out`` (1-D float32). Returns samples actually read; the rest
        is zero-filled when ``pad`` (an underrun)."""
        self._apply_requests()
        want = out.size
        n = min(want, self.fill)
        if n:
            start = self._r % self.capacity
            first = min(n, self.capacity - start)
            out[:first] = self._buf[start:start + first]
            if first < n:
                out[first:n] = self._buf[:n - first]
            self._r += n
        if n < want and pad:
            out[n:] = 0.0
            self.underruns += 1
        return n

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        self.read_into(out, pad=True)
        return out

    def read_exact(self, n: int) -> np.ndarray | None:
        """Consumer: return exactly n samples, or None if not yet available."""
        self._apply_requests()
        if self.fill < n:
            return None
        out = np.empty(n, dtype=np.float32)
        self.read_into(out, pad=False)
        return out

    def discard(self, n: int) -> int:
        """Consumer: drop up to n buffered samples (drift correction)."""
        self._apply_requests()
        n = min(n, self.fill)
        self._r += n
        return n
