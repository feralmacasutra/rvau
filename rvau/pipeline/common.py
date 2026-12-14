"""Shared types for the ingest pipeline: time spans, progress, cancellation."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass

# progress(stage, fraction 0..1 within that stage, human message)
ProgressFn = Callable[[str, float, str], None]


def null_progress(stage: str, fraction: float, message: str) -> None:
    return None


def import_failure(dist: str, exc: BaseException) -> str:
    """User-facing text for a failed import: missing package vs. broken install."""
    import importlib.metadata as md  # noqa: PLC0415

    try:
        version = md.version(dist)
    except md.PackageNotFoundError:
        return f"{dist} is not installed. Double-click setup_windows.cmd (or run setup_env.py)."
    return (f"{dist} {version} is installed but failed to load: {type(exc).__name__}: {exc}. "
            "Run the health check on the System page for the fix.")


class IngestError(RuntimeError):
    """A user-facing failure (bad file, missing dependency, no speech found)."""


class IngestCancelled(RuntimeError):
    pass


class CancelToken:
    """Cooperative cancellation shared between the UI thread and workers."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise IngestCancelled("Ingest cancelled by user")


@dataclass(frozen=True, order=True)
class Span:
    """Half-open time interval [start, end) in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_frames(self, sr: int) -> tuple[int, int]:
        return int(round(self.start * sr)), int(round(self.end * sr))


def merge_spans(spans: Iterable[Span], max_gap: float = 0.0) -> list[Span]:
    """Union of spans, also joining neighbours separated by <= max_gap seconds."""
    out: list[Span] = []
    for s in sorted(spans):
        if s.duration <= 0:
            continue
        if out and s.start - out[-1].end <= max_gap:
            if s.end > out[-1].end:
                out[-1] = Span(out[-1].start, s.end)
        else:
            out.append(s)
    return out


def intersect_spans(a: Iterable[Span], b: Iterable[Span]) -> list[Span]:
    """Pairwise intersection of two span lists (each is merged first)."""
    xs, ys = merge_spans(a), merge_spans(b)
    i = j = 0
    out: list[Span] = []
    while i < len(xs) and j < len(ys):
        lo = max(xs[i].start, ys[j].start)
        hi = min(xs[i].end, ys[j].end)
        if hi > lo:
            out.append(Span(lo, hi))
        if xs[i].end < ys[j].end:
            i += 1
        else:
            j += 1
    return out


def subtract_spans(a: Iterable[Span], b: Iterable[Span]) -> list[Span]:
    """Parts of ``a`` not covered by ``b`` (used to drop overlapped speech)."""
    cuts = merge_spans(b)
    out: list[Span] = []
    for s in merge_spans(a):
        cur = s.start
        for c in cuts:
            if c.end <= cur or c.start >= s.end:
                continue
            if c.start > cur:
                out.append(Span(cur, c.start))
            cur = max(cur, c.end)
            if cur >= s.end:
                break
        if cur < s.end:
            out.append(Span(cur, s.end))
    return out
