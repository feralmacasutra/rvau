"""Low-latency streaming TTS engine (Mode B).

Pipeline for each queued line::

    text ─► clause chunker ─► [synth thread]  GPT-SoVITS stream (PCM blocks)
                                     │
                                     ▼  (hybrid mode: whole clause)
                               [timbre thread] RVC pass on clause N while
                                     │          clause N+1 is synthesising
                                     ▼
                         resample to bus rate (stateful soxr) ─► sink(block)

The first clause is cut short on purpose (≈ 6–10 words) so audio starts
within a few hundred ms of Enter; later clauses are sentence-sized for
natural prosody. ``interrupt()`` aborts the HTTP stream, drops queued lines
and calls ``on_flush`` so the router can clear its TTS ring buffer.
"""

from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
import soxr

log = logging.getLogger("rvau.tts")

Sink = Callable[[np.ndarray], None]                 # float32 mono at bus rate
EventFn = Callable[[str, int, dict[str, object]], None]  # (kind, utterance id, info)


# --------------------------------------------------------------------------- text
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|approx|No)\.$", re.IGNORECASE)
# Latin punctuation must be followed by space/end; CJK full stops need no space.
_SENT_END = re.compile(r"[.!?…]+[\"')\]]*(?=\s|$)\s*|[。！？]+\s*")
_CLAUSE_BREAK = re.compile(r"([,;:—–]|[，、；：])\s*")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    out: list[str] = []
    start = 0
    for m in _SENT_END.finditer(text):
        candidate = text[start:m.end()].strip()
        # "Dr." / "e.g." / "3.5" are not sentence ends.
        if _ABBREV.search(candidate) or re.search(r"\d\.$", candidate) and \
                m.end() < len(text) and text[m.end():m.end() + 1].isdigit():
            continue
        if candidate:
            out.append(candidate)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def _split_long(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    parts: list[str] = []
    cur = ""
    for piece in _CLAUSE_BREAK.split(sentence):
        if not piece:
            continue
        if _CLAUSE_BREAK.fullmatch(piece):
            cur += piece
            continue
        if cur and len(cur) + len(piece) > max_chars:
            parts.append(cur.strip())
            cur = ""
        cur += piece
    if cur.strip():
        parts.append(cur.strip())
    # Still too long (no punctuation): split on word boundaries.
    final: list[str] = []
    for p in parts:
        while len(p) > max_chars:
            cut = p.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            final.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            final.append(p)
    return final


def chunk_text(text: str, first_max_words: int = 10, max_chars: int = 180) -> list[str]:
    """Clauses for streaming synthesis: a short first chunk, then sentences."""
    chunks: list[str] = []
    for sent in split_sentences(text):
        chunks.extend(_split_long(sent, max_chars))
    if not chunks:
        return []
    first = chunks[0]
    words = first.split()
    if len(words) > first_max_words:
        # Prefer a natural break (comma) inside the first ~first_max_words words.
        head = " ".join(words[:first_max_words + 4])
        m = None
        for m in _CLAUSE_BREAK.finditer(head):
            pass
        if m and len(head[:m.end()].split()) >= 3:
            cut_chars = m.end()
        else:
            cut_chars = len(" ".join(words[:first_max_words]))
        rest = first[cut_chars:].strip()
        chunks[0:1] = [first[:cut_chars].strip()] + ([rest] if rest else [])
    return chunks


# --------------------------------------------------------------------------- backend
@dataclass
class TtsVoiceSettings:
    speed: float = 1.0          # 0.7–1.5
    pitch_semitones: int = 0    # applied by the RVC pass, or by a clause-level shift
    stability: float = 0.5      # 0 lively … 1 steady
    style_reference: str | None = None   # optional alternate reference ("emotion seed")
    seed: int = -1
    latency_mode: str = "fast"  # fast | balanced | quality
    rvc_timbre_pass: bool = False
    rvc_index_rate: float = 0.5


class TtsBackend(Protocol):
    def stream(self, text: str, settings: TtsVoiceSettings,
               cancel: threading.Event) -> Iterator[tuple[int, np.ndarray]]: ...


class TimbrePass(Protocol):
    def convert(self, audio: np.ndarray, sr: int, pitch: int = 0,
                index_rate: float = 0.5) -> tuple[np.ndarray, int]: ...


class GptSovitsTts:
    """TtsBackend for a voice profile's GPT-SoVITS reference."""

    def __init__(self, client: object, ref_audio: Path, prompt_text: str, prompt_lang: str,
                 text_lang: str | None = None, aux_refs: list[str] | None = None) -> None:
        from rvau.engine.backends.gpt_sovits import GptSovitsClient

        assert isinstance(client, GptSovitsClient)
        self.client = client
        self.ref_audio = ref_audio
        self.prompt_text = prompt_text
        self.prompt_lang = prompt_lang
        self.text_lang = text_lang or prompt_lang
        self.aux_refs = aux_refs or []

    def stream(self, text: str, settings: TtsVoiceSettings,
               cancel: threading.Event) -> Iterator[tuple[int, np.ndarray]]:
        from rvau.engine.backends.gpt_sovits import TtsRequest

        aux = [settings.style_reference] if settings.style_reference else self.aux_refs
        req = TtsRequest(text=text, text_lang=self.text_lang, ref_audio_path=str(self.ref_audio),
                         prompt_text=self.prompt_text, prompt_lang=self.prompt_lang,
                         aux_ref_audio_paths=aux, speed=settings.speed,
                         stability=settings.stability, seed=settings.seed,
                         latency_mode=settings.latency_mode)
        yield from self.client.stream(req, cancel)


# --------------------------------------------------------------------------- engine
@dataclass
class _Utterance:
    uid: int
    text: str
    settings: TtsVoiceSettings
    enqueued_at: float = field(default_factory=time.perf_counter)


class _BusResampler:
    """Stateful streaming resampler (no clicks at block boundaries)."""

    def __init__(self, out_sr: int) -> None:
        self.out_sr = out_sr
        self._in_sr: int | None = None
        self._rs: soxr.ResampleStream | None = None

    def __call__(self, block: np.ndarray, sr: int, last: bool = False) -> np.ndarray:
        if sr == self.out_sr:
            return block.astype(np.float32, copy=False)
        if self._rs is None or self._in_sr != sr:
            self._rs = soxr.ResampleStream(sr, self.out_sr, 1, dtype="float32", quality="HQ")
            self._in_sr = sr
        return np.asarray(self._rs.resample_chunk(block.astype(np.float32), last=last))

    def reset(self) -> None:
        self._rs = None
        self._in_sr = None


def _pitch_shift(audio: np.ndarray, sr: int, semitones: int) -> np.ndarray:
    if semitones == 0 or audio.size == 0:
        return audio
    import librosa

    return np.asarray(librosa.effects.pitch_shift(audio, sr=sr, n_steps=float(semitones)),
                      dtype=np.float32)


class TtsEngine:
    def __init__(self, backend: TtsBackend, sink: Sink, bus_sample_rate: int = 48_000,
                 timbre: TimbrePass | None = None, on_event: EventFn | None = None,
                 on_flush: Callable[[], None] | None = None) -> None:
        self.backend = backend
        self.sink = sink
        self.bus_sr = bus_sample_rate
        self.timbre = timbre
        self.on_event = on_event or (lambda kind, uid, info: None)
        self.on_flush = on_flush or (lambda: None)
        self.defaults = TtsVoiceSettings()
        self._queue: deque[_Utterance] = deque()
        self._cv = threading.Condition()
        self._ids = itertools.count(1)
        self._cancel = threading.Event()
        self._closed = False
        self._current: _Utterance | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="tts-engine")
        self._thread.start()

    # ---------------------------------------------------------------- public
    def speak(self, text: str, settings: TtsVoiceSettings | None = None, **overrides: object
              ) -> int:
        """Queue a line; returns its id. Non-blocking."""
        text = text.strip()
        if not text:
            return -1
        st = replace(settings or self.defaults, **overrides)  # type: ignore[arg-type]
        utt = _Utterance(next(self._ids), text, st)
        with self._cv:
            self._queue.append(utt)
            self._cv.notify()
        self.on_event("queued", utt.uid, {"text": text, "queue_len": len(self._queue)})
        return utt.uid

    def interrupt(self, clear_queue: bool = True) -> None:
        """Stop the current line now (Stop/Interrupt hotkey)."""
        with self._cv:
            if clear_queue:
                dropped = list(self._queue)
                self._queue.clear()
            else:
                dropped = []
            self._cancel.set()
        for u in dropped:
            self.on_event("dropped", u.uid, {})
        self.on_flush()

    @property
    def queue_snapshot(self) -> list[tuple[int, str]]:
        with self._cv:
            items = list(self._queue)
        cur = [(self._current.uid, self._current.text)] if self._current else []
        return cur + [(u.uid, u.text) for u in items]

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._queue.clear()
            self._cancel.set()
            self._cv.notify_all()
        self._thread.join(timeout=5)

    def render(self, text: str, settings: TtsVoiceSettings | None = None) -> np.ndarray:
        """Synthesize a whole line to an array at bus rate (soundboard pre-render)."""
        out: list[np.ndarray] = []
        cancel = threading.Event()
        st = settings or self.defaults
        for block in self._utterance_blocks(text, st, cancel, uid=0):
            out.append(block)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def render_to_file(self, text: str, path: Path, settings: TtsVoiceSettings | None = None
                       ) -> Path:
        audio = self.render(text, settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, self.bus_sr, subtype="PCM_16")
        return path

    # ---------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                utt = self._queue.popleft()
                self._current = utt
                self._cancel.clear()
            t_first: float | None = None
            try:
                self.on_event("started", utt.uid, {"text": utt.text})
                for block in self._utterance_blocks(utt.text, utt.settings, self._cancel, utt.uid):
                    if self._cancel.is_set():
                        break
                    if t_first is None:
                        t_first = time.perf_counter()
                        self.on_event("first_audio", utt.uid, {
                            "latency_ms": round((t_first - utt.enqueued_at) * 1000, 1)})
                    self.sink(block)
                kind = "interrupted" if self._cancel.is_set() else "finished"
                self.on_event(kind, utt.uid, {})
            except Exception as exc:
                log.exception("TTS line %s failed", utt.uid)
                self.on_event("error", utt.uid, {"error": f"{type(exc).__name__}: {exc}"})
            finally:
                self._current = None

    def _utterance_blocks(self, text: str, st: TtsVoiceSettings, cancel: threading.Event,
                          uid: int) -> Iterator[np.ndarray]:
        chunks = chunk_text(text)
        use_timbre = st.rvc_timbre_pass and self.timbre is not None
        needs_whole_clause = use_timbre or st.pitch_semitones != 0
        resample = _BusResampler(self.bus_sr)
        if not needs_whole_clause:
            # Pure streaming: forward PCM blocks as they arrive.
            for clause in chunks:
                if cancel.is_set():
                    return
                for sr, block in self.backend.stream(clause, st, cancel):
                    if cancel.is_set():
                        return
                    y = resample(block, sr)
                    if y.size:
                        yield y
            tail = resample(np.zeros(0, dtype=np.float32), resample._in_sr or self.bus_sr,
                            last=True)
            if tail.size:
                yield tail
            return

        # Clause-level post-processing, pipelined: synthesise clause N+1 while
        # clause N goes through RVC / pitch shift.
        clauses: queue.Queue[tuple[int, np.ndarray] | None | BaseException] = queue.Queue(maxsize=2)

        def producer() -> None:
            try:
                for clause in chunks:
                    if cancel.is_set():
                        break
                    parts: list[np.ndarray] = []
                    sr = 0
                    for sr, block in self.backend.stream(clause, st, cancel):
                        parts.append(block)
                    if parts and not cancel.is_set():
                        clauses.put((sr, np.concatenate(parts)))
            except BaseException as exc:
                clauses.put(exc)
            finally:
                clauses.put(None)

        threading.Thread(target=producer, daemon=True, name=f"tts-synth-{uid}").start()
        while True:
            item = clauses.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            sr, audio = item
            if cancel.is_set():
                continue  # drain until the producer stops
            if use_timbre:
                assert self.timbre is not None
                audio, sr = self.timbre.convert(audio, sr, pitch=st.pitch_semitones,
                                                index_rate=st.rvc_index_rate)
            else:
                audio = _pitch_shift(audio, sr, st.pitch_semitones)
            resample.reset()
            y = resample(audio.astype(np.float32), sr, last=True)
            # Split into ~20 ms blocks so the router's buffer fills smoothly.
            step = max(1, self.bus_sr // 50)
            for i in range(0, y.size, step):
                if cancel.is_set():
                    break
                yield y[i:i + step]
