"""Soundboard: pre-rendered pads mixed sample-accurately in the audio callback.

Pads are decoded/resampled to the bus rate *once* (when added or the board
loads), so a trigger in the audio thread is just "start reading this array".
Triggers arrive through a lock-free queue and the voice list is owned by
the audio thread, so pressing a hotkey never blocks audio.

Board file: data/soundboard/board.json; audio: data/soundboard/pads/<id>.wav
"""

from __future__ import annotations

import json
import queue
import re
import secrets
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr

PadMode = Literal["oneshot", "restart", "toggle"]
MAX_PAD_SECONDS = 120


@dataclass
class Pad:
    id: str
    label: str
    file: str                       # relative to the soundboard folder
    hotkey: str | None = None       # e.g. "F5", "Ctrl+Num1"
    gain_db: float = 0.0
    mode: PadMode = "restart"
    color: str = "#5b8def"
    text: str | None = None         # source text for TTS-rendered pads
    profile_id: str | None = None   # voice that rendered it
    duration_s: float = 0.0


@dataclass
class _Voice:
    pad_id: str
    audio: np.ndarray
    gain: float
    pos: int = 0


@dataclass
class BoardFile:
    version: int = 1
    pads: list[Pad] = field(default_factory=list)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:24] or "pad"


def load_audio_mono(path: Path, target_sr: int) -> np.ndarray:
    """Decode with libsndfile (wav/flac/ogg/mp3); fall back to FFmpeg for m4a/mp4."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError):
        import subprocess

        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                              "-ar", str(target_sr), "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype="<f4").copy()
    mono = data.mean(axis=1)
    if sr != target_sr:
        mono = soxr.resample(mono, sr, target_sr, quality="VHQ")
    return np.ascontiguousarray(mono, dtype=np.float32)


class Soundboard:
    def __init__(self, folder: Path, bus_sample_rate: int = 48_000, max_voices: int = 16) -> None:
        self.folder = folder
        self.pads_dir = folder / "pads"
        self.pads_dir.mkdir(parents=True, exist_ok=True)
        self.sr = bus_sample_rate
        self.max_voices = max_voices
        self._pads: dict[str, Pad] = {}
        self._audio: dict[str, np.ndarray] = {}   # replaced wholesale (atomic for readers)
        self._cmds: queue.SimpleQueue[tuple[str, str | None]] = queue.SimpleQueue()
        self._voices: list[_Voice] = []           # audio-thread owned
        self._edit = threading.Lock()
        self._save_lock = threading.Lock()
        self.load()

    # ---------------------------------------------------------------- persistence
    @property
    def board_path(self) -> Path:
        return self.folder / "board.json"

    def load(self) -> None:
        if not self.board_path.is_file():
            return
        raw = json.loads(self.board_path.read_text(encoding="utf-8"))
        pads = [Pad(**p) for p in raw.get("pads", [])]
        audio: dict[str, np.ndarray] = {}
        for p in pads:
            f = self.folder / p.file
            if f.is_file():
                audio[p.id] = load_audio_mono(f, self.sr)
        with self._edit:
            self._pads = {p.id: p for p in pads}
            self._audio = audio

    def save(self) -> None:
        # Serialised: the API may save from several request threads at once.
        with self._save_lock:
            with self._edit:
                data = {"version": 1, "pads": [asdict(p) for p in self._pads.values()]}
            tmp = self.board_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self.board_path)

    # ---------------------------------------------------------------- editing
    @property
    def pads(self) -> list[Pad]:
        with self._edit:
            return list(self._pads.values())

    def get(self, pad_id: str) -> Pad:
        return self._pads[pad_id]

    def _install(self, pad: Pad, audio: np.ndarray) -> Pad:
        if audio.size > MAX_PAD_SECONDS * self.sr:
            raise ValueError(f"Pad audio longer than {MAX_PAD_SECONDS}s")
        dest = self.pads_dir / f"{pad.id}.wav"
        sf.write(dest, audio, self.sr, subtype="PCM_16")
        pad.file = dest.relative_to(self.folder).as_posix()
        pad.duration_s = round(audio.size / self.sr, 3)
        with self._edit:
            self._pads[pad.id] = pad
            new_audio = dict(self._audio)
            new_audio[pad.id] = audio
            self._audio = new_audio
        self.save()
        return pad

    def add_file(self, src: Path, label: str | None = None, hotkey: str | None = None,
                 mode: PadMode = "restart") -> Pad:
        label = label or src.stem
        pad = Pad(id=f"{_slug(label)}-{secrets.token_hex(2)}", label=label, file="",
                  hotkey=hotkey, mode=mode)
        return self._install(pad, load_audio_mono(src, self.sr))

    def add_audio(self, audio: np.ndarray, label: str, hotkey: str | None = None,
                  text: str | None = None, profile_id: str | None = None) -> Pad:
        pad = Pad(id=f"{_slug(label)}-{secrets.token_hex(2)}", label=label, file="",
                  hotkey=hotkey, text=text, profile_id=profile_id)
        return self._install(pad, np.asarray(audio, dtype=np.float32))

    def add_tts(self, text: str, tts_engine: object, label: str | None = None,
                hotkey: str | None = None, profile_id: str | None = None,
                settings: object | None = None) -> Pad:
        """Pre-render a phrase with the current voice (TtsEngine.render)."""
        audio = tts_engine.render(text, settings)  # type: ignore[attr-defined]
        return self.add_audio(audio, label or text[:32], hotkey, text=text, profile_id=profile_id)

    def update(self, pad_id: str, **fields: object) -> Pad:
        with self._edit:
            pad = self._pads[pad_id]
            for k, v in fields.items():
                if k in ("id", "file") or not hasattr(pad, k):
                    raise ValueError(f"cannot set {k}")
                setattr(pad, k, v)
        self.save()
        return pad

    def remove(self, pad_id: str) -> None:
        with self._edit:
            pad = self._pads.pop(pad_id, None)
            new_audio = dict(self._audio)
            new_audio.pop(pad_id, None)
            self._audio = new_audio
        if pad:
            (self.folder / pad.file).unlink(missing_ok=True)
            self.save()
        self._cmds.put(("stop", pad_id))

    def export_wav(self, pad_id: str, dest: Path) -> Path:
        pad = self._pads[pad_id]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.folder / pad.file, dest)
        return dest

    # ---------------------------------------------------------------- control (any thread)
    def trigger(self, pad_id: str) -> None:
        if pad_id not in self._pads:
            raise KeyError(pad_id)
        self._cmds.put(("play", pad_id))

    def stop(self, pad_id: str | None = None) -> None:
        self._cmds.put(("stop", pad_id))

    def stop_all(self) -> None:
        self._cmds.put(("stop", None))

    # ---------------------------------------------------------------- audio thread
    def _apply_commands(self) -> None:
        while True:
            try:
                cmd, pid = self._cmds.get_nowait()
            except queue.Empty:
                return
            if cmd == "stop":
                self._voices = [v for v in self._voices if pid is not None and v.pad_id != pid]
                continue
            pad = self._pads.get(pid or "")
            audio = self._audio.get(pid or "")
            if pad is None or audio is None:
                continue
            playing = [v for v in self._voices if v.pad_id == pid]
            if pad.mode == "toggle" and playing:
                self._voices = [v for v in self._voices if v.pad_id != pid]
                continue
            if pad.mode == "restart" and playing:
                for v in playing:
                    v.pos = 0
                continue
            if len(self._voices) >= self.max_voices:
                self._voices.pop(0)  # steal the oldest voice
            self._voices.append(_Voice(pid or "", audio, 10 ** (pad.gain_db / 20)))

    def mix_into(self, out: np.ndarray) -> bool:
        """Add active pads into ``out`` (in place). Returns True if anything played."""
        self._apply_commands()
        if not self._voices:
            return False
        n = out.size
        alive: list[_Voice] = []
        for v in self._voices:
            take = min(n, v.audio.size - v.pos)
            if take > 0:
                out[:take] += v.audio[v.pos:v.pos + take] * v.gain
                v.pos += take
            if v.pos < v.audio.size:
                alive.append(v)
        self._voices = alive
        return True

    @property
    def playing(self) -> list[str]:
        return [v.pad_id for v in list(self._voices)]
