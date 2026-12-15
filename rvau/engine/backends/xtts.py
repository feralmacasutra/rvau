"""XTTS v2 streaming TTS (French, German, Spanish, ... ) via a worker process.

GPT-SoVITS only speaks en/zh/ja/ko/yue; XTTS v2 covers 17 languages with
zero-shot cloning from the profile's reference clips. One worker is shared by
every profile; switching voice only recomputes (and caches) speaker latents.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from rvau.config import AppPaths
from rvau.engine.backends.worker_client import WorkerProcess
from rvau.engine.engines import XTTS_ENV, EngineManager

WORKER = Path(__file__).resolve().parent.parent / "workers" / "xtts_worker.py"

# whisper language code -> XTTS v2 language code
XTTS_LANGS: dict[str, str] = {
    "en": "en", "es": "es", "fr": "fr", "de": "de", "it": "it", "pt": "pt", "pl": "pl",
    "tr": "tr", "ru": "ru", "nl": "nl", "cs": "cs", "ar": "ar", "zh": "zh-cn", "ja": "ja",
    "hu": "hu", "ko": "ko", "hi": "hi",
}

_shared_lock = threading.Lock()
_shared: WorkerProcess | None = None


def shared_worker(paths: AppPaths | None = None) -> WorkerProcess:
    global _shared
    with _shared_lock:
        if _shared is None:
            paths = paths or AppPaths.default()
            mgr = EngineManager(paths)
            st = mgr.require("xtts")
            assert st.python is not None
            _shared = WorkerProcess(st.python, WORKER, cwd=mgr.xtts_dir, repo_root=paths.root,
                                    extra_env=dict(XTTS_ENV))
        return _shared


def shutdown_shared() -> None:
    global _shared
    with _shared_lock:
        if _shared is not None:
            _shared.stop()
            _shared = None


class XttsTts:
    """TtsBackend (see rvau.engine.tts_engine) for one profile."""

    def __init__(self, refs: list[Path], language: str, paths: AppPaths | None = None) -> None:
        self.refs = [str(r) for r in refs]
        self.language = language
        self._w = shared_worker(paths)

    def stream(self, text: str, settings: object, cancel: threading.Event
               ) -> Iterator[tuple[int, np.ndarray]]:
        refs = self.refs
        style = getattr(settings, "style_reference", None)
        if style:
            refs = [str(style)]
        self._w.request({"cmd": "load", "refs": refs})
        header = {"cmd": "speak", "text": text, "language": self.language,
                  "speed": float(getattr(settings, "speed", 1.0)),
                  "stability": float(getattr(settings, "stability", 0.5))}
        for resp, audio in self._w.request_stream(header, cancel):
            if audio is not None and audio.size:
                yield int(resp.get("sr", 24_000)), np.asarray(audio, dtype=np.float32)
