"""Seed-VC zero-shot voice conversion (short-form profiles, 5–60 s of audio)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rvau.config import AppPaths
from rvau.engine.backends.worker_client import WorkerProcess
from rvau.engine.engines import EngineManager

WORKER = Path(__file__).resolve().parent.parent / "workers" / "seedvc_worker.py"


class SeedVcBackend:
    def __init__(self, paths: AppPaths | None = None, fp16: bool = True) -> None:
        self.paths = paths or AppPaths.default()
        mgr = EngineManager(self.paths)
        st = mgr.require("seed-vc")
        assert st.python is not None
        self.fp16 = fp16
        self._worker = WorkerProcess(st.python, WORKER, cwd=mgr.seedvc_dir,
                                     repo_root=self.paths.root)
        self._reference: Path | None = None

    def set_reference(self, wav: Path) -> float:
        resp, _ = self._worker.request({"cmd": "load", "reference": str(wav), "fp16": self.fp16})
        self._reference = wav
        return float(resp.get("reference_s", 0.0))

    def convert(self, audio: np.ndarray, sr: int, diffusion_steps: int = 25,
                pitch: int = 0) -> np.ndarray:
        _, out = self._worker.request(
            {"cmd": "convert", "sr": sr, "diffusion_steps": diffusion_steps, "pitch": pitch},
            audio.astype(np.float32))
        assert out is not None
        return out

    def close(self) -> None:
        self._worker.stop()
