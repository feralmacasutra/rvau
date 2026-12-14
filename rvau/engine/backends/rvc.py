"""RVC v2 via Applio: fine-tuning (subprocess) and offline conversion (in-process).

Training drives Applio's own CLI (``core.py preprocess / extract / train /
index``) as child processes so a crash or CUDA OOM can never take RVAU down,
and so cancellation is a clean process kill. Artifacts land in the profile's
``rvc/`` folder via APPLIO_LOGS_DIR.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rvau.config import AppPaths
from rvau.engine.engines import EngineManager
from rvau.pipeline.common import CancelToken, ProgressFn, null_progress

_EPOCH_RE = re.compile(r"epoch=(\d+)")
_MODEL_RE = re.compile(r"_(\d+)e_(\d+)s\.pth$")


class RvcTrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainPlan:
    sample_rate: int
    total_epochs: int
    batch_size: int
    save_every: int
    f0_method: str = "rmvpe"
    embedder: str = "contentvec"
    vocoder: str = "HiFi-GAN"


def plan_training(dataset_seconds: float, vram_gb: float | None, backend: str,
                  sample_rate: int = 48_000) -> TrainPlan:
    """Pick epochs/batch from dataset size and VRAM.

    Small datasets need more epochs but overfit sooner; RVC v2 with the
    HiFi-GAN pretrained base converges around 15–20k steps for 10 min of audio.
    Steps/epoch ≈ clips / batch, clips ≈ seconds / 3 (Applio re-slices to 3 s).
    """
    if backend == "cuda" and vram_gb:
        batch = 4 if vram_gb < 7 else 8 if vram_gb < 11 else 12 if vram_gb < 20 else 16
    elif backend == "mps":
        batch = 4
    else:
        batch = 2
    clips = max(1.0, dataset_seconds / 3.0)
    steps_per_epoch = max(1.0, math.ceil(clips / batch))
    target_steps = 12_000 if dataset_seconds < 600 else 18_000 if dataset_seconds < 1800 else 24_000
    epochs = int(min(800, max(100, round(target_steps / steps_per_epoch, -1))))
    save_every = max(10, min(50, epochs // 10))
    return TrainPlan(sample_rate, epochs, batch, save_every)


def parse_epoch(line: str) -> int | None:
    m = _EPOCH_RE.search(line)
    return int(m.group(1)) if m else None


def newest_weights(model_dir: Path, name: str) -> Path | None:
    """Final exported generator weights: <name>_<epoch>e_<step>s.pth (highest step)."""
    best: tuple[int, Path] | None = None
    for p in model_dir.glob(f"{name}_*e_*s.pth"):
        m = _MODEL_RE.search(p.name)
        if m and (best is None or int(m.group(2)) > best[0]):
            best = (int(m.group(2)), p)
    return best[1] if best else None


class RvcTrainer:
    MODEL_NAME = "rvc"

    def __init__(self, paths: AppPaths | None = None, gpu: str = "0") -> None:
        self.paths = paths or AppPaths.default()
        self.mgr = EngineManager(self.paths)
        self.gpu = gpu
        self._proc: subprocess.Popen[str] | None = None

    def _core(self, args: list[str], logs_dir: Path, progress: ProgressFn, stage: str,
              cancel: CancelToken, total_epochs: int | None = None) -> None:
        self.mgr.require("applio")
        env = {**os.environ, "APPLIO_LOGS_DIR": str(logs_dir),
               "APPLIO_ROOT": str(self.mgr.applio_dir), "PYTHONUNBUFFERED": "1"}
        cmd = [sys.executable, "core.py", *args]
        self._proc = subprocess.Popen(cmd, cwd=self.mgr.applio_dir, env=env, text=True,
                                      encoding="utf-8", errors="replace",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tail: list[str] = []
        stop = threading.Event()

        def watchdog() -> None:  # kill promptly on cancel even if no output arrives
            while not stop.wait(0.5):
                if cancel.cancelled and self._proc is not None:
                    self._proc.kill()
                    return

        threading.Thread(target=watchdog, daemon=True).start()
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                line = line.rstrip()
                tail = (tail + [line])[-30:]
                ep = parse_epoch(line) if total_epochs else None
                if ep is not None and total_epochs:
                    progress(stage, min(1.0, ep / total_epochs), f"RVC epoch {ep}/{total_epochs}")
            code = self._proc.wait()
        finally:
            stop.set()
            self._proc = None
        cancel.raise_if_cancelled()
        out = "\n".join(tail)
        # Applio's CLI reports failures in its message text, not always the exit code.
        if code != 0 or re.search(r"\b(failed|Error:)", out.split("\n")[-1] if out else ""):
            raise RvcTrainError(f"Applio {args[0]} failed (exit {code}):\n{out[-2000:]}")

    def train(self, dataset_dir: Path, out_dir: Path, plan: TrainPlan,
              progress: ProgressFn = null_progress, cancel: CancelToken | None = None
              ) -> tuple[Path, Path | None]:
        """Run the full Applio pipeline. Returns (.pth, .index)."""
        cancel = cancel or CancelToken()
        logs = out_dir / "applio"
        logs.mkdir(parents=True, exist_ok=True)
        cores = str(max(1, min(16, (os.cpu_count() or 4) - 1)))
        sr = str(plan.sample_rate)
        name = self.MODEL_NAME

        progress("rvc:preprocess", 0.0, "Preparing RVC dataset")
        # Our clips are already isolated, sliced and normalised: skip Applio's
        # own slicing/filters, just re-chunk to 3 s windows.
        self._core(["preprocess", "--model-name", name, "--dataset-path", str(dataset_dir),
                    "--sample-rate", sr, "--cpu-cores", cores, "--cut-preprocess", "Simple",
                    "--chunk-len", "3.0", "--overlap-len", "0.3"], logs, progress,
                   "rvc:preprocess", cancel)
        progress("rvc:extract", 0.0, "Extracting pitch (RMVPE) and ContentVec features")
        self._core(["extract", "--model-name", name, "--f0-method", plan.f0_method,
                    "--cpu-cores", cores, "--gpu", self.gpu, "--sample-rate", sr,
                    "--embedder-model", plan.embedder, "--include-mutes", "2"],
                   logs, progress, "rvc:extract", cancel)
        progress("rvc:train", 0.0, f"Training {plan.total_epochs} epochs, batch {plan.batch_size}")
        self._core(["train", "--model-name", name, "--vocoder", plan.vocoder,
                    "--save-every-epoch", str(plan.save_every), "--save-only-latest",
                    "--save-every-weights", "--total-epoch", str(plan.total_epochs),
                    "--sample-rate", sr, "--batch-size", str(plan.batch_size), "--gpu", self.gpu,
                    "--pretrained", "--index-algorithm", "Auto"],
                   logs, progress, "rvc:train", cancel, total_epochs=plan.total_epochs)

        model_dir = logs / name
        pth = newest_weights(model_dir, name)
        if pth is None:
            raise RvcTrainError(f"Training finished but no {name}_*e_*s.pth in {model_dir}")
        idx = model_dir / f"{name}.index"
        if not idx.is_file():
            progress("rvc:index", 0.5, "Building retrieval index")
            self._core(["index", "--model-name", name, "--index-algorithm", "Auto"], logs,
                       progress, "rvc:index", cancel)
        final_pth = out_dir / "model.pth"
        shutil.copy2(pth, final_pth)
        final_idx = None
        if idx.is_file():
            final_idx = out_dir / "model.index"
            shutil.copy2(idx, final_idx)
        progress("rvc:train", 1.0, "RVC model ready")
        return final_pth, final_idx

    def cancel(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()


_APPLIO_LOCK = threading.Lock()


@contextlib.contextmanager
def applio_context(applio_dir: Path) -> Iterator[None]:
    """Applio resolves model folders from os.getcwd() *at import time*
    (rvc/lib/utils.py: now_dir = os.getcwd()). Import and construct its
    objects with cwd = the Applio checkout; restore cwd afterwards."""
    with _APPLIO_LOCK:
        root = str(applio_dir)
        if root not in sys.path:
            sys.path.insert(0, root)
        os.environ.setdefault("APPLIO_ROOT", root)
        prev = os.getcwd()
        os.chdir(root)
        try:
            yield
        finally:
            os.chdir(prev)


class RvcConverter:
    """In-process Applio VoiceConverter for offline/clause-level conversion
    (TTS timbre pass, previews). The live path in Phase 4 uses Applio's
    realtime module directly on arrays."""

    def __init__(self, model: Path, index: Path | None, paths: AppPaths | None = None) -> None:
        self.paths = paths or AppPaths.default()
        mgr = EngineManager(self.paths)
        mgr.require("applio")
        self._applio_dir = mgr.applio_dir
        with applio_context(self._applio_dir):
            from rvc.infer.infer import VoiceConverter

            self._vc: Any = VoiceConverter()
        self.model = model
        self.index = index
        self._lock = threading.Lock()
        self._tmp = Path(tempfile.mkdtemp(prefix="rvau_rvc_"))

    def convert(self, audio: np.ndarray, sr: int, pitch: int = 0, index_rate: float = 0.5,
                protect: float = 0.33, f0_method: str = "rmvpe") -> tuple[np.ndarray, int]:
        with self._lock:
            src = self._tmp / "in.wav"
            dst = self._tmp / "out.wav"
            sf.write(src, audio.astype(np.float32), sr, subtype="FLOAT")
            dst.unlink(missing_ok=True)
            with applio_context(self._applio_dir):  # embedder/RMVPE load lazily on 1st call
                self._vc.convert_audio(
                    audio_input_path=str(src), audio_output_path=str(dst),
                    model_path=str(self.model), index_path=str(self.index or ""),
                    pitch=pitch, f0_method=f0_method, index_rate=index_rate,
                    volume_envelope=1.0, protect=protect, hop_length=128,
                    embedder_model="contentvec", export_format="WAV")
            if not dst.is_file():
                raise RuntimeError("RVC conversion produced no output (see console)")
            y, out_sr = sf.read(dst, dtype="float32", always_2d=True)
            return y.mean(axis=1), int(out_sr)

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)
