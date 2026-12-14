"""Live (block-streaming) model adapters for the voice changer.

* :class:`RvcLiveModel`  Applio's ``rvc.realtime.core.Realtime`` in-process
  (GPU, fp16 where safe). Typical inference: 15–40 ms per 80 ms block on
  an RTX 3060+, which is what makes < 150 ms end-to-end possible.
* :class:`SeedVcLiveModel` Seed-VC's real-time DiT in its worker process.
  Zero-shot, so it works for 5–60 s profiles, but it is heavier
  (diffusion) and needs a small right-context look-ahead: expect
  ~200–350 ms end-to-end. Pitch/formant are not supported by this model.

Both satisfy :class:`rvau.engine.sola.LiveModel` and return at least
``block + crossfade + search`` samples at the bus rate (48 kHz).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soxr

from rvau.config import AppPaths
from rvau.engine.backends.rvc import applio_context
from rvau.engine.backends.worker_client import WorkerError, WorkerProcess
from rvau.engine.engines import EngineManager

BUS_SR = 48_000


class RvcLiveModel:
    name = "rvc"

    def __init__(self, model: Path, index: Path | None, paths: AppPaths | None = None,
                 f0_method: str = "rmvpe", protect: float = 0.33) -> None:
        self.paths = paths or AppPaths.default()
        mgr = EngineManager(self.paths)
        mgr.require("applio")
        self._applio = mgr.applio_dir
        with applio_context(self._applio):
            from rvc.realtime.core import Realtime

            # silent_threshold very low: RVAU's own gate decides when to run.
            self._rt: Any = Realtime(str(model), str(index or ""), f0_method, "contentvec",
                                     None, -120, False, 1, 30, 0,
                                     formant_shifting=False)
        self.protect = protect
        self.pitch = 0
        self.index_rate = 0.5
        self._need = 0

    def realloc(self, block: int, extra: int, crossfade: int, search: int) -> None:
        self._rt.realloc(block, extra, crossfade, search)
        self._need = block + crossfade + search

    def set_params(self, pitch: int, index_rate: float, formant: float) -> None:
        self.pitch = int(np.clip(pitch, -12, 12))
        self.index_rate = float(np.clip(index_rate, 0.0, 1.0))
        # formant in semitones (-6..+6) -> Applio timbre ratio; 0 disables.
        f = float(np.clip(formant, -6.0, 6.0))
        self._rt.formant_shifting = abs(f) > 1e-3
        self._rt.formant_qfrency = 1.0
        self._rt.formant_timbre = 2.0 ** (f / 12.0)

    def infer(self, block: np.ndarray) -> np.ndarray:
        out, _vol, silent = self._rt.inference(block, self.pitch, self.index_rate, self.protect, 1.0)
        y = out.detach().float().cpu().numpy() if hasattr(out, "detach") else np.asarray(out)
        if silent:
            return np.zeros(self._need, dtype=np.float32)
        return y.astype(np.float32, copy=False)

    def reset_context(self) -> None:
        for name in ("convert_buffer", "pitch_buffer", "pitchf_buffer"):
            buf = getattr(self._rt, name, None)
            if buf is not None:
                buf.zero_()

    def close(self) -> None:
        self._rt = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class _ExactResampler:
    """48 kHz -> 16 kHz streaming resampler that always returns exactly n/3
    samples per call (soxr's filter delay is absorbed by a small FIFO)."""

    def __init__(self) -> None:
        self._rs = soxr.ResampleStream(BUS_SR, 16_000, 1, dtype="float32", quality="HQ")
        self._fifo = np.zeros(0, dtype=np.float32)
        self._primed = False

    def __call__(self, x: np.ndarray) -> np.ndarray:
        want = x.size // 3
        y = np.asarray(self._rs.resample_chunk(x.astype(np.float32)))
        self._fifo = np.concatenate([self._fifo, y])
        if not self._primed:  # pad once for the filter's group delay
            self._fifo = np.concatenate([np.zeros(max(0, want - self._fifo.size), np.float32),
                                         self._fifo])
            self._primed = True
        if self._fifo.size < want:
            self._fifo = np.concatenate([np.zeros(want - self._fifo.size, np.float32), self._fifo])
        out, self._fifo = self._fifo[:want], self._fifo[want:]
        return out


class SeedVcLiveModel:
    name = "seed-vc"
    FRAME_48K = BUS_SR // 50  # 20 ms

    def __init__(self, reference: Path, paths: AppPaths | None = None, fp16: bool = True,
                 diffusion_steps: int = 8, extra_dit_ms: float = 500.0,
                 extra_right_ms: float = 60.0, max_prompt_s: float = 3.0) -> None:
        self.paths = paths or AppPaths.default()
        mgr = EngineManager(self.paths)
        st = mgr.require("seed-vc")
        assert st.python is not None
        worker = Path(__file__).resolve().parent / "workers" / "seedvc_worker.py"
        self._w = WorkerProcess(st.python, worker, cwd=mgr.seedvc_dir, repo_root=self.paths.root)
        self.reference = reference
        self.fp16 = fp16
        self.diffusion_steps = diffusion_steps
        self.extra_dit_ms = extra_dit_ms
        self.extra_right_ms = extra_right_ms
        self.max_prompt_s = max_prompt_s
        self.lookahead_ms = 0.0
        self._down = _ExactResampler()
        self._need = 0
        self._model_sr = 22_050

    def _frames(self, samples: int) -> int:
        return max(1, math.ceil(samples / self.FRAME_48K))

    def realloc(self, block: int, extra: int, crossfade: int, search: int) -> None:
        if block % self.FRAME_48K:
            raise ValueError("Seed-VC needs a block size that is a multiple of 20 ms")
        self._layout = (block, extra, crossfade, search)
        self._need = block + crossfade + search
        ce = max(self._frames(extra), self._frames(int(self.extra_dit_ms * BUS_SR / 1000)))
        resp, _ = self._w.request({
            "cmd": "stream_init", "reference": str(self.reference), "fp16": self.fp16,
            "block_frames": block // self.FRAME_48K,
            "crossfade_frames": self._frames(crossfade), "search_frames": self._frames(search),
            "extra_ce_frames": ce,
            "extra_dit_frames": min(ce, self._frames(int(self.extra_dit_ms * BUS_SR / 1000))),
            "extra_right_frames": self._frames(int(self.extra_right_ms * BUS_SR / 1000)),
            "diffusion_steps": self.diffusion_steps, "max_prompt_s": self.max_prompt_s,
        })
        self._model_sr = int(resp.get("model_sr", 22_050))
        self.lookahead_ms = float(resp.get("lookahead_ms", 0.0))

    def set_params(self, pitch: int, index_rate: float, formant: float) -> None:
        # Seed-VC's real-time model has no F0 conditioning: nothing to set.
        return None

    def infer(self, block: np.ndarray) -> np.ndarray:
        b16 = self._down(block)
        try:
            resp, y = self._w.request({"cmd": "stream_block"}, b16)
        except WorkerError:
            # The worker died (it is restarted on the next request) and lost its
            # stream state: set it up again, then retry this block once.
            if getattr(self, "_layout", None) is None:
                raise
            self.realloc(*self._layout)
            resp, y = self._w.request({"cmd": "stream_block"}, b16)
        assert y is not None
        sr = int(resp.get("sr", self._model_sr))
        out = np.asarray(soxr.resample(y, sr, BUS_SR, quality="HQ"), dtype=np.float32)
        if out.size < self._need:
            out = np.pad(out, (self._need - out.size, 0))
        return out

    def reset_context(self) -> None:
        self._w.request({"cmd": "stream_reset"})

    def close(self) -> None:
        self._w.stop()


def create_live_model(profile_dir: Path, profile: Any, paths: AppPaths | None = None,
                      prefer: str | None = None) -> Any:
    """Pick the best live engine for a profile (RVC > Seed-VC)."""
    from rvau.profiles.schema import BuildState
    from rvau.system.hardware import detect_accelerator

    engine = prefer or profile.live_engine
    if engine == "rvc" and profile.rvc.state is BuildState.READY and profile.rvc.model_file:
        idx = profile.rvc.index_file
        return RvcLiveModel(profile_dir / profile.rvc.model_file,
                            profile_dir / idx if idx else None, paths)
    if engine in ("seed-vc", "rvc") and profile.zero_shot.reference is not None:
        acc = detect_accelerator()
        return SeedVcLiveModel(profile_dir / profile.zero_shot.reference.file, paths,
                               fp16=acc.use_fp16,
                               diffusion_steps=profile.zero_shot.diffusion_steps_live)
    raise RuntimeError(f"Profile '{profile.name}' has no live voice engine ready "
                       "(build it with: python -m rvau.engine.cloner build <id>).")
