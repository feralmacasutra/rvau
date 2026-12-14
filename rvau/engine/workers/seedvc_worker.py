"""Seed-VC worker: runs inside third_party/seed-vc/.venv, talks over stdin/stdout.

Commands (header ``cmd``):
  ping                                  -> {ok}
  load      reference(path) fp16        -> {ok, model_sr}
  convert   sr diffusion_steps pitch    + float32 mono payload
                                        -> {ok, sr} + float32 payload (same sr)

Offline ``convert`` uses the same real-time DiT checkpoint the live voice
changer will use, so a profile preview sounds like the live result.
(seed_vc.api reloads the model on each offline call, which is fine for
previews.)

  stream_init   reference block/crossfade/search/extra_* frames (20 ms units)
  stream_block  + float32 16 kHz block -> {ok, sr} + converted window tail
  stream_reset  zero the context window (noise gate closed)

Started with --warmup by the installer to pre-download all checkpoints.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Protocol channel = the real stdout. Everything else (library prints,
# progress bars, C-level writes) is redirected to stderr so it can never
# corrupt a frame.
_proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr
_proto_in = sys.stdin.buffer

import numpy as np

from rvau.engine import ipc


class SeedVcWorker:
    def __init__(self) -> None:
        self.reference: Any = None
        self.reference_path: str | None = None
        self.fp16 = True
        # live streaming state
        self._model_set: Any = None
        self._ref_model_sr: np.ndarray | None = None
        self._buf: Any = None
        self._stream: dict[str, Any] = {}

    # ---------------------------------------------------------------- live
    def stream_init(self, h: dict[str, Any]) -> dict[str, Any]:
        """Window layout in 20 ms frames (as in Seed-VC's real-time GUI):
        [extra_ce | crossfade | search | block | extra_right]."""
        from types import SimpleNamespace

        import librosa
        import soundfile as sf
        import torch
        from seed_vc.inference_realtime import load_models

        fp16 = bool(h.get("fp16", True))
        if self._model_set is None or fp16 != self.fp16:
            self._model_set = load_models(SimpleNamespace(f0_condition=False, checkpoint=None,
                                                          config=None, fp16=fp16))
            self.fp16 = fp16
        sr = int(self._model_set[-1]["sampling_rate"])
        ref = str(h["reference"])
        wave, ref_sr = sf.read(ref, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
        if ref_sr != sr:
            wave = librosa.resample(wave, orig_sr=ref_sr, target_sr=sr)
        self._ref_model_sr = wave.astype(np.float32)
        self.reference_path = ref
        B, C, S = int(h["block_frames"]), int(h["crossfade_frames"]), int(h["search_frames"])
        E_ce, E_dit, R = int(h["extra_ce_frames"]), int(h["extra_dit_frames"]), int(h["extra_right_frames"])
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self._buf = torch.zeros(320 * (E_ce + C + S + B + R), dtype=torch.float32, device=dev)
        self._stream = {
            "block16": 320 * B, "skip_head": E_ce, "skip_tail": R, "return_length": B + C + S,
            "cd_difference": (E_ce - E_dit) / 50.0, "sr": sr,
            "diffusion_steps": int(h.get("diffusion_steps", 8)),
            "cfg_rate": float(h.get("cfg_rate", 0.7)),
            "max_prompt_s": float(h.get("max_prompt_s", 3.0)),
            "device": dev,
        }
        return {"ok": True, "model_sr": sr, "lookahead_ms": R * 20}

    def stream_block(self, block16: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        import torch
        from seed_vc.inference_realtime import custom_infer

        st = self._stream
        if not st:
            raise RuntimeError("stream_init first")
        n = st["block16"]
        if block16.size != n:
            raise ValueError(f"expected {n} samples at 16 kHz, got {block16.size}")
        self._buf[:-n] = self._buf[n:].clone()
        self._buf[-n:] = torch.from_numpy(block16).to(self._buf.device)
        with torch.no_grad():
            out = custom_infer(
                self._model_set, self._ref_model_sr, self.reference_path, self._buf, n,
                st["skip_head"], st["skip_tail"], st["return_length"], st["diffusion_steps"],
                st["cfg_rate"], st["max_prompt_s"], st["cd_difference"])
        y = out.detach().float().cpu().numpy().astype(np.float32)
        return {"ok": True, "sr": st["sr"]}, y

    def stream_reset(self) -> dict[str, Any]:
        if self._buf is not None:
            self._buf.zero_()
        return {"ok": True}

    @staticmethod
    def _audio_data(wave: np.ndarray, sr: int) -> Any:
        from seed_vc.Models.audio import AudioData

        pcm = np.clip(wave, -1.0, 1.0) * 32767.0
        arr = pcm.astype(np.int16)
        return AudioData(arr, None, arr.size / sr, arr.size, sr, None)

    def load(self, reference: str, fp16: bool) -> dict[str, Any]:
        import soundfile as sf

        wave, sr = sf.read(reference, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)[: sr * 25]  # Seed-VC uses at most 25 s of reference
        self.reference = self._audio_data(wave, sr)
        self.reference_path = reference
        self.fp16 = fp16
        return {"ok": True, "reference_s": round(wave.size / sr, 2)}

    def convert(self, wave: np.ndarray, sr: int, diffusion_steps: int, pitch: int) -> np.ndarray:
        if self.reference is None:
            raise RuntimeError("load a reference first")
        from seed_vc.api import get_audio_numpy, inference

        out = inference(
            source=self._audio_data(wave, sr), target=self.reference,
            new_target_name=self.reference_path, diffusion_steps=diffusion_steps,
            inference_cfg_rate=0.7, f0_condition=False, auto_f0_adjust=False,
            semi_tone_shift=pitch, fp16=self.fp16, realtime=True,
        )
        return np.asarray(get_audio_numpy(out), dtype=np.float32)

    def serve(self) -> None:
        while True:
            try:
                header, audio = ipc.recv(_proto_in)
            except ipc.IpcClosed:
                return
            cmd = header.get("cmd")
            try:
                if cmd == "ping":
                    ipc.send(_proto_out, {"ok": True})
                elif cmd == "load":
                    ipc.send(_proto_out, self.load(header["reference"], bool(header.get("fp16", True))))
                elif cmd == "convert":
                    assert audio is not None, "convert needs audio"
                    sr = int(header["sr"])
                    y = self.convert(audio, sr, int(header.get("diffusion_steps", 25)),
                                     int(header.get("pitch", 0)))
                    ipc.send(_proto_out, {"ok": True, "sr": sr}, y)
                elif cmd == "stream_init":
                    ipc.send(_proto_out, self.stream_init(header))
                elif cmd == "stream_block":
                    assert audio is not None, "stream_block needs audio"
                    resp, y = self.stream_block(audio)
                    ipc.send(_proto_out, resp, y)
                elif cmd == "stream_reset":
                    ipc.send(_proto_out, self.stream_reset())
                elif cmd == "quit":
                    ipc.send(_proto_out, {"ok": True})
                    return
                else:
                    ipc.send(_proto_out, {"ok": False, "error": f"unknown command {cmd!r}"})
            except Exception as exc:
                traceback.print_exc()
                ipc.send(_proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def warmup() -> None:
    from types import SimpleNamespace

    from seed_vc.inference_realtime import load_models

    load_models(SimpleNamespace(f0_condition=False, checkpoint=None, config=None, fp16=False))
    print("seed-vc checkpoints ready", file=sys.stderr)


if __name__ == "__main__":
    # Checkpoints download into ./checkpoints relative to the working dir,
    # which the client sets to third_party/seed-vc.
    Path("checkpoints").mkdir(exist_ok=True)
    if "--warmup" in sys.argv:
        warmup()
    else:
        SeedVcWorker().serve()
