"""XTTS v2 worker: runs inside third_party/xtts/.venv, talks over stdin/stdout.

Commands (header ``cmd``):
  ping                                          -> {ok}
  load    refs(list of paths)                   -> {ok, sr}   (speaker latents, cached)
  speak   text language speed stability         -> several {ok, sr, more: true} + float32
                                                   frames, then {ok, done: true}
  quit

XTTS v2 clones a voice from a few seconds of reference audio in 17 languages
(en es fr de it pt pl tr ru nl cs ar zh-cn ja hu ko hi) and streams audio
while it generates. Started with --warmup by the installer to download the
checkpoint into ./models.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Protocol channel = the real stdout; everything else goes to stderr.
_proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr
_proto_in = sys.stdin.buffer

import numpy as np  # noqa: E402

from rvau.engine import ipc  # noqa: E402

MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
SAMPLE_RATE = 24_000


def model_files() -> tuple[Path, Path]:
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    from TTS.utils.manage import ModelManager

    _model_path, config_path, _ = ModelManager(output_prefix=Path.cwd() / "models",
                                              progress_bar=False).download_model(MODEL_NAME)
    # config.json, model.pth, vocab.json and speakers file share one folder.
    return Path(config_path).parent, Path(config_path)


class XttsWorker:
    def __init__(self) -> None:
        self.model: Any = None
        self._latents: dict[tuple[str, ...], tuple[Any, Any]] = {}
        self._current: tuple[Any, Any] | None = None

    def _load_model(self) -> Any:
        if self.model is None:
            import torch
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts

            model_dir, config_path = model_files()
            config = XttsConfig()
            config.load_json(str(config_path))
            model = Xtts.init_from_config(config)
            model.load_checkpoint(config, checkpoint_dir=str(model_dir), eval=True)
            if torch.cuda.is_available():
                model.cuda()
            self.model = model
        return self.model

    def load(self, refs: list[str]) -> dict[str, Any]:
        model = self._load_model()
        key = tuple(refs)
        if key not in self._latents:
            gpt, spk = model.get_conditioning_latents(audio_path=list(refs), gpt_cond_len=30,
                                                      max_ref_length=30)
            self._latents[key] = (gpt, spk)
        self._current = self._latents[key]
        return {"ok": True, "sr": SAMPLE_RATE}

    def speak(self, h: dict[str, Any]) -> None:
        if self._current is None:
            raise RuntimeError("load a reference first")
        gpt, spk = self._current
        s = float(np.clip(float(h.get("stability", 0.5)), 0.0, 1.0))
        chunks = self.model.inference_stream(
            str(h["text"]), str(h.get("language", "en")), gpt, spk,
            stream_chunk_size=int(h.get("chunk", 20)),
            speed=float(np.clip(float(h.get("speed", 1.0)), 0.5, 2.0)),
            temperature=0.85 - 0.35 * s, top_k=int(round(60 - 30 * s)), top_p=0.85,
            enable_text_splitting=False)
        for chunk in chunks:
            y = chunk.detach().float().cpu().numpy().astype(np.float32).ravel()
            ipc.send(_proto_out, {"ok": True, "sr": SAMPLE_RATE, "more": True}, y)
        ipc.send(_proto_out, {"ok": True, "done": True})

    def serve(self) -> None:
        while True:
            try:
                header, _audio = ipc.recv(_proto_in)
            except ipc.IpcClosed:
                return
            cmd = header.get("cmd")
            try:
                if cmd == "ping":
                    ipc.send(_proto_out, {"ok": True})
                elif cmd == "load":
                    ipc.send(_proto_out, self.load([str(r) for r in header["refs"]]))
                elif cmd == "speak":
                    self.speak(header)
                elif cmd == "quit":
                    ipc.send(_proto_out, {"ok": True})
                    return
                else:
                    ipc.send(_proto_out, {"ok": False, "error": f"unknown command {cmd!r}"})
            except Exception as exc:
                traceback.print_exc()
                ipc.send(_proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    if "--warmup" in sys.argv:
        # Import everything XTTS loads at run time, so a missing dependency
        # fails the install instead of the first voice build.
        from TTS.tts.configs.xtts_config import XttsConfig  # noqa: F401
        from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer  # noqa: F401
        from TTS.tts.models.xtts import Xtts  # noqa: F401

        d, c = model_files()
        print(f"xtts checkpoint ready in {d}", file=sys.stderr)
    else:
        XttsWorker().serve()
