"""GPT-SoVITS streaming TTS: server lifecycle + chunked HTTP client.

The official ``api_v2.py`` server runs in GPT-SoVITS's own venv on
127.0.0.1. With ``streaming_mode`` 2/3 and ``gpt_streaming`` (v2ProPlus) it
emits audio as semantic tokens are decoded, which is what gets first sound
out within ~300–500 ms. The response is a WAV header followed by raw PCM16
chunks; :class:`PcmStreamParser` turns that byte stream into float32 blocks.
"""

from __future__ import annotations

import logging
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rvau.config import AppPaths
from rvau.engine.engines import EngineManager

log = logging.getLogger("rvau.gpt_sovits")

MODEL_FILES: dict[str, tuple[str, str]] = {
    # version: (t2s GPT weights, vits weights), relative to the GPT-SoVITS repo
    "v2ProPlus": ("GPT_SoVITS/pretrained_models/s1v3.ckpt",
                  "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"),
    "v2Pro": ("GPT_SoVITS/pretrained_models/s1v3.ckpt",
              "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth"),
    "v2": ("GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/"
           "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
           "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"),
}
LATENCY_MODES = {"fast": 3, "balanced": 2, "quality": 1}


class TtsServerError(RuntimeError):
    pass


class PcmStreamParser:
    """Incremental WAV parser: feed() bytes, get float32 samples back.

    Handles headers split across network chunks, extra RIFF chunks
    (LIST/fact) before ``data``, and PCM frames split mid-sample.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.sample_rate: int | None = None
        self.channels = 1
        self.sample_width = 2
        self._in_data = False

    def feed(self, data: bytes) -> np.ndarray:
        self._buf.extend(data)
        if not self._in_data and not self._parse_header():
            return np.zeros(0, dtype=np.float32)
        frame = self.sample_width * self.channels
        usable = len(self._buf) - (len(self._buf) % frame)
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        raw = bytes(self._buf[:usable])
        del self._buf[:usable]
        if self.sample_width == 2:
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif self.sample_width == 4:
            pcm = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        else:
            raise TtsServerError(f"unsupported sample width {self.sample_width}")
        if self.channels > 1:
            pcm = pcm.reshape(-1, self.channels).mean(axis=1)
        return pcm

    def _parse_header(self) -> bool:
        b = self._buf
        if len(b) < 12:
            return False
        if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
            raise TtsServerError("TTS server did not return WAV data")
        pos = 12
        while pos + 8 <= len(b):
            cid = bytes(b[pos:pos + 4])
            size = struct.unpack_from("<I", b, pos + 4)[0]
            if cid == b"fmt ":
                if pos + 8 + 16 > len(b):
                    return False
                fmt, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", b, pos + 8)
                self.channels, self.sample_rate, self.sample_width = ch, sr, bits // 8
                if fmt not in (1, 3):
                    raise TtsServerError(f"unsupported WAV format tag {fmt}")
            elif cid == b"data":
                if self.sample_rate is None:
                    raise TtsServerError("WAV data before fmt chunk")
                del b[:pos + 8]
                self._in_data = True
                return True
            pos += 8 + size + (size & 1)
        return False


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class TtsRequest:
    text: str
    text_lang: str
    ref_audio_path: str
    prompt_text: str
    prompt_lang: str
    aux_ref_audio_paths: list[str] = field(default_factory=list)
    speed: float = 1.0                 # 0.7–1.5
    stability: float = 0.5             # 0 = lively/varied, 1 = steady/consistent
    seed: int = -1
    latency_mode: str = "fast"

    def to_json(self, model_version: str) -> dict[str, Any]:
        s = float(np.clip(self.stability, 0.0, 1.0))
        mode = LATENCY_MODES.get(self.latency_mode, 3)
        body: dict[str, Any] = {
            "text": self.text, "text_lang": self.text_lang,
            "ref_audio_path": self.ref_audio_path, "aux_ref_audio_paths": self.aux_ref_audio_paths,
            "prompt_text": self.prompt_text, "prompt_lang": self.prompt_lang,
            # Stability maps onto sampling: steadier = lower temperature / top-k.
            "top_k": int(round(20 - 15 * s)), "top_p": 1.0, "temperature": 1.05 - 0.45 * s,
            "repetition_penalty": 1.35,
            "text_split_method": "cut0",   # RVAU splits clauses itself
            "batch_size": 1, "split_bucket": False, "parallel_infer": False,
            "speed_factor": float(np.clip(self.speed, 0.7, 1.5)),
            "fragment_interval": 0.07, "seed": self.seed,
            "media_type": "wav", "streaming_mode": mode,
        }
        if mode in (2, 3) and model_version in ("v2ProPlus",):
            body["gpt_streaming"] = True
        return body


class GptSovitsServer:
    """Owns the api_v2.py child process."""

    def __init__(self, paths: AppPaths | None = None, model_version: str = "v2ProPlus",
                 device: str | None = None, half: bool | None = None,
                 gpt_weights: Path | None = None, sovits_weights: Path | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.mgr = EngineManager(self.paths)
        if model_version not in MODEL_FILES:
            raise ValueError(f"model_version must be one of {list(MODEL_FILES)}")
        self.model_version = model_version
        if device is None or half is None:
            from rvau.system.hardware import detect_accelerator

            acc = detect_accelerator()
            device = device or ("cuda" if acc.backend == "cuda" else "cpu")
            half = acc.use_fp16 if half is None and acc.backend == "cuda" else bool(half)
        self.device = device
        self.half = bool(half)
        self.gpt_weights = gpt_weights
        self.sovits_weights = sovits_weights
        self.port = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_tail: deque[str] = deque(maxlen=60)
        self.log_path = self.paths.root / "logs" / "gpt-sovits.log"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def write_config(self) -> Path:
        import yaml

        root = self.mgr.gptsovits_dir
        base = root / "GPT_SoVITS" / "configs" / "tts_infer.yaml"
        cfg: dict[str, Any] = yaml.safe_load(base.read_text(encoding="utf-8")) if base.is_file() else {}
        t2s, vits = MODEL_FILES[self.model_version]
        cfg["custom"] = {
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "device": self.device, "is_half": self.half, "version": self.model_version,
            "t2s_weights_path": str(self.gpt_weights or t2s),
            "vits_weights_path": str(self.sovits_weights or vits),
        }
        out = root / "rvau_tts_infer.yaml"
        out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return out

    def start(self, timeout_s: float = 900.0) -> None:
        """First start on a new PC loads several models and can download
        helper data (language ID, G2P), so allow up to 15 minutes."""
        if self.running:
            return
        st = self.mgr.require("gpt-sovits")
        assert st.python is not None
        cfg = self.write_config()
        self.port = free_port()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        self._proc = subprocess.Popen(
            [str(st.python), "api_v2.py", "-a", "127.0.0.1", "-p", str(self.port), "-c", str(cfg)],
            cwd=self.mgr.gptsovits_dir, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, creationflags=flags)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("w", encoding="utf-8")
        threading.Thread(target=self._drain, daemon=True, name="gptsovits-log").start()
        self._wait_ready(timeout_s)

    def _drain(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw in self._proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            self._log_tail.append(line)
            try:
                self._log_file.write(line + "\n")
                self._log_file.flush()
            except (OSError, ValueError, AttributeError):
                pass
            log.debug("[gpt-sovits] %s", line)

    def _wait_ready(self, timeout_s: float) -> None:
        import httpx

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.running:
                raise TtsServerError(f"GPT-SoVITS server exited during startup (log: "
                                     f"{self.log_path}):\n"
                                     + "\n".join(list(self._log_tail)[-20:]))
            try:
                # /tts without params answers 400 once the app is serving.
                r = httpx.get(f"{self.base_url}/tts", timeout=2.0)
                if r.status_code in (200, 400, 422):
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        tail = "\n".join(list(self._log_tail)[-6:]) or "(it printed nothing)"
        self.stop()
        raise TtsServerError(f"GPT-SoVITS server not ready after {timeout_s:.0f}s. "
                             f"Log: {self.log_path}\n{tail}")

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def log_tail(self, n: int = 20) -> str:
        return "\n".join(list(self._log_tail)[-n:])


class GptSovitsClient:
    """Thread-safe streaming client. ``stream`` yields (sample_rate, float32 block)."""

    def __init__(self, server: GptSovitsServer) -> None:
        import httpx

        self.server = server
        self._http = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0))

    def stream(self, req: TtsRequest, cancel: threading.Event | None = None
               ) -> Iterator[tuple[int, np.ndarray]]:
        if not self.server.running:
            self.server.start()
        body = req.to_json(self.server.model_version)
        parser = PcmStreamParser()
        with self._http.stream("POST", f"{self.server.base_url}/tts", json=body) as r:
            if r.status_code != 200:
                r.read()
                raise TtsServerError(f"TTS failed ({r.status_code}): {r.text[:500]}")
            for chunk in r.iter_bytes():
                if cancel is not None and cancel.is_set():
                    return  # closing the response aborts generation server-side
                pcm = parser.feed(chunk)
                if pcm.size and parser.sample_rate:
                    yield parser.sample_rate, pcm

    def synthesize(self, req: TtsRequest) -> tuple[int, np.ndarray]:
        parts: list[np.ndarray] = []
        sr = 32_000
        for sr, block in self.stream(req):
            parts.append(block)
        return sr, (np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32))

    def close(self) -> None:
        self._http.close()
