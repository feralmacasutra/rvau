"""Reference-clip transcription (faster-whisper).

GPT-SoVITS conditions on the reference audio *and its exact transcript*;
a wrong prompt text is the most common cause of garbled zero-shot TTS.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("rvau.asr")

# Whisper language code -> GPT-SoVITS prompt_lang / text_lang.
GPT_SOVITS_LANGS: dict[str, str] = {"en": "en", "zh": "zh", "ja": "ja", "ko": "ko", "yue": "yue"}


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str              # whisper code
    language_probability: float
    gpt_sovits_lang: str | None  # None = language not supported by GPT-SoVITS


def _add_torch_dll_dir() -> None:
    """ctranslate2 on Windows needs cuBLAS/cuDNN DLLs; torch's CUDA wheel ships them."""
    if sys.platform != "win32":
        return
    try:
        import torch

        lib = Path(torch.__file__).parent / "lib"
        if lib.is_dir():
            os.add_dll_directory(str(lib))
            os.environ["PATH"] = f"{lib};{os.environ.get('PATH', '')}"
    except Exception:
        pass


def load_audio_16k(path: Path) -> Any:
    """Mono float32 at 16 kHz, the input faster-whisper expects for arrays."""
    import numpy as np
    import soundfile as sf
    import soxr

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        mono = soxr.resample(mono, sr, 16000)
    return np.ascontiguousarray(mono, dtype=np.float32)


class ReferenceTranscriber:
    def __init__(self, device: str = "auto", model_size: str | None = None) -> None:
        self.device = device
        self.model_size = model_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        _add_torch_dll_dir()
        from faster_whisper import WhisperModel

        from rvau.system.hardware import detect_accelerator

        acc = detect_accelerator()
        use_cuda = self.device in ("auto", "cuda") and acc.backend == "cuda"
        size = self.model_size or ("large-v3-turbo" if use_cuda else "small")
        if use_cuda:
            try:
                self._model = WhisperModel(size, device="cuda",
                                           compute_type="float16" if acc.use_fp16 else "float32")
                return self._model
            except Exception as exc:
                log.warning("faster-whisper CUDA init failed (%s); falling back to CPU", exc)
        self._model = WhisperModel(size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, wav: Path, language: str | None = None) -> Transcript:
        model = self._load()
        # Decode ourselves: faster-whisper's own decoder (PyAV) breaks with new
        # PyAV releases ("open() got an unexpected keyword argument 'metadata_errors'").
        audio = load_audio_16k(wav)
        segments, info = model.transcribe(audio, language=language, beam_size=5,
                                          vad_filter=False, condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        lang = str(info.language)
        return Transcript(text=text, language=lang,
                          language_probability=float(info.language_probability),
                          gpt_sovits_lang=GPT_SOVITS_LANGS.get(lang))
