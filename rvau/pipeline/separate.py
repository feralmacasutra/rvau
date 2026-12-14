"""Vocal isolation and de-reverb with the UVR5 model zoo (python-audio-separator).

Two passes, each optional:

1. **Vocals**: strip music/SFX. Default BS-RoFormer (best vocal SDR in the
   zoo); MDX-Net Voc FT and Demucs v4 htdemucs_ft are selectable.
2. **De-reverb / de-echo**: strip room tone so the clone does not learn
   the recording space. Default MelBand-RoFormer de-reverb; the classic
   VR-arch UVR-DeEcho-DeReverb is the lighter alternative.

An optional 3rd pass denoises (broadband hiss, fans) for phone/stream rips.
Long inputs are processed in fixed chunks by audio-separator itself
(``chunk_duration``) so VRAM use is flat for multi-hour files.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rvau.pipeline.common import CancelToken, IngestError, ProgressFn, import_failure, null_progress
from rvau.system.hardware import detect_accelerator


@dataclass(frozen=True)
class SeparationModel:
    filename: str
    target_stem: str   # stem we keep, matched case-insensitively in output names
    label: str


VOCAL_MODELS: dict[str, SeparationModel] = {
    "bs_roformer": SeparationModel("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "vocals",
                                   "BS-RoFormer (best quality, GPU recommended)"),
    "mdx_voc_ft": SeparationModel("UVR-MDX-NET-Voc_FT.onnx", "vocals",
                                  "MDX-Net Voc FT (fast, ONNX)"),
    "demucs_ft": SeparationModel("htdemucs_ft.yaml", "vocals", "Demucs v4 htdemucs_ft"),
}
DEREVERB_MODELS: dict[str, SeparationModel] = {
    "mel_roformer": SeparationModel("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
                                    "noreverb", "MelBand-RoFormer De-Reverb"),
    "uvr_deecho": SeparationModel("UVR-DeEcho-DeReverb.pth", "no reverb",
                                  "UVR DeEcho-DeReverb (VR arch, lighter)"),
}
DENOISE_MODELS: dict[str, SeparationModel] = {
    "mel_roformer": SeparationModel("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
                                    "dry", "MelBand-RoFormer Denoise"),
    "uvr_denoise": SeparationModel("UVR-DeNoise.pth", "no noise", "UVR DeNoise (VR arch)"),
}


@dataclass
class SeparationConfig:
    vocal_model: str | None = "bs_roformer"     # None = input is already clean speech
    dereverb_model: str | None = "mel_roformer"
    denoise_model: str | None = None
    chunk_duration_s: float = 600.0
    sample_rate: int = 48_000


class VocalSeparator:
    """Loads separation models lazily into a shared model directory."""

    def __init__(self, model_dir: Path, config: SeparationConfig) -> None:
        self.model_dir = model_dir
        self.config = config
        self._accel = detect_accelerator()
        self._log = logging.getLogger("rvau.separate")

    def _new_separator(self, output_dir: Path) -> Any:
        try:
            from audio_separator.separator import Separator
        except Exception as exc:  # ImportError, or OSError from a DLL that won't load
            raise IngestError(import_failure("audio-separator", exc)) from exc
        return Separator(
            log_level=logging.WARNING,
            model_file_dir=str(self.model_dir),
            output_dir=str(output_dir),
            output_format="WAV",
            sample_rate=self.config.sample_rate,
            # Autocast fp16 on capable CUDA GPUs; never on GTX 16xx/Pascal.
            use_autocast=self._accel.backend == "cuda" and self._accel.use_fp16,
            chunk_duration=self.config.chunk_duration_s,
            # Keep peaks untouched; loudness is handled by our own LUFS stage.
            normalization_threshold=1.0,
        )

    def _run_pass(self, model: SeparationModel, src: Path, dest: Path, stage: str,
                  progress: ProgressFn, cancel: CancelToken | None) -> Path:
        if cancel is not None:
            cancel.raise_if_cancelled()
        progress(stage, 0.0, f"{model.label}: loading model (first run downloads it)")
        with tempfile.TemporaryDirectory(prefix="rvau_sep_", dir=dest.parent) as tmpdir:
            tmp = Path(tmpdir)
            sep = self._new_separator(tmp)
            try:
                sep.load_model(model_filename=model.filename)
            except Exception as exc:
                raise IngestError(f"Could not load separation model {model.filename}: {exc}") \
                    from exc
            progress(stage, 0.1, f"{model.label}: processing {src.name}")
            try:
                outputs = [Path(p) for p in sep.separate(str(src))]
            except Exception as exc:
                raise IngestError(f"{model.label} failed on {src.name}: {exc}") from exc
            finally:
                _release_gpu()
            picked = pick_stem(outputs, model.target_stem, tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(picked), dest)
        progress(stage, 1.0, f"{model.label}: done")
        return dest

    def process(self, src: Path, work_dir: Path, progress: ProgressFn = null_progress,
                cancel: CancelToken | None = None) -> Path:
        """Run the configured passes. Returns the path of the cleanest stem.

        Each pass writes ``<stem>.<pass>.wav`` in ``work_dir`` and is skipped
        when that file already exists, so an interrupted import resumes.
        """
        current = src
        passes: list[tuple[str, dict[str, SeparationModel], str | None]] = [
            ("vocals", VOCAL_MODELS, self.config.vocal_model),
            ("dereverb", DEREVERB_MODELS, self.config.dereverb_model),
            ("denoise", DENOISE_MODELS, self.config.denoise_model),
        ]
        for name, table, key in passes:
            if key is None:
                continue
            if key not in table:
                raise IngestError(f"Unknown {name} model '{key}'. Options: {', '.join(table)}")
            dest = work_dir / f"{src.stem}.{name}.wav"
            if dest.exists() and dest.stat().st_size > 1024:
                progress(f"separate:{name}", 1.0, f"Reusing {dest.name}")
            else:
                self._run_pass(table[key], current, dest, f"separate:{name}", progress, cancel)
            current = dest
        return current


def pick_stem(outputs: list[Path], target_stem: str, output_dir: Path) -> Path:
    """Find the kept stem among audio-separator outputs.

    Output names look like ``<input>_(Vocals)_<model>.wav`` /
    ``<input>_(No Reverb)_<model>.wav``; paths may be relative to output_dir.
    """
    resolved = [p if p.is_absolute() else output_dir / p for p in outputs]
    if not resolved:
        resolved = sorted(output_dir.glob("*.wav"))
    want = target_stem.lower().replace(" ", "")
    for p in resolved:
        tag = p.stem.lower().replace(" ", "")
        if f"({want})" in tag:
            return p
    # Fallback: substring match, but never pick the complementary stem
    # ("reverb" is inside "noreverb", "vocals" inside "instrumental" is not).
    for p in resolved:
        tag = p.stem.lower().replace(" ", "")
        if want in tag and f"(no{want})" not in tag:
            return p
    raise IngestError(f"Separator produced no '{target_stem}' stem "
                      f"(got: {', '.join(p.name for p in resolved) or 'nothing'})")


def _release_gpu() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
