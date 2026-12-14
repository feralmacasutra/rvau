"""Target-speaker selection with pyannote.audio.

Produces the time spans where *only* the target speaker is talking:
overlapped speech and every other speaker are removed. The target is the
dominant speaker by default, or the speaker closest to an enrollment clip
(a few seconds of the wanted voice) when one is supplied.

Without a Hugging Face token, diarisation is skipped and the whole VAD
output is kept (fine for single-speaker material such as voice memos).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rvau.pipeline.common import (
    CancelToken,
    IngestError,
    ProgressFn,
    Span,
    import_failure,
    merge_spans,
    null_progress,
)

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
EMBEDDING_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"


@dataclass
class DiarizationResult:
    target_label: str | None
    target_spans: list[Span]
    overlap_spans: list[Span]
    speaker_seconds: dict[str, float] = field(default_factory=dict)
    skipped_reason: str | None = None

    @property
    def target_share(self) -> float:
        total = sum(self.speaker_seconds.values())
        if not total or self.target_label is None:
            return 1.0
        return self.speaker_seconds.get(self.target_label, 0.0) / total


def hf_token(env_var: str = "HF_TOKEN") -> str | None:
    tok = os.environ.get(env_var) or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def _annotation_from_output(output: Any) -> tuple[Any, Any | None]:
    """pyannote 4 returns DiarizeOutput; 3.x returns an Annotation."""
    if hasattr(output, "speaker_diarization"):
        return output.speaker_diarization, getattr(output, "speaker_embeddings", None)
    return output, None


class SpeakerDiarizer:
    def __init__(self, token: str | None = None, device: str | None = None,
                 min_speakers: int | None = None, max_speakers: int | None = None) -> None:
        self._log = logging.getLogger("rvau.diarize")
        self.token = token if token is not None else hf_token()
        self.device = device
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self._pipeline: Any = None

    @property
    def available(self) -> bool:
        return self.token is not None

    def _load(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from pyannote.audio import Pipeline
        except Exception as exc:  # ImportError, or OSError from a DLL
            raise IngestError(import_failure("pyannote.audio", exc)) from exc
        try:
            pipe = Pipeline.from_pretrained(DIARIZATION_MODEL, token=self.token)
        except Exception as exc:
            raise IngestError(
                f"Could not load {DIARIZATION_MODEL}. Accept its terms on huggingface.co "
                f"and check your HF token. ({exc})") from exc
        if pipe is None:
            raise IngestError(f"{DIARIZATION_MODEL} returned no pipeline (token or terms issue).")
        if self.device:
            pipe.to(torch.device(self.device))
        self._pipeline = pipe
        return pipe

    def run(self, wav_16k: Path, enrollment: np.ndarray | None = None,
            progress: ProgressFn = null_progress, cancel: CancelToken | None = None,
            stage: str = "diarize") -> DiarizationResult:
        if not self.available:
            return DiarizationResult(None, [], [], skipped_reason="no Hugging Face token")
        if cancel is not None:
            cancel.raise_if_cancelled()
        pipe = self._load()
        progress(stage, 0.05, "Separating speakers")

        hook = _ProgressHook(progress, stage, cancel)
        kwargs: dict[str, Any] = {"hook": hook}
        if self.min_speakers is not None:
            kwargs["min_speakers"] = self.min_speakers
        if self.max_speakers is not None:
            kwargs["max_speakers"] = self.max_speakers
        # Pass the file path: pyannote streams it in chunks, so multi-hour
        # inputs never load fully into RAM.
        output = pipe(str(wav_16k), **kwargs)
        annotation, embeddings = _annotation_from_output(output)

        seconds: dict[str, float] = {}
        per_speaker: dict[str, list[Span]] = {}
        for segment, _track, label in annotation.itertracks(yield_label=True):
            sp = Span(float(segment.start), float(segment.end))
            seconds[label] = seconds.get(label, 0.0) + sp.duration
            per_speaker.setdefault(label, []).append(sp)
        if not seconds:
            return DiarizationResult(None, [], [], skipped_reason="no speakers found")

        overlap = [Span(float(s.start), float(s.end)) for s in annotation.get_overlap()]
        labels = list(annotation.labels())
        target = self._choose_target(labels, seconds, embeddings, enrollment, wav_16k)
        progress(stage, 1.0, f"Target speaker {target}: {seconds[target]:.0f}s of "
                             f"{sum(seconds.values()):.0f}s")
        return DiarizationResult(
            target_label=target,
            target_spans=merge_spans(per_speaker[target]),
            overlap_spans=merge_spans(overlap),
            speaker_seconds=seconds,
        )

    def _choose_target(self, labels: list[str], seconds: dict[str, float],
                       embeddings: Any, enrollment: np.ndarray | None, wav_16k: Path) -> str:
        dominant = max(seconds, key=seconds.__getitem__)
        if enrollment is None or embeddings is None or len(labels) < 2:
            return dominant
        try:
            ref = self._embed(enrollment)
        except Exception as exc:
            self._log.warning("Enrollment embedding failed (%s); using dominant speaker", exc)
            return dominant
        emb = np.asarray(embeddings, dtype=np.float64)
        sims = [cosine(ref, emb[i]) for i in range(min(len(labels), emb.shape[0]))]
        best = int(np.nanargmax(sims))
        self._log.info("Enrollment similarity per speaker: %s",
                       dict(zip(labels, np.round(sims, 3), strict=False)))
        return labels[best]

    def _embed(self, audio_16k: np.ndarray) -> np.ndarray:
        import torch
        from pyannote.audio import Inference, Model

        model = Model.from_pretrained(EMBEDDING_MODEL, token=self.token)
        inference = Inference(model, window="whole")
        if self.device:
            inference.to(torch.device(self.device))
        wav = torch.from_numpy(audio_16k.astype(np.float32))[None, :]
        return np.asarray(inference({"waveform": wav, "sample_rate": 16_000}), dtype=np.float64)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel()
    b = b.ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else float("nan")


class _ProgressHook:
    """pyannote calls hook(step_name, artifact, completed=, total=)."""

    def __init__(self, progress: ProgressFn, stage: str, cancel: CancelToken | None) -> None:
        self.progress = progress
        self.stage = stage
        self.cancel = cancel

    def __enter__(self) -> _ProgressHook:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __call__(self, step_name: str, step_artifact: Any, file: Any = None,
                 total: int | None = None, completed: int | None = None) -> None:
        if self.cancel is not None:
            self.cancel.raise_if_cancelled()
        if total and completed is not None:
            # segmentation ~ first half, embeddings ~ second half of the time
            base, span = (0.05, 0.45) if "segment" in step_name else (0.5, 0.45)
            self.progress(self.stage, base + span * completed / total, f"Diarisation: {step_name}")


def write_16k_copy(src: Path, dest: Path) -> Path:
    """Stream-convert a vocal stem to 16 kHz mono PCM16 for VAD/diarisation."""
    import soxr

    info = sf.info(str(src))
    block = info.samplerate * 60
    resampler = soxr.ResampleStream(info.samplerate, 16_000, 1, dtype="float32", quality="HQ")
    tmp = dest.with_suffix(".partial.wav")
    with sf.SoundFile(str(src)) as fin, sf.SoundFile(str(tmp), "w", 16_000, 1, "PCM_16",
                                                       format="WAV") as fout:
        while True:
            chunk = fin.read(block, dtype="float32", always_2d=True)
            last = chunk.shape[0] < block
            mono = chunk.mean(axis=1) if chunk.shape[1] > 1 else chunk[:, 0]
            fout.write(resampler.resample_chunk(np.ascontiguousarray(mono), last=last))
            if last:
                break
    tmp.replace(dest)
    return dest
