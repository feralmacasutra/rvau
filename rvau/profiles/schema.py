"""The unified RVAU voice profile (profile.json).

One profile = one voice, usable by every engine:

* ``zero_shot``  Seed-VC live conversion from the reference clip (always present)
* ``rvc``        fine-tuned RVC v2 weights + faiss index (long-form datasets)
* ``tts``        GPT-SoVITS reference clip + transcript (+ optional RVC timbre pass)

Paths are stored relative to the profile folder so a profile can be zipped
and moved between machines.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = 1


class BuildState(StrEnum):
    MISSING = "missing"
    PENDING = "pending"
    RUNNING = "running"
    READY = "ready"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ReferenceClip(BaseModel):
    file: str                              # relative to the profile dir
    duration_s: float
    transcript: str | None = None
    language: str | None = None           # GPT-SoVITS code: en, zh, ja, ko, yue, all_zh, ...
    score: float | None = None


class ZeroShotSection(BaseModel):
    engine: Literal["seed-vc"] = "seed-vc"
    state: BuildState = BuildState.MISSING
    reference: ReferenceClip | None = None
    # Seed-VC accepts up to ~25 s of reference; longer slows every block.
    diffusion_steps_live: int = 8
    diffusion_steps_offline: int = 25
    preview_file: str | None = None
    error: str | None = None


class RvcSection(BaseModel):
    engine: Literal["applio-rvc"] = "applio-rvc"
    state: BuildState = BuildState.MISSING
    model_file: str | None = None          # .pth (generator weights)
    index_file: str | None = None          # .index (faiss retrieval)
    sample_rate: int = 48_000
    f0_method: Literal["rmvpe", "fcpe", "crepe"] = "rmvpe"
    embedder: str = "contentvec"
    epochs_trained: int = 0
    total_epochs: int = 0
    batch_size: int = 0
    dataset_seconds: float = 0.0
    preview_file: str | None = None
    error: str | None = None


class TtsSection(BaseModel):
    engine: Literal["gpt-sovits", "xtts"] = "gpt-sovits"  # xtts: fr/de/es/... (17 languages)
    model_version: str = "v2ProPlus"
    state: BuildState = BuildState.MISSING
    reference: ReferenceClip | None = None  # GPT-SoVITS requires a 3–10 s prompt
    aux_references: list[str] = Field(default_factory=list)  # style/emotion seeds
    rvc_timbre_pass: bool = False           # hybrid mode: TTS -> profile RVC model
    preview_file: str | None = None
    error: str | None = None


class VoiceProfile(BaseModel):
    schema_version: int = SCHEMA_VERSION
    id: str
    name: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    consent_file: str = "consent.json"
    dataset_dir: str = "dataset/wavs"
    dataset_seconds: float = 0.0
    dataset_clips: int = 0
    zero_shot: ZeroShotSection = Field(default_factory=ZeroShotSection)
    rvc: RvcSection = Field(default_factory=RvcSection)
    tts: TtsSection = Field(default_factory=TtsSection)
    notes: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _safe_id(cls, v: str) -> str:
        if not v or any(c in v for c in "/\\:*?\"<>|") or v in {".", ".."}:
            raise ValueError(f"unsafe profile id {v!r}")
        return v

    # ---- derived -------------------------------------------------------
    @property
    def live_engine(self) -> Literal["rvc", "seed-vc", "none"]:
        """Best available engine for the live voice changer."""
        if self.rvc.state is BuildState.READY:
            return "rvc"
        if self.zero_shot.state is BuildState.READY:
            return "seed-vc"
        return "none"

    @property
    def tts_ready(self) -> bool:
        return self.tts.state is BuildState.READY and self.tts.reference is not None

    def touch(self) -> None:
        self.updated_at = datetime.now(UTC).isoformat(timespec="seconds")

    def resolve(self, profile_dir: Path, rel: str | None) -> Path | None:
        return (profile_dir / rel) if rel else None
