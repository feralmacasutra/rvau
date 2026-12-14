"""Central paths and tunables shared by every RVAU subsystem.

Everything that later phases need to agree on (sample rates, block sizes,
folder layout) lives here so the ingest pipeline, trainer, TTS engine and
real-time router never drift apart.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

SUPPORTED_MEDIA_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".mp4", ".mkv", ".mov", ".wav", ".mp3", ".flac", ".m4a"}
)


@dataclass(frozen=True)
class AppPaths:
    """Filesystem layout. Override the root with the RVAU_HOME env var."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def voices(self) -> Path:
        """One sub-folder per voice profile: data/voices/<profile_id>/."""
        return self.data / "voices"

    @property
    def soundboard(self) -> Path:
        return self.data / "soundboard"

    @property
    def models(self) -> Path:
        """Shared pretrained weights (RMVPE, ContentVec, UVR/MDX, TTS bases)."""
        return self.root / "models"

    @property
    def third_party(self) -> Path:
        """Pinned upstream source checkouts (RVC, Seed-VC, GPT-SoVITS)."""
        return self.root / "third_party"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def settings_file(self) -> Path:
        return self.data / "settings.json"

    def ensure(self) -> None:
        for p in (self.data, self.voices, self.soundboard, self.models,
                  self.third_party, self.logs):
            p.mkdir(parents=True, exist_ok=True)

    @classmethod
    def default(cls) -> AppPaths:
        env = os.environ.get("RVAU_HOME")
        return cls(Path(env).expanduser().resolve() if env else PROJECT_ROOT)


@dataclass
class AudioSettings:
    """Real-time engine parameters (used from Phase 4 on)."""

    # Internal bus rate. 48 kHz is native for WASAPI, VB-Cable and Discord,
    # so the router never resamples on the output side.
    bus_sample_rate: int = 48_000
    # Frames per PortAudio callback. 480 @ 48 kHz = 10 ms.
    io_block_frames: int = 480
    # Inference hop for the voice changer. Larger = more stable, more latency.
    vc_block_ms: float = 80.0
    # Extra left context fed to the model each hop (not output).
    vc_context_ms: float = 200.0
    # SOLA cross-fade window and search range.
    sola_crossfade_ms: float = 20.0
    sola_search_ms: float = 12.0
    # Latency budget the UI warns against (spec: < 150 ms).
    latency_budget_ms: float = 150.0
    # Device selections, stored by name (indices change between boots).
    input_device: str | None = None
    monitor_device: str | None = None
    virtual_cable_device: str | None = None
    # Windows: prefer WASAPI (lowest shared-mode latency). Others: default API.
    preferred_host_api: str | None = "Windows WASAPI" if os.name == "nt" else None


@dataclass
class IngestSettings:
    """Dataset-prep parameters (Phase 2)."""

    dataset_sample_rate: int = 48_000
    target_lufs: float = -20.0
    true_peak_dbfs: float = -1.0
    min_utterance_s: float = 3.0
    max_utterance_s: float = 10.0
    reference_min_s: float = 5.0
    reference_max_s: float = 15.0
    # Clips shorter than this go zero-shot only (Seed-VC); longer get RVC training.
    rvc_min_total_speech_s: float = 120.0


@dataclass
class Settings:
    audio: AudioSettings = field(default_factory=AudioSettings)
    ingest: IngestSettings = field(default_factory=IngestSettings)
    # Hugging Face token for the gated pyannote diarisation model.
    hf_token_env_var: str = "HF_TOKEN"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Settings:
        audio_raw = {k: v for k, v in raw.get("audio", {}).items()
                     if k in AudioSettings.__dataclass_fields__}
        ingest_raw = {k: v for k, v in raw.get("ingest", {}).items()
                      if k in IngestSettings.__dataclass_fields__}
        return cls(
            audio=AudioSettings(**audio_raw),
            ingest=IngestSettings(**ingest_raw),
            hf_token_env_var=str(raw.get("hf_token_env_var", "HF_TOKEN")),
        )

    @classmethod
    def load(cls, paths: AppPaths | None = None) -> Settings:
        paths = paths or AppPaths.default()
        if paths.settings_file.is_file():
            try:
                return cls.from_dict(json.loads(paths.settings_file.read_text("utf-8")))
            except (json.JSONDecodeError, TypeError, ValueError):
                # A corrupt settings file must never stop the app from opening.
                backup = paths.settings_file.with_suffix(".corrupt.json")
                paths.settings_file.replace(backup)
        return cls()

    def save(self, paths: AppPaths | None = None) -> None:
        paths = paths or AppPaths.default()
        paths.data.mkdir(parents=True, exist_ok=True)
        tmp = paths.settings_file.with_suffix(".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        tmp.replace(paths.settings_file)  # atomic on NTFS and POSIX
