"""Request bodies for the engine API (pydantic v2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

DeviceSel = int | str | None


class ImportRequest(BaseModel):
    """Create a voice from local media files (the UI and engine share a disk)."""

    name: str = Field(min_length=1, max_length=64)
    files: list[str] = Field(min_length=1)
    consent: Literal["self", "authorized"]
    consent_confirmed: bool                      # the user ticked the statement box
    voice_owner: str | None = None
    diarize: bool = True
    num_speakers: int | None = Field(default=None, ge=1, le=20)
    enrollment_file: str | None = None
    build_after: bool = True
    train_rvc: Literal["auto", "yes", "no"] = "auto"
    rvc_epochs: int | None = Field(default=None, ge=1, le=2000)
    language: str | None = None

    @field_validator("consent_confirmed")
    @classmethod
    def _must_confirm(cls, v: bool) -> bool:
        if not v:
            raise ValueError("You must confirm you have the right to use this voice.")
        return v


class BuildRequest(BaseModel):
    train_rvc: Literal["auto", "yes", "no"] = "auto"
    rvc_epochs: int | None = Field(default=None, ge=1, le=2000)
    language: str | None = None
    previews: bool = True


class LiveStartRequest(BaseModel):
    input: DeviceSel = None
    cable: DeviceSel = "auto"
    monitor: DeviceSel = None
    profile_id: str | None = None
    engine: Literal["rvc", "seed-vc"] | None = None


class LoadVoiceRequest(BaseModel):
    profile_id: str | None                 # None = unload (dry mic)
    engine: Literal["rvc", "seed-vc"] | None = None
    with_tts: bool = True


class ControlsPatch(BaseModel):
    live_enabled: bool | None = None
    bypass: bool | None = None
    pitch: int | None = Field(default=None, ge=-12, le=12)
    index_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    formant: float | None = Field(default=None, ge=-6.0, le=6.0)
    gate_db: float | None = Field(default=None, ge=-90.0, le=0.0)
    voice_gain_db: float | None = Field(default=None, ge=-60.0, le=12.0)
    tts_gain_db: float | None = Field(default=None, ge=-60.0, le=12.0)
    board_gain_db: float | None = Field(default=None, ge=-60.0, le=12.0)
    master_gain_db: float | None = Field(default=None, ge=-60.0, le=12.0)
    ducking: bool | None = None
    duck_db: float | None = Field(default=None, ge=-60.0, le=0.0)
    duck_attack_ms: float | None = Field(default=None, ge=1.0, le=500.0)
    duck_release_ms: float | None = Field(default=None, ge=10.0, le=3000.0)
    monitor_enabled: bool | None = None
    monitor_gain_db: float | None = Field(default=None, ge=-60.0, le=12.0)
    monitor_voice: bool | None = None


class TtsSettingsBody(BaseModel):
    speed: float = Field(default=1.0, ge=0.7, le=1.5)
    pitch_semitones: int = Field(default=0, ge=-12, le=12)
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    style_reference: str | None = None
    seed: int = -1
    latency_mode: Literal["fast", "balanced", "quality"] = "fast"
    rvc_timbre_pass: bool = False
    rvc_index_rate: float = Field(default=0.5, ge=0.0, le=1.0)


class SpeakRequest(TtsSettingsBody):
    text: str = Field(min_length=1, max_length=5000)


class ExportRequest(TtsSettingsBody):
    text: str = Field(min_length=1, max_length=5000)
    dest: str                               # absolute .wav path chosen in a save dialog


class PadFileRequest(BaseModel):
    path: str
    label: str | None = None
    hotkey: str | None = None
    mode: Literal["oneshot", "restart", "toggle"] = "restart"


class PadTtsRequest(TtsSettingsBody):
    text: str = Field(min_length=1, max_length=1000)
    label: str | None = None
    hotkey: str | None = None


class PadPatch(BaseModel):
    label: str | None = None
    hotkey: str | None = None
    clear_hotkey: bool = False
    gain_db: float | None = Field(default=None, ge=-40.0, le=12.0)
    mode: Literal["oneshot", "restart", "toggle"] | None = None
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")


class PadExportRequest(BaseModel):
    dest: str


class HotkeysBody(BaseModel):
    bindings: dict[str, str]


class AudioSettingsPatch(BaseModel):
    io_block_frames: int | None = Field(default=None, ge=64, le=4096)
    vc_block_ms: float | None = Field(default=None, ge=20.0, le=500.0)
    vc_context_ms: float | None = Field(default=None, ge=0.0, le=2000.0)
    sola_crossfade_ms: float | None = Field(default=None, ge=2.0, le=100.0)
    sola_search_ms: float | None = Field(default=None, ge=0.0, le=50.0)
    latency_budget_ms: float | None = Field(default=None, ge=20.0, le=2000.0)
    input_device: str | None = None
    monitor_device: str | None = None
    virtual_cable_device: str | None = None


class HfTokenBody(BaseModel):
    token: str = Field(min_length=8)
