"""Shared UI state: one place that listens to the engine and re-broadcasts.

Views connect to these signals instead of talking to the WebSocket
themselves, so every view shows the same library, voice and meters.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

from rvau.ui.client import EngineClient, EventStream


class AppState(QObject):
    library_changed = Signal(list)       # list[dict] voice entries
    soundboard_changed = Signal(list)    # list[dict] pads
    voice_changed = Signal(dict)         # {"state", "profile_id", "engine", "error", "tts_ready"}
    stats = Signal(dict)                 # meters frame
    job = Signal(dict)                   # one job's latest state
    tts_event = Signal(dict)             # {"kind", "uid", "info"}
    connection = Signal(bool)
    message = Signal(str, str)           # (level, text) for the status bar

    def __init__(self, client: EngineClient, events: EventStream,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.client = client
        self.events = events
        self.library: list[dict[str, Any]] = []
        self.pads: list[dict[str, Any]] = []
        self.voice: dict[str, Any] = {"state": "none", "profile_id": None}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.last_stats: dict[str, Any] = {}
        events.received.connect(self._on_event)
        events.connected.connect(self._on_connected)
        events.disconnected.connect(lambda: self.connection.emit(False))
        client.error.connect(lambda m: self.message.emit("error", m))

    # ------------------------------------------------------------------ refresh
    def refresh_library(self) -> None:
        self.client.get("/api/profiles", self._set_library)

    def refresh_soundboard(self) -> None:
        self.client.get("/api/soundboard", self._set_pads)

    def _set_library(self, data: Any) -> None:
        self.library = list(data or [])
        self.library_changed.emit(self.library)

    def _set_pads(self, data: Any) -> None:
        self.pads = list(data or [])
        self.soundboard_changed.emit(self.pads)

    def profile(self, profile_id: str | None) -> dict[str, Any] | None:
        return next((p for p in self.library if p.get("id") == profile_id), None)

    # ------------------------------------------------------------------ events
    def _on_connected(self) -> None:
        self.connection.emit(True)
        self.refresh_library()
        self.refresh_soundboard()

    def _on_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("type")
        if kind == "stats":
            self.last_stats = ev
            self.stats.emit(ev)
        elif kind == "job":
            j = ev["job"]
            self.jobs[j["id"]] = j
            self.job.emit(j)
            if j["state"] == "failed":
                self.message.emit("error", f"{j['title']} failed: {j.get('error')}")
            elif j["state"] == "done":
                self.message.emit("info", f"{j['title']} finished.")
        elif kind == "hello":
            for j in ev.get("jobs", []):
                self.jobs[j["id"]] = j
                self.job.emit(j)
            self._set_voice(ev.get("voice") or {})
        elif kind == "voice":
            self._set_voice(ev)
            if ev.get("state") == "failed":
                self.message.emit("error", f"Voice failed to load: {ev.get('error')}")
        elif kind == "library":
            self.refresh_library()
        elif kind == "soundboard":
            self.refresh_soundboard()
        elif kind == "tts":
            self.tts_event.emit(ev)
            if ev.get("kind") == "error":
                self.message.emit("error", f"TTS: {ev.get('info', {}).get('error')}")
        elif kind == "log":
            self.message.emit(str(ev.get("level", "info")), str(ev.get("message", "")))

    def _set_voice(self, v: dict[str, Any]) -> None:
        self.voice = {k: v.get(k) for k in ("state", "profile_id", "engine", "error", "tts_ready")}
        self.voice_changed.emit(self.voice)
