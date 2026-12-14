"""Live Mic Rack: devices, voice, voice-changer dials, mixer, meters and latency."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rvau.ui.state import AppState
from rvau.ui.widgets import HistoryGraph, LabeledDial, LabeledSlider, LatencyBadge, Led, LevelMeter


def _db(v: float) -> str:
    return f"{v:+.0f} dB" if v > -60 else "off"


def _looks_virtual(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("cable", "voicemeeter", "blackhole", "virtual", "rvau"))


class MicRack(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.client = state.client
        self._pending: dict[str, Any] = {}
        self._flush = QTimer(self)
        self._flush.setSingleShot(True)
        self._flush.setInterval(40)        # coalesce dial drags into ~25 PATCHes/s
        self._flush.timeout.connect(self._send_controls)
        self._running = False
        self._budget = 150.0

        root = QVBoxLayout(self)
        root.setSpacing(12)
        root.addLayout(self._build_top())
        mid = QHBoxLayout()
        mid.setSpacing(12)
        mid.addWidget(self._build_dials(), 3)
        mid.addWidget(self._build_meters(), 2)
        root.addLayout(mid)
        root.addWidget(self._build_mixer())
        root.addStretch(1)

        state.library_changed.connect(self._fill_voices)
        state.voice_changed.connect(self._on_voice)
        state.stats.connect(self._on_stats)
        state.connection.connect(self._on_connection)

    # ------------------------------------------------------------------ layout
    def _build_top(self) -> QHBoxLayout:
        top = QHBoxLayout()
        dev = QGroupBox("Audio devices")
        f = QFormLayout(dev)
        self.in_combo, self.cable_combo, self.mon_combo = QComboBox(), QComboBox(), QComboBox()
        for c in (self.in_combo, self.cable_combo, self.mon_combo):
            c.setMinimumWidth(260)
        f.addRow("Microphone", self.in_combo)
        f.addRow("Virtual mic (to apps)", self.cable_combo)
        f.addRow("Headphones monitor", self.mon_combo)
        self.cable_hint = QLabel()
        self.cable_hint.setWordWrap(True)
        self.cable_hint.setObjectName("hint")
        f.addRow(self.cable_hint)
        refresh = QPushButton("Refresh devices")
        refresh.clicked.connect(self.refresh_devices)
        f.addRow(refresh)
        top.addWidget(dev, 3)

        voice = QGroupBox("Voice")
        v = QFormLayout(voice)
        self.voice_combo = QComboBox()
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Best available", None)
        self.engine_combo.addItem("RVC (trained, lowest latency)", "rvc")
        self.engine_combo.addItem("Seed-VC (zero-shot)", "seed-vc")
        v.addRow("Voice", self.voice_combo)
        v.addRow("Engine", self.engine_combo)
        row = QHBoxLayout()
        self.load_btn = QPushButton("Load voice")
        self.load_btn.clicked.connect(self.load_voice)
        self.unload_btn = QPushButton("Unload")
        self.unload_btn.clicked.connect(lambda: self._load(None, None))
        row.addWidget(self.load_btn)
        row.addWidget(self.unload_btn)
        v.addRow(row)
        self.voice_status = QLabel("No voice loaded: the mic passes through unchanged.")
        self.voice_status.setWordWrap(True)
        self.voice_status.setObjectName("hint")
        v.addRow(self.voice_status)
        top.addWidget(voice, 2)

        power = QVBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("bigButton")
        self.start_btn.setCheckable(True)
        self.start_btn.setMinimumSize(140, 64)
        self.start_btn.clicked.connect(self.toggle_running)
        power.addWidget(self.start_btn)
        self.live_btn = self._toggle("Voice ON", True, "live_enabled",
                                     "Mute/unmute your live voice (F11).")
        self.bypass_btn = self._toggle("Bypass", False, "bypass",
                                       "Send your real voice instead of the converted one (F10).")
        power.addWidget(self.live_btn)
        power.addWidget(self.bypass_btn)
        power.addStretch(1)
        top.addLayout(power)
        return top

    def _toggle(self, text: str, checked: bool, key: str, tip: str) -> QPushButton:
        b = QPushButton(text)
        b.setCheckable(True)
        b.setChecked(checked)
        b.setToolTip(tip)
        b.toggled.connect(lambda on: self._set(key, on))
        return b

    def _build_dials(self) -> QGroupBox:
        box = QGroupBox("Voice changer")
        g = QGridLayout(box)
        self.pitch = LabeledDial("Pitch", -12, 12, 0, 1, lambda v: f"{v:+.0f} st",
                                 "Semitones. +12 = one octave up (e.g. male → female).")
        self.index = LabeledDial("Index rate", 0, 1, 0.5, 0.05, lambda v: f"{v:.2f}",
                                 "RVC only: how strongly the trained voice's timbre is enforced. "
                                 "Higher = more like the target, lower = clearer diction.")
        self.formant = LabeledDial("Formant", -6, 6, 0, 0.5, lambda v: f"{v:+.1f}",
                                   "RVC only: shifts vocal-tract size (deeper ↔ brighter) "
                                   "without changing pitch.")
        self.gate = LabeledDial("Noise gate", -80, -20, -50, 1, lambda v: f"{v:.0f} dB",
                                "Input below this level is treated as silence (no conversion).")
        for i, (d, key) in enumerate(((self.pitch, "pitch"), (self.index, "index_rate"),
                                      (self.formant, "formant"), (self.gate, "gate_db"))):
            g.addWidget(d, 0, i)
            if key == "pitch":
                d.value_changed.connect(lambda v: self._set("pitch", int(round(v))))
            else:
                d.value_changed.connect(lambda v, k=key: self._set(k, v))
        self.graph = HistoryGraph(maxlen=600, lo=0, hi=400, budget=150)
        g.addWidget(QLabel("Latency (last 30 s)"), 1, 0, 1, 4)
        g.addWidget(self.graph, 2, 0, 1, 4)
        return box

    def _build_meters(self) -> QGroupBox:
        box = QGroupBox("Meters")
        lay = QHBoxLayout(box)
        meters = QHBoxLayout()
        self.in_meter = LevelMeter("Mic input")
        self.out_meter = LevelMeter("Virtual mic output")
        for m, name in ((self.in_meter, "IN"), (self.out_meter, "OUT")):
            col = QVBoxLayout()
            col.addWidget(m, 1, Qt.AlignmentFlag.AlignHCenter)
            lbl = QLabel(name)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(lbl)
            meters.addLayout(col)
        lay.addLayout(meters)

        info = QFormLayout()
        self.latency = LatencyBadge()
        info.addRow("Latency", self.latency)
        self.infer_lbl, self.buf_lbl = QLabel("—"), QLabel("—")
        self.under_lbl, self.late_lbl = QLabel("0"), QLabel("0")
        self.engine_lbl = QLabel("—")
        info.addRow("Engine", self.engine_lbl)
        info.addRow("Inference", self.infer_lbl)
        info.addRow("Buffered", self.buf_lbl)
        info.addRow("Dropouts", self.under_lbl)
        info.addRow("Late blocks", self.late_lbl)
        leds = QHBoxLayout()
        self.gate_led = Led("Gate open (voice detected)")
        self.tts_led = Led("TTS speaking")
        self.board_led = Led("Soundboard playing")
        for led, name in ((self.gate_led, "Voice"), (self.tts_led, "TTS"),
                          (self.board_led, "Board")):
            leds.addWidget(led)
            leds.addWidget(QLabel(name))
        leds.addStretch(1)
        info.addRow(leds)
        lay.addLayout(info, 1)
        return box

    def _build_mixer(self) -> QGroupBox:
        box = QGroupBox("Mixer")
        g = QGridLayout(box)
        sliders = [
            ("Voice", "voice_gain_db", -60, 12, 0), ("TTS", "tts_gain_db", -60, 12, 0),
            ("Soundboard", "board_gain_db", -60, 12, 0), ("Master", "master_gain_db", -60, 12, 0),
            ("Monitor", "monitor_gain_db", -60, 12, 0), ("Duck depth", "duck_db", -60, 0, -60),
        ]
        duck_fmt = lambda v: "mute" if v <= -60 else f"{v:+.0f} dB"  # noqa: E731
        self.sliders: dict[str, LabeledSlider] = {}
        for i, (title, key, lo, hi, default) in enumerate(sliders):
            s = LabeledSlider(title, lo, hi, default, 1, duck_fmt if key == "duck_db" else _db,
                              "Voice level while TTS/soundboard plays." if key == "duck_db" else "")
            s.value_changed.connect(lambda v, k=key: self._set(k, v))
            self.sliders[key] = s
            g.addWidget(s, i // 2, i % 2)
        toggles = QHBoxLayout()
        self.duck_btn = self._toggle("Auto-duck voice", True, "ducking",
                                     "Lower your live voice while TTS or soundboard plays.")
        self.mon_btn = self._toggle("Monitor on", True, "monitor_enabled",
                                    "Play the mix in your headphones.")
        self.mon_voice_btn = self._toggle("Hear my voice", True, "monitor_voice",
                                          "Off = headphones get only TTS + soundboard.")
        for b in (self.duck_btn, self.mon_btn, self.mon_voice_btn):
            toggles.addWidget(b)
        toggles.addStretch(1)
        g.addLayout(toggles, 3, 0, 1, 2)
        return box

    # ------------------------------------------------------------------ data
    def _on_connection(self, ok: bool) -> None:
        if ok:
            self.refresh()

    def refresh(self) -> None:
        self.refresh_devices()
        self.client.get("/api/live", self._apply_live)
        self.client.get("/api/settings", self._apply_settings)

    def refresh_devices(self) -> None:
        self.client.get("/api/devices", self._fill_devices, self._devices_failed)

    def _devices_failed(self, msg: str) -> None:
        self._fill_devices({"devices": [], "cable": {"found": False, "hint": msg}})
        self.state.message.emit("error", msg)

    def _apply_settings(self, s: dict[str, Any]) -> None:
        a = s.get("audio", {})
        self._budget = float(a.get("latency_budget_ms", 150.0))
        self.graph.budget = self._budget
        for combo, key in ((self.in_combo, "input_device"), (self.cable_combo,
                           "virtual_cable_device"), (self.mon_combo, "monitor_device")):
            name = a.get(key)
            if name:
                i = combo.findData(name)
                if i >= 0:
                    combo.setCurrentIndex(i)
        self._ensure_cable_choice()

    def _ensure_cable_choice(self) -> str:
        """A real speaker as "virtual mic" sends the voice nowhere useful: when a
        virtual cable exists, switch such a choice back to auto-detect."""
        cur = self.cable_combo.currentData()
        if getattr(self, "_cable_found", False) and isinstance(cur, str) and cur != "auto" \
                and not _looks_virtual(cur):
            self.cable_combo.setCurrentIndex(0)
            return f" Switched the virtual mic from '{cur}' to the cable."
        return ""

    def _fill_devices(self, data: dict[str, Any]) -> None:
        api = data.get("preferred_host_api")
        devs = data.get("devices", [])
        if api and any(d["host_api"] == api for d in devs):
            devs = [d for d in devs if d["host_api"] == api]
        keep = {c: c.currentData() for c in (self.in_combo, self.cable_combo, self.mon_combo)}
        self.in_combo.clear()
        self.in_combo.addItem("System default microphone", None)
        self.cable_combo.clear()
        self.cable_combo.addItem("Auto-detect virtual cable", "auto")
        self.mon_combo.clear()
        self.mon_combo.addItem("No monitor", None)
        for d in devs:
            if d["input"]:
                self.in_combo.addItem(d["name"], d["name"])
            if d["output"]:
                self.cable_combo.addItem(d["name"], d["name"])
                self.mon_combo.addItem(d["name"], d["name"])
        for c, val in keep.items():
            i = c.findData(val)
            if i >= 0:
                c.setCurrentIndex(i)
        cable = data.get("cable", {})
        if cable.get("found"):
            self._cable_found = True
            note = self._ensure_cable_choice()
            self.cable_hint.setText(f"Detected {cable.get('driver')}: "
                                    f"{cable.get('playback') or 'system sink'}. In Discord/OBS "
                                    "pick its matching input as your microphone." + note)
        else:
            self.cable_hint.setText("No virtual cable found. " + str(cable.get("hint", "")))

    def _fill_voices(self, library: list[dict[str, Any]]) -> None:
        cur = self.voice_combo.currentData()
        self.voice_combo.clear()
        for p in library:
            if p.get("live_engine", "none") == "none" and not p.get("tts_ready"):
                continue
            tag = {"rvc": "RVC", "seed-vc": "zero-shot"}.get(p.get("live_engine", ""), "TTS only")
            self.voice_combo.addItem(f"{p.get('name')}  ·  {tag}", p.get("id"))
        i = self.voice_combo.findData(cur or self.state.voice.get("profile_id"))
        if i >= 0:
            self.voice_combo.setCurrentIndex(i)
        self.load_btn.setEnabled(self.voice_combo.count() > 0)

    def _apply_live(self, data: dict[str, Any]) -> None:
        c = data.get("controls", {})
        self.pitch.set_value(c.get("pitch", 0))
        self.index.set_value(c.get("index_rate", 0.5))
        self.formant.set_value(c.get("formant", 0))
        self.gate.set_value(c.get("gate_db", -50))
        for k, s in self.sliders.items():
            if k in c:
                s.set_value(c[k])
        for b, k in ((self.live_btn, "live_enabled"), (self.bypass_btn, "bypass"),
                     (self.duck_btn, "ducking"), (self.mon_btn, "monitor_enabled"),
                     (self.mon_voice_btn, "monitor_voice")):
            b.blockSignals(True)
            b.setChecked(bool(c.get(k, b.isChecked())))
            b.blockSignals(False)
        self._set_running(bool(data.get("running")))
        self._on_voice(data.get("voice", {}))

    # ------------------------------------------------------------------ actions
    def _set(self, key: str, value: Any) -> None:
        self._pending[key] = value
        if key == "live_enabled":
            self.live_btn.setText("Voice ON" if value else "Voice OFF")
        self._flush.start()

    def _send_controls(self) -> None:
        body, self._pending = self._pending, {}
        if body:
            self.client.patch("/api/live/controls", body)

    def load_voice(self) -> None:
        pid = self.voice_combo.currentData()
        if pid:
            self._load(pid, self.engine_combo.currentData())

    def _load(self, pid: str | None, engine: str | None) -> None:
        self.load_btn.setEnabled(False)
        self.voice_status.setText("Loading voice… (first load warms up the GPU)" if pid else
                                  "Unloading…")
        self.client.post("/api/live/voice", {"profile_id": pid, "engine": engine},
                         on_ok=lambda _r: self.load_btn.setEnabled(True),
                         on_err=self._voice_error)

    def _voice_error(self, msg: str) -> None:
        self.load_btn.setEnabled(True)
        self.voice_status.setText(f"⚠ {msg}")
        self.state.message.emit("error", msg)

    def toggle_running(self) -> None:
        if self._running:
            self.client.post("/api/live/stop", on_ok=lambda _r: self._set_running(False))
            return
        self.start_btn.setEnabled(False)
        self.start_btn.setText("Starting…")
        body = {"input": self.in_combo.currentData(), "cable": self.cable_combo.currentData(),
                "monitor": self.mon_combo.currentData()}
        self.client.post("/api/live/start", body, on_ok=lambda _r: self._set_running(True),
                         on_err=self._start_failed)

    def _start_failed(self, msg: str) -> None:
        self._set_running(False)
        self.state.message.emit("error", msg)

    def _set_running(self, running: bool) -> None:
        self._running = running
        self.start_btn.setEnabled(True)
        self.start_btn.blockSignals(True)
        self.start_btn.setChecked(running)
        self.start_btn.blockSignals(False)
        self.start_btn.setText("Stop" if running else "Start")
        for c in (self.in_combo, self.cable_combo, self.mon_combo):
            c.setEnabled(not running)
        if not running:
            self.latency.set_latency(None)
            self.in_meter.set_level(-120)
            self.out_meter.set_level(-120)

    # ------------------------------------------------------------------ events
    def _on_voice(self, v: dict[str, Any]) -> None:
        st, pid = v.get("state"), v.get("profile_id")
        prof = self.state.profile(pid)
        name = prof.get("name") if prof else pid
        if st == "loading":
            self.voice_status.setText(f"Loading {name}…")
        elif st == "loaded":
            eng = {"rvc": "RVC", "seed-vc": "Seed-VC zero-shot"}.get(str(v.get("engine")),
                                                                    str(v.get("engine")))
            tts = "TTS ready" if v.get("tts_ready") else "no TTS"
            self.voice_status.setText(f"Live voice: {name} ({eng}, {tts}).")
            rvc = v.get("engine") == "rvc"
            self.index.setEnabled(rvc)
            self.formant.setEnabled(rvc)
        elif st == "failed":
            self.voice_status.setText(f"⚠ {name} failed to load: {v.get('error')}")
        else:
            self.voice_status.setText("No voice loaded: the mic passes through unchanged.")
        self.load_btn.setEnabled(st != "loading" and self.voice_combo.count() > 0)

    def _on_stats(self, s: dict[str, Any]) -> None:
        running = bool(s.get("running"))
        if running != self._running:
            self._set_running(running)
        if not running:
            return
        self.in_meter.set_level(float(s.get("input_db", -120)), float(s.get("input_peak_db", -120)))
        self.out_meter.set_level(float(s.get("output_db", -120)),
                                 float(s.get("output_peak_db", -120)))
        lat = float(s.get("latency_ms", 0))
        budget = float(s.get("latency_budget_ms", self._budget))
        self.latency.set_latency(lat, budget)
        self.graph.push(lat)
        self.engine_lbl.setText(str(s.get("engine", "—")))
        if int(s.get("vc_errors", 0) or 0) and float(s.get("infer_ms", 0) or 0) == 0.0:
            self.infer_lbl.setText("failing - see status bar")
            self.infer_lbl.setToolTip(str(s.get("last_error", "")))
        else:
            self.infer_lbl.setText(f"{float(s.get('infer_ms', 0)):.1f} ms")
            self.infer_lbl.setToolTip("")
        self.buf_lbl.setText(f"{float(s.get('voice_buffer_ms', 0)):.0f} ms")
        self.under_lbl.setText(str(s.get("output_underruns", 0)))
        self.late_lbl.setText(str(s.get("vc_late_blocks", 0)))
        self.gate_led.set_on(bool(s.get("gate_open")))
        self.tts_led.set_on(bool(s.get("tts_active")))
        self.board_led.set_on(bool(s.get("board_active")))

