"""System page: health checks, Hugging Face token, latency tuning and hotkeys."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rvau.ui.state import AppState
from rvau.ui.widgets import HotkeyEdit

INSTALLS = [
    ("engines", "Install voice engines",
     "Downloads Applio RVC, Seed-VC, GPT-SoVITS and XTTS with their models (several GB, "
     "20-60 minutes). Needed to build and use voices."),
    ("ffmpeg", "Install FFmpeg", "Audio/video decoder used for importing files (~80 MB)."),
    ("vbcable", "Install VB-Cable",
     "Free virtual microphone so Discord/games hear your converted voice. Windows asks for "
     "administrator approval; restart the PC afterwards."),
]
LEVEL_ICON = {"ok": "✅", "warn": "⚠️", "fail": "❌"}
ACTIONS = [("Stop speech", "tts:stop"), ("Toggle bypass", "vc:bypass"),
           ("Voice on/off", "vc:live"), ("Stop all pads", "board:stop")]


class SystemView(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.client = state.client
        state.job.connect(self._on_job)
        root = QHBoxLayout(self)

        left = QVBoxLayout()
        doc = QGroupBox("Health check")
        d = QVBoxLayout(doc)
        row = QHBoxLayout()
        self.run_btn = QPushButton("Run checks")
        self.run_btn.clicked.connect(self.run_doctor)
        self.lat_chk = QCheckBox("Include a 2-second audio latency test")
        row.addWidget(self.run_btn)
        row.addWidget(self.lat_chk)
        row.addStretch(1)
        d.addLayout(row)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["", "Check", "Result / how to fix"])
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        d.addWidget(self.table)
        left.addWidget(doc, 1)

        hf = QGroupBox("Hugging Face token (speaker separation)")
        h = QFormLayout(hf)
        hf_help = QLabel("Needed to keep only the main speaker when importing. Create a free "
                         "“read” token at huggingface.co/settings/tokens and accept the terms "
                         "of pyannote/speaker-diarization-community-1.")
        hf_help.setWordWrap(True)
        h.addRow(hf_help)
        self.hf = QLineEdit()
        self.hf.setEchoMode(QLineEdit.EchoMode.Password)
        self.hf.setPlaceholderText("hf_…")
        save = QPushButton("Save token")
        save.clicked.connect(self.save_token)
        r = QHBoxLayout()
        r.addWidget(self.hf, 1)
        r.addWidget(save)
        h.addRow(r)
        left.addWidget(hf)

        comp = QGroupBox("Install components")
        c = QVBoxLayout(comp)
        self.install_btns: dict[str, QPushButton] = {}
        for task, label, tip in INSTALLS:
            b = QPushButton(label)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, t=task: self.start_install(t))
            self.install_btns[task] = b
            row2 = QHBoxLayout()
            row2.addWidget(b)
            note = QLabel(tip)
            note.setWordWrap(True)
            row2.addWidget(note, 1)
            c.addLayout(row2)
        self.install_bar = QProgressBar()
        self.install_bar.setRange(0, 1000)
        self.install_bar.setVisible(False)
        self.install_msg = QLabel("")
        self.install_msg.setWordWrap(True)
        c.addWidget(self.install_bar)
        c.addWidget(self.install_msg)
        left.addWidget(comp)
        root.addLayout(left, 3)

        right = QVBoxLayout()
        lat = QGroupBox("Voice changer timing (applies on next voice load)")
        f = QFormLayout(lat)
        self.block = self._dspin(20, 500, 10, " ms",
                                 "Audio converted per step. Lower = less latency, more GPU load.")
        self.context = self._dspin(0, 2000, 10, " ms", "Extra past audio the model sees.")
        self.xfade = self._dspin(2, 100, 1, " ms", "SOLA crossfade between steps.")
        self.search = self._dspin(0, 50, 1, " ms", "SOLA alignment search range.")
        self.io = QSpinBox()
        self.io.setRange(64, 4096)
        self.io.setSingleStep(32)
        self.io.setSuffix(" frames")
        self.io.setToolTip("Sound card buffer. 480 = 10 ms at 48 kHz.")
        self.budget = self._dspin(20, 2000, 10, " ms", "The latency badge turns amber above this.")
        f.addRow("Block", self.block)
        f.addRow("Context", self.context)
        f.addRow("Crossfade", self.xfade)
        f.addRow("Search", self.search)
        f.addRow("Device buffer", self.io)
        f.addRow("Latency budget", self.budget)
        self.algo = QLabel()
        self.algo.setObjectName("hint")
        self.algo.setWordWrap(True)
        f.addRow(self.algo)
        for w in (self.block, self.xfade, self.search):
            w.valueChanged.connect(self._update_algo)
        b = QPushButton("Save timing")
        b.clicked.connect(self.save_audio)
        f.addRow(b)
        right.addWidget(lat)

        hk = QGroupBox("Global hotkeys")
        g = QFormLayout(hk)
        hk_help = QLabel("These work even when RVAU is in the background. Pads use F1–F8 "
                         "unless you give them their own key on the Soundboard.")
        hk_help.setWordWrap(True)
        g.addRow(hk_help)
        self.hk_edits: dict[str, HotkeyEdit] = {}
        for label, action in ACTIONS:
            e = HotkeyEdit()
            self.hk_edits[action] = e
            g.addRow(label, e)
        hb = QHBoxLayout()
        save_hk = QPushButton("Save hotkeys")
        save_hk.clicked.connect(self.save_hotkeys)
        reset_hk = QPushButton("Reset to F9–F12")
        reset_hk.clicked.connect(self.reset_hotkeys)
        hb.addWidget(save_hk)
        hb.addWidget(reset_hk)
        g.addRow(hb)
        self.hk_status = QLabel()
        self.hk_status.setObjectName("hint")
        self.hk_status.setWordWrap(True)
        g.addRow(self.hk_status)
        right.addWidget(hk)
        right.addStretch(1)
        root.addLayout(right, 2)

        state.connection.connect(self._on_connection)

    def _on_connection(self, ok: bool) -> None:
        if ok:
            self.refresh()

    @staticmethod
    def _dspin(lo: float, hi: float, step: float, suffix: str, tip: str) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(0)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        return s

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        self.client.get("/api/settings", self._apply_settings)
        self.client.get("/api/hotkeys", self._apply_hotkeys)
        if self.table.rowCount() == 0:
            self.run_doctor()

    def _apply_settings(self, s: dict[str, Any]) -> None:
        a = s.get("audio", {})
        self.block.setValue(float(a.get("vc_block_ms", 80)))
        self.context.setValue(float(a.get("vc_context_ms", 200)))
        self.xfade.setValue(float(a.get("sola_crossfade_ms", 20)))
        self.search.setValue(float(a.get("sola_search_ms", 12)))
        self.io.setValue(int(a.get("io_block_frames", 480)))
        self.budget.setValue(float(a.get("latency_budget_ms", 150)))
        self._update_algo()

    def _update_algo(self) -> None:
        algo = self.block.value() + self.xfade.value() + self.search.value()
        self.algo.setText(f"Voice changer adds about {algo:.0f} ms, plus inference time and "
                          "sound card buffers.")

    def _apply_hotkeys(self, data: dict[str, Any]) -> None:
        by_action = {v: k for k, v in data.get("bindings", {}).items()}
        for action, edit in self.hk_edits.items():
            edit.setText(by_action.get(action, ""))
        msg = "Active." if data.get("active") else "Not active on this system."
        errs = data.get("errors") or []
        self.hk_status.setText(msg + ("\n" + "\n".join(errs[-3:]) if errs else ""))

    # ------------------------------------------------------------------ installs
    def start_install(self, task: str) -> None:
        for b in self.install_btns.values():
            b.setEnabled(False)
        self.install_bar.setVisible(True)
        self.install_bar.setValue(0)
        self.install_msg.setText("Starting…")
        self.client.post(f"/api/system/install/{task}", None, on_ok=lambda _r: None,
                         on_err=self._install_failed)

    def _install_failed(self, msg: str) -> None:
        self._install_idle()
        self.install_msg.setText(msg)
        self.state.message.emit("error", msg)

    def _install_idle(self) -> None:
        for b in self.install_btns.values():
            b.setEnabled(True)

    def _on_job(self, j: dict[str, Any]) -> None:
        if j.get("kind") != "setup":
            return
        self.install_bar.setVisible(True)
        self.install_bar.setValue(int(1000 * float(j.get("progress") or 0)))
        if j.get("message"):
            self.install_msg.setText(str(j["message"]))
        if j.get("state") in ("done", "failed", "cancelled"):
            self._install_idle()
            if j["state"] == "done":
                self.install_bar.setValue(1000)
                self.install_msg.setText(f"{j['title']}: finished.")
                self.run_doctor()
            else:
                self.install_msg.setText(f"{j['title']}: {j.get('error') or j['state']}")

    # ------------------------------------------------------------------ actions
    def run_doctor(self) -> None:
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Checking…")
        q = "?latency=true" if self.lat_chk.isChecked() else ""
        self.client.get(f"/api/system/doctor{q}", self._show_doctor, self._doctor_failed)

    def _doctor_failed(self, msg: str) -> None:
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Run checks")
        self.state.message.emit("error", msg)

    def _show_doctor(self, results: list[dict[str, Any]]) -> None:
        self.run_btn.setEnabled(True)
        self.run_btn.setText("Run checks")
        self.table.setRowCount(len(results))
        for i, r in enumerate(results):
            text = r.get("summary", "")
            if r.get("fix") and r.get("level") != "ok":
                text += f"\n→ {r['fix']}"
            for col, val in enumerate((LEVEL_ICON.get(r.get("level", ""), "?"), r.get("name"),
                                       text)):
                it = QTableWidgetItem(str(val))
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, col, it)
        self.table.resizeRowsToContents()

    def save_token(self) -> None:
        tok = self.hf.text().strip()
        if not tok:
            return
        self.client.post("/api/system/hf-token", {"token": tok},
                         on_ok=self._token_saved,
                         on_err=lambda m: self.state.message.emit("error", m))

    def _token_saved(self, _r: Any) -> None:
        self.hf.clear()
        self.state.message.emit("info", "Token saved.")

    def save_audio(self) -> None:
        body = {"vc_block_ms": self.block.value(), "vc_context_ms": self.context.value(),
                "sola_crossfade_ms": self.xfade.value(), "sola_search_ms": self.search.value(),
                "io_block_frames": self.io.value(), "latency_budget_ms": self.budget.value()}
        self.client.patch("/api/settings/audio", body,
                          on_ok=lambda _r: self.state.message.emit(
                              "info", "Timing saved. Reload the voice (and restart audio for "
                                      "the device buffer) to apply it."))

    def save_hotkeys(self) -> None:
        defaults = {"tts:stop": "F9", "vc:bypass": "F10", "vc:live": "F11", "board:stop": "F12"}
        custom = {e.text(): a for a, e in self.hk_edits.items()
                  if e.text() and e.text() != defaults[a]}
        self.client.put("/api/hotkeys", {"bindings": custom},
                        on_ok=lambda _r: self.client.get("/api/hotkeys", self._apply_hotkeys),
                        on_err=lambda m: self.state.message.emit("error", m))

    def reset_hotkeys(self) -> None:
        self.client.put("/api/hotkeys", {"bindings": {}},
                        on_ok=lambda _r: self.client.get("/api/hotkeys", self._apply_hotkeys))
