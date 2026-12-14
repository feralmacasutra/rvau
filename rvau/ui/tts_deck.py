"""Type-to-Speak deck: text box, voice settings, queue and history."""

from __future__ import annotations

import random
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rvau.ui.state import AppState
from rvau.ui.widgets import LabeledSlider


class TtsDeck(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.client = state.client
        self._lines: dict[int, QListWidgetItem] = {}

        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.voice_lbl = QLabel()
        self.voice_lbl.setObjectName("h2")
        left.addWidget(self.voice_lbl)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("Type what the voice should say…  (Ctrl+Enter to speak, "
                                     "Esc to stop)")
        self.text.setObjectName("ttsText")
        left.addWidget(self.text, 2)
        btns = QHBoxLayout()
        self.speak_btn = QPushButton("Speak")
        self.speak_btn.setObjectName("primary")
        self.speak_btn.clicked.connect(self.speak)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn = QPushButton("Save as WAV…")
        self.save_btn.clicked.connect(self.save_wav)
        self.pad_btn = QPushButton("Add to soundboard")
        self.pad_btn.clicked.connect(self.add_pad)
        self.clear_after = QCheckBox("Clear after speaking")
        self.clear_after.setChecked(True)
        for b in (self.speak_btn, self.stop_btn, self.save_btn, self.pad_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.clear_after)
        left.addLayout(btns)
        self.first_audio = QLabel("")
        self.first_audio.setObjectName("hint")
        left.addWidget(self.first_audio)

        lists = QHBoxLayout()
        qb = QGroupBox("Queue")
        ql = QVBoxLayout(qb)
        self.queue = QListWidget()
        ql.addWidget(self.queue)
        hb = QGroupBox("History (double-click to say again)")
        hl = QVBoxLayout(hb)
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(lambda it: self._speak_text(it.text()))
        hl.addWidget(self.history)
        lists.addWidget(qb)
        lists.addWidget(hb)
        left.addLayout(lists, 1)
        root.addLayout(left, 3)

        side = QGroupBox("Voice settings")
        f = QFormLayout(side)
        self.speed = LabeledSlider("Speed", 0.7, 1.5, 1.0, 0.05, lambda v: f"{v:.2f}×")
        self.pitch = LabeledSlider("Pitch", -12, 12, 0, 1, lambda v: f"{v:+.0f} st")
        self.stability = LabeledSlider("Stability", 0, 1, 0.5, 0.05, lambda v: f"{v:.2f}",
                                       "Low = lively and varied delivery, high = steady.")
        for w in (self.speed, self.pitch, self.stability):
            f.addRow(w)
        self.style_combo = QComboBox()
        self.style_combo.setToolTip("Emotion/style seed: an alternate reference clip of the same voice.")
        f.addRow("Style", self.style_combo)
        seed_row = QHBoxLayout()
        self.seed = QSpinBox()
        self.seed.setRange(-1, 2**31 - 1)
        self.seed.setSpecialValueText("Random")
        self.seed.setValue(-1)
        dice = QPushButton("New")
        dice.setFixedWidth(64)
        dice.setToolTip("Pick a new fixed seed (same seed = same delivery).")
        dice.clicked.connect(lambda: self.seed.setValue(random.randint(0, 99_999)))
        seed_row.addWidget(self.seed, 1)
        seed_row.addWidget(dice)
        f.addRow("Seed", seed_row)
        self.mode = QComboBox()
        self.mode.addItem("Fast start", "fast")
        self.mode.addItem("Balanced", "balanced")
        self.mode.addItem("Best quality", "quality")
        f.addRow("Latency", self.mode)
        self.timbre = QCheckBox("Pass through the RVC model (closer timbre)")
        f.addRow(self.timbre)
        self.timbre_idx = LabeledSlider("Index rate", 0, 1, 0.5, 0.05, lambda v: f"{v:.2f}")
        f.addRow(self.timbre_idx)
        root.addWidget(side, 2)

        QShortcut(QKeySequence("Ctrl+Return"), self, self.speak)
        QShortcut(QKeySequence("Ctrl+Enter"), self, self.speak)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.stop)
        state.voice_changed.connect(self._on_voice)
        state.library_changed.connect(lambda _l: self._on_voice(self.state.voice))
        state.tts_event.connect(self._on_tts)
        self._on_voice(state.voice)

    # ------------------------------------------------------------------ settings
    def settings(self) -> dict[str, Any]:
        return {"speed": self.speed.value(), "pitch_semitones": int(self.pitch.value()),
                "stability": self.stability.value(), "style_reference": self.style_combo.currentData(),
                "seed": self.seed.value(), "latency_mode": self.mode.currentData(),
                "rvc_timbre_pass": self.timbre.isChecked() and self.timbre.isEnabled(),
                "rvc_index_rate": self.timbre_idx.value()}

    def _on_voice(self, v: dict[str, Any]) -> None:
        ready = v.get("state") == "loaded" and bool(v.get("tts_ready"))
        prof = self.state.profile(v.get("profile_id")) or {}
        name = prof.get("name") or v.get("profile_id")
        if ready:
            self.voice_lbl.setText(f"Speaking as {name}")
        elif v.get("state") == "loading":
            self.voice_lbl.setText(f"Loading {name}…")
        elif v.get("state") == "loaded":
            self.voice_lbl.setText(f"{name} has no TTS yet. Build it in the Library.")
        else:
            self.voice_lbl.setText("Load a voice in the Live rack or Library to speak.")
        for b in (self.speak_btn, self.save_btn, self.pad_btn):
            b.setEnabled(ready)
        cur = self.style_combo.currentData()
        self.style_combo.clear()
        self.style_combo.addItem("Default reference", None)
        tts = prof.get("tts") or {}
        for ref in tts.get("aux_references", []) or []:
            self.style_combo.addItem(str(ref).rsplit("/", 1)[-1], ref)
        i = self.style_combo.findData(cur)
        if i >= 0:
            self.style_combo.setCurrentIndex(i)
        rvc_ok = (prof.get("rvc") or {}).get("state") == "ready"
        self.timbre.setEnabled(rvc_ok)
        self.timbre_idx.setEnabled(rvc_ok)
        if rvc_ok and tts.get("rvc_timbre_pass"):
            self.timbre.setChecked(True)

    # ------------------------------------------------------------------ actions
    def speak(self) -> None:
        text = self.text.toPlainText().strip()
        if text and self.speak_btn.isEnabled():
            self._speak_text(text)
            if self.clear_after.isChecked():
                self.text.clear()

    def _speak_text(self, text: str) -> None:
        self.client.post("/api/tts/speak", {"text": text, **self.settings()},
                         on_err=lambda m: self.state.message.emit("error", m))
        if not self.history.findItems(text, Qt.MatchFlag.MatchExactly):
            self.history.insertItem(0, text)
            while self.history.count() > 100:
                self.history.takeItem(self.history.count() - 1)

    def stop(self) -> None:
        self.client.post("/api/tts/stop")

    def save_wav(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Save speech", "speech.wav", "WAV (*.wav)")
        if not dest:
            return
        self.state.message.emit("info", "Rendering…")
        self.client.post("/api/tts/export", {"text": text, "dest": dest, **self.settings()},
                         on_ok=lambda r: self.state.message.emit("info", f"Saved {r['path']}"),
                         on_err=lambda m: self.state.message.emit("error", m))

    def add_pad(self) -> None:
        text = self.text.toPlainText().strip()
        if not text:
            return
        label, ok = QInputDialog.getText(self, "Add to soundboard", "Pad label:", text=text[:24])
        if not ok:
            return
        self.state.message.emit("info", "Rendering pad…")
        self.client.post("/api/soundboard/tts", {"text": text, "label": label or None,
                                                 **self.settings()},
                         on_ok=lambda p: self.state.message.emit("info",
                                                                 f"Added pad “{p['label']}”"),
                         on_err=lambda m: self.state.message.emit("error", m))

    # ------------------------------------------------------------------ events
    def _on_tts(self, ev: dict[str, Any]) -> None:
        kind, uid, info = ev.get("kind"), int(ev.get("uid", 0)), ev.get("info") or {}
        if kind == "queued":
            it = QListWidgetItem(f"⏳ {info.get('text', '')}")
            self.queue.addItem(it)
            self._lines[uid] = it
        elif kind == "started" and uid in self._lines:
            self._lines[uid].setText("🔊 " + self._lines[uid].text()[2:])
        elif kind == "first_audio":
            self.first_audio.setText(f"First audio after {info.get('latency_ms')} ms")
        elif kind in ("finished", "interrupted", "dropped", "error"):
            done = self._lines.pop(uid, None)
            if done is not None:
                self.queue.takeItem(self.queue.row(done))
