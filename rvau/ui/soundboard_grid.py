"""Soundboard grid: colour pads, hotkeys, drag-and-drop, edit/export/delete."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from rvau.ui.state import AppState
from rvau.ui.widgets import HotkeyEdit, LabeledSlider

AUDIO_FILTER = "Audio (*.wav *.mp3 *.flac *.ogg *.m4a *.aac *.opus);;All files (*)"
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".mp4", ".webm"}
MODES = [("Restart on press", "restart"), ("Layer (one-shot)", "oneshot"),
         ("Toggle play/stop", "toggle")]
COLUMNS = 4


class PadButton(QPushButton):
    def __init__(self, pad: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.pad = pad
        self.playing = False
        self.setMinimumSize(QSize(160, 96))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        tip = pad.get("text") or pad.get("label")
        self.setToolTip(f"{tip}\nRight-click for options.")

    def set_playing(self, on: bool) -> None:
        if on != self.playing:
            self.playing = on
            self.update()

    def paintEvent(self, _e: QPaintEvent) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        base = QColor(self.pad.get("color") or "#5b8def")
        fill = base.lighter(135) if (self.isDown() or self.playing) else base.darker(160)
        p.setPen(base.lighter(120) if self.playing else base.darker(110))
        p.setBrush(fill)
        p.drawRoundedRect(r, 10, 10)
        p.setPen(QColor("#f2f4f8"))
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() * 1.15)
        f.setBold(True)
        p.setFont(f)
        p.drawText(r.adjusted(10, 8, -10, -24),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop |
                   Qt.TextFlag.TextWordWrap, str(self.pad.get("label", "")))
        p.setFont(self.font())
        p.setPen(QColor("#d0d4dc"))
        foot = f"{float(self.pad.get('duration_s') or 0):.1f}s"
        if self.pad.get("mode") != "restart":
            foot += " · " + str(self.pad.get("mode"))
        p.drawText(r.adjusted(10, 0, -10, -6),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, foot)
        hk = self.pad.get("hotkey") or self.pad.get("_auto_hotkey")
        if hk:
            p.drawText(r.adjusted(10, 0, -10, -6),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, str(hk))
        p.end()


class PadDialog(QDialog):
    def __init__(self, pad: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit “{pad.get('label')}”")
        self._color = str(pad.get("color") or "#5b8def")
        f = QFormLayout(self)
        self.label = QLineEdit(str(pad.get("label", "")))
        f.addRow("Label", self.label)
        self.hotkey = HotkeyEdit()
        self.hotkey.setText(pad.get("hotkey") or "")
        f.addRow("Hotkey", self.hotkey)
        self.mode = QComboBox()
        for text, val in MODES:
            self.mode.addItem(text, val)
        self.mode.setCurrentIndex(max(0, self.mode.findData(pad.get("mode", "restart"))))
        f.addRow("Mode", self.mode)
        self.gain = LabeledSlider("Volume", -40, 12, float(pad.get("gain_db") or 0), 1,
                                  lambda v: f"{v:+.0f} dB")
        f.addRow(self.gain)
        self.color_btn = QPushButton()
        self.color_btn.clicked.connect(self._pick_color)
        self._show_color()
        f.addRow("Colour", self.color_btn)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                              QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._color), self, "Pad colour")
        if c.isValid():
            self._color = c.name()
            self._show_color()

    def _show_color(self) -> None:
        self.color_btn.setText(self._color)
        self.color_btn.setStyleSheet(f"background: {self._color};")

    def patch(self) -> dict[str, Any]:
        hk = self.hotkey.text().strip()
        body: dict[str, Any] = {"label": self.label.text().strip() or None,
                                "mode": self.mode.currentData(), "gain_db": self.gain.value(),
                                "color": self._color}
        if hk:
            body["hotkey"] = hk
        else:
            body["clear_hotkey"] = True
        return body


class SoundboardGrid(QWidget):
    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.state = state
        self.client = state.client
        self.buttons: dict[str, PadButton] = {}
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        add = QPushButton("＋ Add sound…")
        add.setObjectName("primary")
        add.clicked.connect(self.add_files)
        add_tts = QPushButton("＋ Add phrase (TTS)…")
        add_tts.clicked.connect(self.add_phrase)
        stop = QPushButton("■ Stop all  (F12)")
        stop.clicked.connect(lambda: self.client.post("/api/soundboard/stop"))
        for b in (add, add_tts, stop):
            bar.addWidget(b)
        bar.addStretch(1)
        hint = QLabel("Drop audio files here · click a pad to play · right-click to edit")
        hint.setObjectName("hint")
        bar.addWidget(hint)
        root.addLayout(bar)

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setSpacing(10)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.grid_host)
        root.addWidget(scroll, 1)
        self.empty = QLabel("No pads yet. Add a sound file, drop one here, or render a phrase "
                            "in the loaded voice.")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setObjectName("hint")
        root.addWidget(self.empty)

        state.soundboard_changed.connect(self._fill)
        state.stats.connect(self._on_stats)

    # ------------------------------------------------------------------ grid
    def _fill(self, pads: list[dict[str, Any]]) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.deleteLater()
        self.buttons.clear()
        # Pads without their own hotkey get F1..F8 in order (mirrors LiveSession).
        used = {p.get("hotkey") for p in pads if p.get("hotkey")}
        free = [f"F{i}" for i in range(1, 9) if f"F{i}" not in used]
        for i, pad in enumerate(pads):
            pad = dict(pad)
            if not pad.get("hotkey") and free:
                pad["_auto_hotkey"] = free.pop(0)
            b = PadButton(pad)
            b.clicked.connect(lambda _c=False, pid=pad["id"]: self.trigger(pid))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, btn=b: self._menu(btn, btn.mapToGlobal(pos)))
            self.grid.addWidget(b, i // COLUMNS, i % COLUMNS)
            self.buttons[pad["id"]] = b
        self.empty.setVisible(not pads)

    def _on_stats(self, s: dict[str, Any]) -> None:
        playing = set(s.get("playing_pads") or [])
        for pid, b in self.buttons.items():
            b.set_playing(pid in playing)

    def _menu(self, btn: PadButton, at: QPoint) -> None:
        m = QMenu(self)
        m.addAction("Play", lambda: self.trigger(btn.pad["id"]))
        m.addAction("Edit…", lambda: self.edit(btn.pad))
        m.addAction("Export WAV…", lambda: self.export(btn.pad))
        m.addSeparator()
        m.addAction("Delete", lambda: self.remove(btn.pad))
        m.exec(at)

    # ------------------------------------------------------------------ actions
    def trigger(self, pad_id: str) -> None:
        self.client.post(f"/api/soundboard/{pad_id}/trigger")

    def _err(self, msg: str) -> None:
        self.state.message.emit("error", msg)

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add sounds", "", AUDIO_FILTER)
        for p in paths:
            self._add_path(p)

    def _add_path(self, path: str) -> None:
        self.client.post("/api/soundboard/file", {"path": path}, on_err=self._err)

    def add_phrase(self) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "Add phrase",
                                                 "Text to render in the loaded voice:")
        if ok and text.strip():
            self.state.message.emit("info", "Rendering pad…")
            self.client.post("/api/soundboard/tts", {"text": text.strip()}, on_err=self._err)

    def edit(self, pad: dict[str, Any]) -> None:
        dlg = PadDialog(pad, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.client.patch(f"/api/soundboard/{pad['id']}", dlg.patch(), on_err=self._err)

    def export(self, pad: dict[str, Any]) -> None:
        dest, _ = QFileDialog.getSaveFileName(self, "Export pad", f"{pad.get('label')}.wav",
                                              "WAV (*.wav)")
        if dest:
            self.client.post(f"/api/soundboard/{pad['id']}/export", {"dest": dest},
                             on_ok=lambda r: self.state.message.emit("info",
                                                                     f"Saved {r['path']}"),
                             on_err=self._err)

    def remove(self, pad: dict[str, Any]) -> None:
        if QMessageBox.question(self, "Delete pad", f"Delete “{pad.get('label')}”?") == \
                QMessageBox.StandardButton.Yes:
            self.client.delete(f"/api/soundboard/{pad['id']}", on_err=self._err)

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, e: QDragEnterEvent) -> None:  # noqa: N802 - Qt API
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent) -> None:  # noqa: N802 - Qt API
        for url in e.mimeData().urls():
            p = url.toLocalFile()
            if p and Path(p).suffix.lower() in AUDIO_EXT:
                self._add_path(p)
