"""Dials, sliders and a hotkey-capture field."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QDial,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class _ResetDial(QDial):
    reset = Signal()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        self.reset.emit()
        event.accept()


class LabeledDial(QWidget):
    """A rotary control with a title and a live value read-out.

    Values are floats; the QDial works in integer steps of ``step``.
    Double-click resets to the default.
    """

    value_changed = Signal(float)

    def __init__(self, title: str, lo: float, hi: float, default: float, step: float = 1.0,
                 fmt: Callable[[float], str] | None = None, tooltip: str = "",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lo, self.hi, self.step, self.default = lo, hi, step, default
        self.fmt = fmt or (lambda v: f"{v:g}")
        self.dial = _ResetDial()
        self.dial.setRange(0, round((hi - lo) / step))
        self.dial.setNotchesVisible(True)
        self.dial.setWrapping(False)
        self.dial.setFixedSize(72, 72)
        self.title = QLabel(title)
        self.title.setObjectName("dialTitle")
        self.readout = QLabel()
        self.readout.setObjectName("dialValue")
        for w in (self.title, self.readout):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        lay.addWidget(self.title)
        lay.addWidget(self.dial, alignment=Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.readout)
        self.setToolTip((tooltip + "\n" if tooltip else "") + "Double-click to reset.")
        self.dial.valueChanged.connect(self._changed)
        self.dial.reset.connect(lambda: self.set_value(self.default, emit=True))
        self.set_value(default)

    def value(self) -> float:
        return round(self.lo + self.dial.value() * self.step, 6)

    def set_value(self, v: float, emit: bool = False) -> None:
        v = max(self.lo, min(self.hi, v))
        self.dial.blockSignals(not emit)
        self.dial.setValue(round((v - self.lo) / self.step))
        self.dial.blockSignals(False)
        self.readout.setText(self.fmt(self.value()))

    def _changed(self, _i: int) -> None:
        v = self.value()
        self.readout.setText(self.fmt(v))
        self.value_changed.emit(v)


class LabeledSlider(QWidget):
    """Horizontal slider with a title and value, float-mapped like LabeledDial."""

    value_changed = Signal(float)

    def __init__(self, title: str, lo: float, hi: float, default: float, step: float = 1.0,
                 fmt: Callable[[float], str] | None = None, tooltip: str = "",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lo, self.step, self.default = lo, step, default
        self.hi = hi
        self.fmt = fmt or (lambda v: f"{v:g}")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round((hi - lo) / step))
        self.title = QLabel(title)
        self.title.setMinimumWidth(92)
        self.readout = QLabel()
        self.readout.setMinimumWidth(64)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.title)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.readout)
        if tooltip:
            self.setToolTip(tooltip)
        self.slider.valueChanged.connect(self._changed)
        self.set_value(default)

    def value(self) -> float:
        return round(self.lo + self.slider.value() * self.step, 6)

    def set_value(self, v: float, emit: bool = False) -> None:
        v = max(self.lo, min(self.hi, v))
        self.slider.blockSignals(not emit)
        self.slider.setValue(round((v - self.lo) / self.step))
        self.slider.blockSignals(False)
        self.readout.setText(self.fmt(self.value()))

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        self.set_value(self.default, emit=True)
        event.accept()

    def _changed(self, _i: int) -> None:
        v = self.value()
        self.readout.setText(self.fmt(v))
        self.value_changed.emit(v)


_NUMPAD_NAMES = {
    Qt.Key.Key_Plus: "NumAdd", Qt.Key.Key_Minus: "NumSub", Qt.Key.Key_Asterisk: "NumMul",
    Qt.Key.Key_Slash: "NumDiv", Qt.Key.Key_Period: "NumDec", Qt.Key.Key_Comma: "NumDec",
}


def combo_from_event(event: QKeyEvent) -> str | None:
    """Translate a key press into RVAU's hotkey syntax ("Ctrl+F5", "Num3", "Shift+a")."""
    key = Qt.Key(event.key())
    if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
        return None
    mods = event.modifiers()
    parts: list[str] = []
    if mods & Qt.KeyboardModifier.ControlModifier:
        parts.append("Ctrl")
    if mods & Qt.KeyboardModifier.AltModifier:
        parts.append("Alt")
    if mods & Qt.KeyboardModifier.ShiftModifier:
        parts.append("Shift")
    if mods & Qt.KeyboardModifier.MetaModifier:
        parts.append("Cmd")
    if Qt.Key.Key_F1 <= key <= Qt.Key.Key_F24:
        name = f"F{key - Qt.Key.Key_F1 + 1}"
    elif mods & Qt.KeyboardModifier.KeypadModifier:
        if Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
            name = f"Num{key - Qt.Key.Key_0}"
        elif key in _NUMPAD_NAMES:
            name = _NUMPAD_NAMES[key]
        else:
            return None
    else:
        text = event.text()
        if len(text) == 1 and text.isprintable() and not text.isspace():
            name = text.lower()
        elif Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
            name = chr(ord("a") + key - Qt.Key.Key_A)
        elif Qt.Key.Key_0 <= key <= Qt.Key.Key_9:
            name = chr(ord("0") + key - Qt.Key.Key_0)
        else:
            return None
        if "Shift" in parts and len(name) == 1 and not name.isalnum():
            parts.remove("Shift")   # the shifted symbol already encodes Shift
    return "+".join([*parts, name])


class HotkeyEdit(QLineEdit):
    """Click, then press the key combination. Backspace/Delete clears it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPlaceholderText("Click and press a key (F1–F12, numpad…)")
        self.setReadOnly(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and not event.modifiers() & (
                Qt.KeyboardModifier.KeypadModifier):
            self.clear()
            return
        if event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Escape):
            super().keyPressEvent(event)
            return
        combo = combo_from_event(event)
        if combo:
            self.setText(combo)
