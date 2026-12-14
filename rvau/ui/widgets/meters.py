"""Level meters, latency badge and a scrolling history graph (pure QPainter)."""

from __future__ import annotations

import collections
import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QLabel, QSizePolicy, QWidget

GREEN, AMBER, RED = QColor("#3ecf8e"), QColor("#f5a524"), QColor("#f25f5c")
TRACK = QColor("#23262e")


class LevelMeter(QWidget):
    """dBFS meter with peak hold. Range -60..0 dB; yellow above -12, red above -3."""

    FLOOR_DB = -60.0

    def __init__(self, label: str = "", vertical: bool = True,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vertical = vertical
        self.label = label
        self._level = self.FLOOR_DB
        self._peak = self.FLOOR_DB
        self._peak_t = 0.0
        if vertical:
            self.setMinimumSize(18, 120)
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        else:
            self.setMinimumSize(120, 12)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(label)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(22, 160) if self.vertical else QSize(200, 14)

    def _frac(self, db: float) -> float:
        return max(0.0, min(1.0, (db - self.FLOOR_DB) / -self.FLOOR_DB))

    def set_level(self, rms_db: float, peak_db: float | None = None) -> None:
        # Fast attack, ~20 dB/s release so speech is readable.
        now = time.monotonic()
        self._level = rms_db if rms_db > self._level else max(rms_db, self._level - 1.5)
        pk = peak_db if peak_db is not None else rms_db
        if pk >= self._peak or now - self._peak_t > 1.2:
            self._peak, self._peak_t = pk, now
        self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TRACK)
        p.drawRoundedRect(r, 3, 3)
        if self.vertical:
            grad = QLinearGradient(r.bottomLeft(), r.topLeft())
        else:
            grad = QLinearGradient(r.topLeft(), r.topRight())
        grad.setColorAt(0.0, GREEN)
        grad.setColorAt(self._frac(-12.0), GREEN)
        grad.setColorAt(self._frac(-6.0), AMBER)
        grad.setColorAt(1.0, RED)
        f = self._frac(self._level)
        if self.vertical:
            fill = QRectF(r.left(), r.bottom() - r.height() * f, r.width(), r.height() * f)
        else:
            fill = QRectF(r.left(), r.top(), r.width() * f, r.height())
        p.setBrush(grad)
        p.drawRoundedRect(fill, 3, 3)
        pf = self._frac(self._peak)
        if pf > 0:
            p.setPen(QPen(QColor("#e8e8e8"), 2))
            if self.vertical:
                y = r.bottom() - r.height() * pf
                p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            else:
                x = r.left() + r.width() * pf
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.end()


class LatencyBadge(QLabel):
    """Shows mic-to-cable latency, coloured against the budget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("— ms", parent)
        self.setObjectName("latencyBadge")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumWidth(96)
        self.set_latency(None)

    def set_latency(self, ms: float | None, budget: float = 150.0) -> None:
        if ms is None or ms <= 0:
            self.setText("— ms")
            color = "#5c6370"
        else:
            self.setText(f"{ms:.0f} ms")
            color = GREEN.name() if ms <= budget else (
                AMBER.name() if ms <= budget * 1.6 else RED.name())
        self.setStyleSheet(f"QLabel#latencyBadge {{ background: {color}; color: #101216; "
                           "border-radius: 9px; padding: 3px 10px; font-weight: 600; }")


class HistoryGraph(QWidget):
    """Scrolling line graph (e.g. latency over the last ~30 s)."""

    def __init__(self, maxlen: int = 600, lo: float = 0.0, hi: float = 300.0,
                 budget: float | None = None, unit: str = "ms",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: collections.deque[float] = collections.deque(maxlen=maxlen)
        self.lo, self.hi, self.budget, self.unit = lo, hi, budget, unit
        self.setMinimumHeight(70)

    def push(self, v: float) -> None:
        self.values.append(v)
        self.update()

    def clear(self) -> None:
        self.values.clear()
        self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#181a20"))
        p.drawRoundedRect(r, 6, 6)
        span = max(self.hi - self.lo, 1e-6)

        def y_of(v: float) -> float:
            return r.bottom() - r.height() * max(0.0, min(1.0, (v - self.lo) / span))

        if self.budget is not None:
            p.setPen(QPen(QColor(245, 165, 36, 140), 1, Qt.PenStyle.DashLine))
            y = y_of(self.budget)
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        vals = list(self.values)
        if len(vals) > 1:
            step = r.width() / (self.values.maxlen or len(vals))
            x0 = r.right() - step * (len(vals) - 1)
            path = QPainterPath(QPointF(x0, y_of(vals[0])))
            for i, v in enumerate(vals[1:], 1):
                path.lineTo(QPointF(x0 + i * step, y_of(v)))
            p.setPen(QPen(QColor("#7aa2f7"), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setPen(QColor("#9aa0aa"))
            p.drawText(r.adjusted(8, 4, -8, -4),
                       Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                       f"{vals[-1]:.0f} {self.unit}")
        p.end()


class Led(QWidget):
    """Small round indicator (gate open, TTS active, connected)."""

    def __init__(self, tooltip: str = "", on_color: QColor = GREEN,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.on_color = on_color
        self._on = False
        self.setFixedSize(12, 12)
        self.setToolTip(tooltip)

    def set_on(self, on: bool) -> None:
        if on != self._on:
            self._on = on
            self.update()

    def paintEvent(self, _event: object) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.on_color if self._on else QColor("#3a3f4b"))
        p.drawEllipse(QRectF(1, 1, 10, 10))
        p.end()
