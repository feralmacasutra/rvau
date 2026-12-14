"""RVAU desktop app: main window, navigation, status bar, engine lifecycle.

    python main.py                 # starts the engine process and the UI
    python main.py --attach 8765 --token XYZ   # UI for an engine you started yourself
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from rvau import __version__
from rvau.config import AppPaths
from rvau.ui.client import EngineClient, EngineProcess, EventStream, free_port, new_token
from rvau.ui.library_view import LibraryView
from rvau.ui.mic_rack import MicRack
from rvau.ui.soundboard_grid import SoundboardGrid
from rvau.ui.state import AppState
from rvau.ui.system_view import SystemView
from rvau.ui.tts_deck import TtsDeck
from rvau.ui.widgets import LatencyBadge, Led

log = logging.getLogger("rvau.ui")
THEME = Path(__file__).with_name("theme.qss")
PAGES = [("🎙  Live", "live"), ("💬  Type to Speak", "tts"), ("🎛  Soundboard", "board"),
         ("📚  Voice Library", "library"), ("⚙  System", "system")]


class MainWindow(QMainWindow):
    def __init__(self, state: AppState, engine: EngineProcess | None = None) -> None:
        super().__init__()
        self.state = state
        self.engine = engine
        self.setWindowTitle(f"RVAU · Real-Time Voice & Audio Mimicry Utility  {__version__}")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 680)

        central = QWidget()
        central.setObjectName("page")
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        side = QWidget()
        side.setFixedWidth(220)
        side.setStyleSheet("background: #101216;")
        sv = QVBoxLayout(side)
        sv.setContentsMargins(0, 0, 0, 0)
        brand = QLabel("RVAU")
        brand.setObjectName("brand")
        sub = QLabel("voice & audio studio")
        sub.setObjectName("brandSub")
        sv.addWidget(brand)
        sv.addWidget(sub)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        for label, key in PAGES:
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.nav.addItem(it)
        sv.addWidget(self.nav, 1)
        h.addWidget(side)

        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {
            "live": MicRack(state), "tts": TtsDeck(state), "board": SoundboardGrid(state),
            "library": LibraryView(state), "system": SystemView(state),
        }
        for _label, key in PAGES:
            page = self.pages[key]
            wrap = QWidget()
            wl = QVBoxLayout(wrap)
            wl.setContentsMargins(18, 14, 18, 14)
            wl.addWidget(page)
            self.stack.addWidget(wrap)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        sb = self.statusBar()
        self.conn_led = Led("Engine connection")
        self.conn_lbl = QLabel("Starting engine…")
        self.voice_lbl = QLabel("")
        self.latency = LatencyBadge()
        self.msg_lbl = QLabel("")
        self.msg_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sb.addWidget(self.conn_led)
        sb.addWidget(self.conn_lbl)
        sb.addWidget(self.msg_lbl, 1)
        sb.addPermanentWidget(self.voice_lbl)
        sb.addPermanentWidget(self.latency)
        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(lambda: self.msg_lbl.setText(""))

        state.connection.connect(self._on_connection)
        state.voice_changed.connect(self._on_voice)
        state.stats.connect(self._on_stats)
        state.message.connect(self.show_message)
        state.job.connect(self._on_job)

    # ------------------------------------------------------------------ status
    def _on_connection(self, ok: bool) -> None:
        self.conn_led.set_on(ok)
        self.conn_lbl.setText("Engine connected" if ok else "Engine disconnected — retrying…")

    def _on_voice(self, v: dict[str, Any]) -> None:
        prof = self.state.profile(v.get("profile_id")) or {}
        name = prof.get("name") or v.get("profile_id")
        self.voice_lbl.setText({"loaded": f"Voice: {name}", "loading": f"Loading {name}…",
                                "failed": "Voice failed"}.get(str(v.get("state")), "No voice"))

    def _on_stats(self, s: dict[str, Any]) -> None:
        if s.get("running"):
            self.latency.set_latency(float(s.get("latency_ms", 0)),
                                     float(s.get("latency_budget_ms", 150)))
        else:
            self.latency.set_latency(None)

    def _on_job(self, j: dict[str, Any]) -> None:
        if j.get("state") == "running":
            self.conn_lbl.setText(f"{j['title']}: {j['progress'] * 100:.0f}%")
        elif j.get("state") in ("done", "failed", "cancelled"):
            self._on_connection(self.state.events.is_connected)

    def show_message(self, level: str, text: str) -> None:
        color = {"error": "#f25f5c", "warning": "#f5a524"}.get(level, "#8b93a1")
        self.msg_lbl.setStyleSheet(f"color: {color};")
        self.msg_lbl.setText(text)
        self._msg_timer.start(12_000 if level == "error" else 6_000)
        if level == "error":
            log.warning(text)

    # ------------------------------------------------------------------ lifecycle
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        self.conn_lbl.setText("Shutting down…")
        QApplication.processEvents()
        self.state.events.close()
        if self.engine is not None:
            self.engine.stop()
        event.accept()


def _load_theme(app: QApplication) -> None:
    try:
        app.setStyleSheet(THEME.read_text(encoding="utf-8"))
    except OSError:
        pass


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau")
    ap.add_argument("--attach", type=int, metavar="PORT",
                    help="connect to an engine already running on this port")
    ap.add_argument("--token", help="engine token (with --attach)")
    args, qt_args = ap.parse_known_args(argv if argv is not None else sys.argv[1:])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("RVAU")
    app.setOrganizationName("RVAU")
    app.setStyle("Fusion")
    icon = Path(__file__).with_name("icon.png")
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    _load_theme(app)

    paths = AppPaths.default()
    engine: EngineProcess | None = None
    if args.attach:
        if not args.token:
            ap.error("--attach needs --token")
        port, token = args.attach, args.token
    else:
        port, token = free_port(), new_token()
        engine = EngineProcess(port, token, paths.logs / "engine.log")

    client = EngineClient(port, token)
    events = EventStream(port, token)
    state = AppState(client, events)
    win = MainWindow(state, engine)
    win.show()

    def engine_failed(text: str) -> None:
        QMessageBox.critical(win, "RVAU engine", text[-4000:] + f"\n\nFull log: "
                             f"{paths.logs / 'engine.log'}")
        win.conn_lbl.setText("Engine not running")

    if engine is not None:
        engine.ready.connect(events.open)
        engine.failed.connect(engine_failed)
        engine.start()
    else:
        events.open()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(run())
