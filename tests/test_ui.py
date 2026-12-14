"""Phase 5 UI smoke tests: real engine API on a thread + the real Qt window (offscreen)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402

from rvau.api.server import Engine, run_in_thread  # noqa: E402
from rvau.config import AppPaths  # noqa: E402
from rvau.profiles.schema import BuildState, VoiceProfile  # noqa: E402
from rvau.ui.app import MainWindow  # noqa: E402
from rvau.ui.client import EngineClient, EventStream, free_port  # noqa: E402
from rvau.ui.state import AppState  # noqa: E402
from rvau.ui.widgets import LabeledDial, LevelMeter, combo_from_event  # noqa: E402

TOKEN = "ui-test-token"


def _key(key: Qt.Key, mods: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
         text: str = "") -> QKeyEvent:
    return QKeyEvent(QEvent.Type.KeyPress, key, mods, text)


def test_combo_from_event(qtbot: Any) -> None:
    km = Qt.KeyboardModifier
    assert combo_from_event(_key(Qt.Key.Key_F5)) == "F5"
    assert combo_from_event(_key(Qt.Key.Key_F1, km.ControlModifier | km.ShiftModifier)) == \
        "Ctrl+Shift+F1"
    assert combo_from_event(_key(Qt.Key.Key_3, km.KeypadModifier, "3")) == "Num3"
    assert combo_from_event(_key(Qt.Key.Key_Plus, km.KeypadModifier, "+")) == "NumAdd"
    assert combo_from_event(_key(Qt.Key.Key_Q, km.AltModifier, "q")) == "Alt+q"
    assert combo_from_event(_key(Qt.Key.Key_Control, km.ControlModifier)) is None


def test_dial_and_meter(qtbot: Any) -> None:
    d = LabeledDial("Pitch", -12, 12, 0, 1)
    qtbot.addWidget(d)
    seen: list[float] = []
    d.value_changed.connect(seen.append)
    d.dial.setValue(d.dial.value() + 5)
    assert seen == [5.0] and d.readout.text() == "5"
    d.set_value(-3)                       # programmatic: no signal
    assert seen == [5.0] and d.value() == -3
    m = LevelMeter("x")
    qtbot.addWidget(m)
    m.set_level(-6, -1)
    m.repaint()


@pytest.fixture()
def live_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("RVAU_HOME", str(tmp_path))
    paths = AppPaths.default()
    d = paths.voices / "alice"
    d.mkdir(parents=True)
    p = VoiceProfile(id="alice", name="Alice")
    p.zero_shot.state = BuildState.READY
    (d / "profile.json").write_text(p.model_dump_json(), encoding="utf-8")
    (d / "ingest_manifest.json").write_text('{"display_name": "Alice"}')
    engine = Engine(paths)
    port = free_port()
    server, thread = run_in_thread(engine, TOKEN, port)
    t0 = time.monotonic()
    while not server.started and time.monotonic() - t0 < 10:
        time.sleep(0.02)
    yield engine, port, paths
    server.should_exit = True
    thread.join(timeout=10)


def test_main_window_against_engine(qtbot: Any, live_engine: Any, tmp_path: Path) -> None:
    engine, port, _paths = live_engine
    client = EngineClient(port, TOKEN)
    events = EventStream(port, TOKEN)
    state = AppState(client, events)
    win = MainWindow(state, None)
    qtbot.addWidget(win)
    win.show()
    with qtbot.waitSignal(state.connection, timeout=5000):
        events.open()
    qtbot.waitUntil(lambda: bool(state.library), timeout=5000)

    lib = win.pages["library"]
    assert lib.list.count() == 1
    lib.list.setCurrentRow(0)
    assert lib.d_name.text() == "Alice" and lib.use_btn.isEnabled()

    rack = win.pages["live"]
    qtbot.waitUntil(lambda: rack.voice_combo.count() == 1, timeout=5000)
    qtbot.waitUntil(lambda: rack.cable_combo.count() >= 1, timeout=5000)  # even w/o devices
    rack.pitch.set_value(7, emit=True)
    rack.bypass_btn.setChecked(True)
    qtbot.waitUntil(lambda: engine.session.router.controls.pitch == 7, timeout=3000)
    qtbot.waitUntil(lambda: engine.session.router.controls.bypass is True, timeout=3000)

    wav = tmp_path / "beep.wav"
    sf.write(wav, np.full(4800, 0.2, dtype=np.float32), 48_000)
    grid = win.pages["board"]
    grid._add_path(str(wav))
    qtbot.waitUntil(lambda: len(grid.buttons) == 1, timeout=5000)
    btn = next(iter(grid.buttons.values()))
    assert btn.pad["label"] == "beep" and btn.pad["_auto_hotkey"] == "F1"
    qtbot.mouseClick(btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(engine.session.soundboard._cmds.qsize()
                                 or engine.session.soundboard.playing), timeout=3000)

    deck = win.pages["tts"]
    assert not deck.speak_btn.isEnabled()          # no voice loaded yet
    for i in range(win.nav.count()):
        win.nav.setCurrentRow(i)
        qtbot.wait(20)

    errors: list[str] = []
    state.message.connect(lambda lvl, m: lvl == "error" and errors.append(m))
    client.post("/api/tts/speak", {"text": "hi"})
    qtbot.waitUntil(lambda: bool(errors), timeout=3000)
    assert "Load a voice" in errors[0]
    events.close()
