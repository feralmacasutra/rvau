"""System-wide hotkeys (work while RVAU is minimised / unfocused).

Bindings are strings like ``"F5"``, ``"Ctrl+F1"``, ``"Num3"``, ``"Shift+NumAdd"``.
Numpad keys are matched by virtual-key code, because pynput reports them
as plain digits otherwise and "Num1" would collide with the "1" key.

pynput's low-level hook must return fast (Windows silently drops hooks
that take > ~300 ms), so matched actions are handed to a dispatcher
thread; the hook itself only compares integers. Auto-repeat is
suppressed: an action fires once per physical press.
"""

from __future__ import annotations

import logging
import platform
import queue
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("rvau.hotkeys")

MODIFIERS = ("ctrl", "alt", "shift", "cmd")

# Numpad virtual-key / key codes per OS.
_NUMPAD_WIN = {**{f"num{i}": 0x60 + i for i in range(10)},
               "nummul": 0x6A, "numadd": 0x6B, "numsub": 0x6D, "numdec": 0x6E, "numdiv": 0x6F}
_NUMPAD_X11 = {**{f"num{i}": 0xFFB0 + i for i in range(10)},
               "nummul": 0xFFAA, "numadd": 0xFFAB, "numsub": 0xFFAD, "numdec": 0xFFAE,
               "numdiv": 0xFFAF}
_MAC_KP = [0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5B, 0x5C]
_NUMPAD_MAC = {**{f"num{i}": _MAC_KP[i] for i in range(10)},
               "nummul": 0x43, "numadd": 0x45, "numsub": 0x4E, "numdec": 0x41, "numdiv": 0x4B}


def numpad_table(system: str | None = None) -> dict[str, int]:
    system = system or platform.system()
    return _NUMPAD_WIN if system == "Windows" else _NUMPAD_MAC if system == "Darwin" else _NUMPAD_X11


@dataclass(frozen=True)
class Combo:
    mods: frozenset[str]
    key: str          # canonical: "f1".."f24", "vk:<int>", or a single character

    def __str__(self) -> str:
        parts = [m.capitalize() for m in MODIFIERS if m in self.mods]
        return "+".join([*parts, self.key.upper() if self.key.startswith("f") else self.key])


def parse_combo(text: str, system: str | None = None) -> Combo:
    parts = [p.strip().lower() for p in re.split(r"\s*\+\s*", text.strip()) if p.strip()]
    if not parts:
        raise ValueError("empty hotkey")
    *mods, key = parts
    aliases = {"control": "ctrl", "option": "alt", "win": "cmd", "super": "cmd", "meta": "cmd"}
    mods = [aliases.get(m, m) for m in mods]
    bad = [m for m in mods if m not in MODIFIERS]
    if bad:
        raise ValueError(f"unknown modifier(s) {bad} in {text!r}")
    key = key.replace("numpad", "num").replace("kp", "num")
    if re.fullmatch(r"f([1-9]|1[0-9]|2[0-4])", key):
        canon = key
    elif key in numpad_table(system):
        canon = f"vk:{numpad_table(system)[key]}"
    elif len(key) == 1:
        canon = key
    else:
        raise ValueError(f"unsupported key {key!r} in {text!r} (use F1–F24, Num0–Num9, "
                         "NumAdd/NumSub/NumMul/NumDiv/NumDec, or a single character)")
    return Combo(frozenset(mods), canon)


def key_id(key: Any) -> tuple[str | None, str | None]:
    """Map a pynput key event to (modifier name, canonical key)."""
    name = getattr(key, "name", None)  # pynput.keyboard.Key members
    if name:
        for m in MODIFIERS:
            if name == m or name.startswith(m + "_"):
                return m, None
        if re.fullmatch(r"f\d+", name):
            return None, name
        return None, f"key:{name}"
    vk = getattr(key, "vk", None)
    char = getattr(key, "char", None)
    if vk is not None and vk in numpad_table().values():
        return None, f"vk:{vk}"
    if char:
        return None, char.lower()
    if vk is not None:
        return None, f"vk:{vk}"
    return None, None


class HotkeyManager:
    """Owns the pynput listener and a dispatcher thread.

    ``bind("F5", "pad:airhorn")`` maps a combo to an action string; the
    ``dispatch`` callable receives the action string on the dispatcher thread.
    """

    def __init__(self, dispatch: Callable[[str], None]) -> None:
        self.dispatch = dispatch
        self._bindings: dict[Combo, str] = {}
        self._mods: set[str] = set()
        self._down: set[str] = set()
        self._q: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._listener: Any = None
        self._worker: threading.Thread | None = None

    # ------------------------------------------------------------- bindings
    def bind(self, combo: str, action: str) -> Combo:
        c = parse_combo(combo)
        existing = self._bindings.get(c)
        if existing and existing != action:
            raise ValueError(f"{c} is already bound to {existing}")
        self._bindings = {**self._bindings, c: action}
        return c

    def unbind(self, combo: str) -> None:
        c = parse_combo(combo)
        self._bindings = {k: v for k, v in self._bindings.items() if k != c}

    def clear(self) -> None:
        self._bindings = {}

    @property
    def bindings(self) -> dict[str, str]:
        return {str(k): v for k, v in self._bindings.items()}

    # ------------------------------------------------------------- events (hook thread)
    def on_press(self, key: Any) -> None:
        mod, k = key_id(key)
        if mod:
            self._mods.add(mod)
            return
        if k is None or k in self._down:   # auto-repeat
            return
        self._down.add(k)
        action = self._bindings.get(Combo(frozenset(self._mods), k))
        if action:
            self._q.put(action)

    def on_release(self, key: Any) -> None:
        mod, k = key_id(key)
        if mod:
            self._mods.discard(mod)
        elif k is not None:
            self._down.discard(k)

    # ------------------------------------------------------------- lifecycle
    def _run_dispatch(self) -> None:
        while True:
            action = self._q.get()
            if action is None:
                return
            try:
                self.dispatch(action)
            except Exception:
                log.exception("hotkey action %s failed", action)

    def start(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._run_dispatch, daemon=True,
                                            name="rvau-hotkeys")
            self._worker.start()
        if self._listener is None:
            from pynput import keyboard

            self._listener = keyboard.Listener(on_press=self.on_press,
                                               on_release=self.on_release)
            self._listener.daemon = True
            self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        if self._worker is not None:
            self._q.put(None)
            self._worker.join(timeout=2)
            self._worker = None
