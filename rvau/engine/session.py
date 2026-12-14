"""LiveSession: one object that runs Mode A + Mode B together.

    python -m rvau.engine.session --list-devices
    python -m rvau.engine.session --profile <id> [--input "USB Mic"] [--cable auto]
                                  [--monitor "Headphones"] [--engine rvc|seed-vc]

Console mode is the Phase 4 test harness: type a line + Enter to speak it
through TTS into the virtual mic; slash commands control everything else
(/help). Phase 5's UI drives the same LiveSession through the API.

Default hotkeys: F1–F8 trigger soundboard pads in order (unless a pad has its
own binding), F9 = stop/interrupt TTS, F10 = bypass, F11 = live on/off,
F12 = stop all pads.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rvau.config import AppPaths, Settings
from rvau.engine.audio_router import AudioRouter, DeviceChoice
from rvau.engine.hotkeys import HotkeyManager, parse_combo
from rvau.engine.sola import LiveConfig, LiveConverter
from rvau.engine.soundboard import Soundboard

log = logging.getLogger("rvau.session")

DEFAULT_HOTKEYS = {"F9": "tts:stop", "F10": "vc:bypass", "F11": "vc:live", "F12": "board:stop"}


@dataclass
class SessionEvents:
    tts: list[tuple[str, int, dict[str, object]]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class LiveSession:
    def __init__(self, paths: AppPaths | None = None, settings: Settings | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.settings = settings or Settings.load(self.paths)
        self.soundboard = Soundboard(self.paths.soundboard, self.settings.audio.bus_sample_rate)
        self.router = AudioRouter(self.settings.audio, self.soundboard)
        self.hotkeys = HotkeyManager(self.handle_action)
        self.events = SessionEvents()
        self.runtime: Any = None
        self.tts: Any = None
        self.profile_id: str | None = None
        self.engine_name: str = "none"
        self._listeners: list[Any] = []
        self._lock = threading.RLock()
        self._hotkeys_on = False
        self.extra_hotkeys: dict[str, str] = self._load_extra_hotkeys()

    # ------------------------------------------------------------ persisted hotkeys
    @property
    def hotkeys_file(self) -> Path:
        return self.paths.data / "hotkeys.json"

    def _load_extra_hotkeys(self) -> dict[str, str]:
        try:
            raw = json.loads(self.hotkeys_file.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError, AttributeError):
            return {}

    def set_extra_hotkeys(self, extra: dict[str, str]) -> None:
        """Replace user hotkeys (validated by binding them) and persist them."""
        with self._lock:
            old = self.extra_hotkeys
            self.extra_hotkeys = dict(extra)
            try:
                self.apply_hotkeys()
            except ValueError:
                self.extra_hotkeys = old
                self.apply_hotkeys()
                raise
            self.paths.data.mkdir(parents=True, exist_ok=True)
            tmp = self.hotkeys_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.extra_hotkeys, indent=2), encoding="utf-8")
            tmp.replace(self.hotkeys_file)

    # ------------------------------------------------------------ voice
    def load_profile(self, profile_id: str, engine: str | None = None,
                     with_tts: bool = True) -> None:
        """Load (or switch to) a voice. Audio keeps running during the swap."""
        with self._lock:
            self._load_profile_locked(profile_id, engine, with_tts)

    def _load_profile_locked(self, profile_id: str, engine: str | None, with_tts: bool) -> None:
        from rvau.engine.cloner import VoiceRuntime  # noqa: PLC0415
        from rvau.engine.live_models import SeedVcLiveModel, create_live_model  # noqa: PLC0415

        rt = VoiceRuntime(profile_id, self.paths).open(with_tts=with_tts, with_rvc=True)
        a = self.settings.audio
        model = create_live_model(rt.dir, rt.profile, self.paths, prefer=engine)
        block_ms = a.vc_block_ms
        if isinstance(model, SeedVcLiveModel):
            block_ms = max(160.0, round(block_ms / 20.0) * 20.0)  # Seed-VC: 20 ms units, heavier
        cfg = LiveConfig(sample_rate=a.bus_sample_rate, block_ms=block_ms,
                         extra_ms=a.vc_context_ms, crossfade_ms=a.sola_crossfade_ms,
                         search_ms=a.sola_search_ms, gate_db=self.router.controls.gate_db)
        conv = LiveConverter(model, cfg)
        self.router.set_converter(conv, lookahead_ms=getattr(model, "lookahead_ms", 0.0))

        old_tts, old_rt = self.tts, self.runtime
        self.tts = None
        if rt.tts_backend is not None:
            self.tts = rt.make_tts_engine(self.router.tts_sink, a.bus_sample_rate,
                                          on_event=self._on_tts_event,
                                          on_flush=self.router.flush_tts)
        self.runtime, self.profile_id = rt, profile_id
        self.engine_name = getattr(model, "name", "unknown")
        if old_tts is not None:
            old_tts.close()
        if old_rt is not None:
            old_rt.close()

    def unload_profile(self) -> None:
        """Drop the voice: the mic passes through dry until another voice loads."""
        with self._lock:
            self.router.set_converter(None)
            old_tts, old_rt = self.tts, self.runtime
            self.tts, self.runtime, self.profile_id, self.engine_name = None, None, None, "none"
            if old_tts is not None:
                old_tts.close()
            if old_rt is not None:
                old_rt.close()

    def _on_tts_event(self, kind: str, uid: int, info: dict[str, object]) -> None:
        self.events.tts.append((kind, uid, info))
        del self.events.tts[:-200]
        for cb in list(self._listeners):
            cb("tts", kind, uid, info)

    def add_listener(self, cb: Any) -> None:
        self._listeners.append(cb)

    # ------------------------------------------------------------ actions
    def speak(self, text: str, **settings: Any) -> int:
        if self.tts is None:
            raise RuntimeError("This voice has no TTS ready.")
        return int(self.tts.speak(text, **settings))

    def stop_speech(self) -> None:
        if self.tts is not None:
            self.tts.interrupt()
        self.router.flush_tts()

    def handle_action(self, action: str) -> None:
        kind, _, arg = action.partition(":")
        c = self.router.controls
        if action == "tts:stop":
            self.stop_speech()
        elif action == "vc:bypass":
            c.bypass = not c.bypass
        elif action == "vc:live":
            c.live_enabled = not c.live_enabled
        elif action == "board:stop":
            self.soundboard.stop_all()
        elif kind == "pad":
            self.soundboard.trigger(arg)
        elif kind == "say":
            self.speak(arg)
        else:
            raise ValueError(f"unknown action {action!r}")

    def apply_hotkeys(self, extra: dict[str, str] | None = None) -> None:
        hk = self.hotkeys
        hk.clear()
        custom = {**self.extra_hotkeys, **(extra or {})}
        # A custom key for a built-in action replaces its default key.
        defaults = {c: a for c, a in DEFAULT_HOTKEYS.items() if a not in custom.values()}
        for combo, action in custom.items():
            hk.bind(combo, action)
        for combo, action in defaults.items():
            try:
                hk.bind(combo, action)
            except ValueError as exc:
                self.events.errors.append(str(exc))
        used = {str(parse_combo(c)) for c in [*defaults, *custom]}
        for pad in self.soundboard.pads:   # explicit pad keys are never auto-assigned
            if pad.hotkey:
                with contextlib.suppress(ValueError):
                    used.add(str(parse_combo(pad.hotkey)))
        free_f = [f"F{i}" for i in range(1, 9)]
        for pad in self.soundboard.pads:
            key = pad.hotkey or next((f for f in free_f if f not in used), None)
            if key is None:
                continue
            try:
                hk.bind(key, f"pad:{pad.id}")
                used.add(key)
            except ValueError as exc:
                self.events.errors.append(str(exc))

    def start_hotkeys(self) -> None:
        """Bind and start global hotkeys (independent of the audio streams)."""
        self.apply_hotkeys()
        if self._hotkeys_on:
            return
        try:
            self.hotkeys.start()
            self._hotkeys_on = True
        except Exception as exc:  # noqa: BLE001 - e.g. no X server / macOS permission
            self.events.errors.append(f"Global hotkeys unavailable: {exc}")

    @property
    def audio_running(self) -> bool:
        return self.router.stats.running

    def start_audio(self, devices: DeviceChoice | None = None) -> None:
        with self._lock:
            self.router.start(devices)

    def stop_audio(self) -> None:
        with self._lock:
            self.router.stop()

    # ------------------------------------------------------------ lifecycle
    def start(self, devices: DeviceChoice | None = None, hotkeys: bool = True) -> None:
        self.router.start(devices)
        if hotkeys:
            self.apply_hotkeys()
            try:
                self.hotkeys.start()
            except Exception as exc:
                self.events.errors.append(f"Global hotkeys unavailable: {exc}")

    def stop(self) -> None:
        self.hotkeys.stop()
        if self.tts is not None:
            self.tts.close()
            self.tts = None
        self.router.stop()
        if self.runtime is not None:
            self.runtime.close()
        from rvau.engine.cloner import VoiceRuntime

        VoiceRuntime.shutdown_shared()


# ---------------------------------------------------------------------- console
HELP = """Commands:
  <text>            speak through TTS          /stop        interrupt TTS
  /bypass           toggle dry mic             /live        toggle voice on/off
  /pitch N          -12..12 semitones          /index X     0..1 RVC index rate
  /formant N        -6..6 semitones            /gate DB     noise gate (e.g. -50)
  /duck on|off      auto-ducking               /speed X     TTS speed 0.7..1.5
  /pad ID           trigger pad                /pads        list pads
  /addpad TEXT      pre-render TTS pad         /addfile PATH  add audio file pad
  /stats            meters + latency           /quit
"""


def _list_devices() -> None:
    from rvau.system import audio_devices

    devs = audio_devices.list_devices()
    for d in devs:
        io = ("in " if d.is_input else "   ") + ("out" if d.is_output else "   ")
        print(f"  [{d.index:>3}] {io}  {d.host_api:<22} {d.name}")
    st = audio_devices.detect_virtual_cable(devs)
    print(f"\nVirtual cable: {st.driver or 'not found'}"
          + (f" -> {st.playback_device.name}" if st.playback_device else ""))


def _fmt_stats(s: dict[str, Any]) -> str:
    return (f"in {s['input_db']:6.1f} dB | out {s['output_db']:6.1f} dB | "
            f"gate {'open' if s['gate_open'] else 'shut'} | infer {s['infer_ms']:5.1f} ms | "
            f"latency {s['latency_ms']:6.1f} ms | underruns {s['output_underruns']} | "
            f"late {s['vc_late_blocks']} | duck {s['duck_gain']:.2f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-live", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--profile")
    ap.add_argument("--engine", choices=("rvc", "seed-vc"))
    ap.add_argument("--input", help="mic name substring or index (default: system mic)")
    ap.add_argument("--cable", default="auto", help="virtual cable name/index (default: auto)")
    ap.add_argument("--monitor", help="headphones name/index (default: none)")
    ap.add_argument("--no-hotkeys", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.list_devices:
        _list_devices()
        return 0
    if not args.profile:
        ap.error("--profile is required (see: python -m rvau.engine.cloner list)")

    def dev(v: str | None) -> int | str | None:
        return int(v) if v is not None and v.isdigit() else v

    sess = LiveSession()
    print("Loading voice…")
    sess.load_profile(args.profile, engine=args.engine)
    sess.start(DeviceChoice(dev(args.input), dev(args.cable), dev(args.monitor)),
               hotkeys=not args.no_hotkeys)
    print(f"Live on {sess.router.stats.devices} with engine {sess.router.stats.engine}.")
    print("Hotkeys:", sess.hotkeys.bindings or "off")
    for e in sess.events.errors:
        print("!", e)
    print(HELP)

    def on_tts(src: str, kind: str, uid: int, info: dict[str, object]) -> None:
        if kind == "first_audio":
            print(f"  [tts #{uid}] first audio after {info['latency_ms']} ms")
        elif kind == "error":
            print(f"  [tts #{uid}] error: {info.get('error')}")

    sess.add_listener(on_tts)
    speed = 1.0
    c = sess.router.controls
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("/"):
                try:
                    sess.speak(line, speed=speed)
                except RuntimeError as exc:
                    print(exc)
                continue
            cmd, _, arg = line[1:].partition(" ")
            try:
                if cmd == "quit":
                    break
                elif cmd == "help":
                    print(HELP)
                elif cmd == "stop":
                    sess.stop_speech()
                elif cmd == "bypass":
                    c.bypass = not c.bypass
                    print("bypass", c.bypass)
                elif cmd == "live":
                    c.live_enabled = not c.live_enabled
                    print("live", c.live_enabled)
                elif cmd == "pitch":
                    c.pitch = max(-12, min(12, int(arg)))
                elif cmd == "index":
                    c.index_rate = max(0.0, min(1.0, float(arg)))
                elif cmd == "formant":
                    c.formant = max(-6.0, min(6.0, float(arg)))
                elif cmd == "gate":
                    c.gate_db = float(arg)
                elif cmd == "duck":
                    c.ducking = arg.strip().lower() != "off"
                elif cmd == "speed":
                    speed = max(0.7, min(1.5, float(arg)))
                elif cmd == "pad":
                    sess.soundboard.trigger(arg)
                elif cmd == "pads":
                    for p in sess.soundboard.pads:
                        print(f"  {p.id:<28} {p.label:<24} {p.hotkey or '':<8} {p.duration_s:.1f}s")
                elif cmd == "addpad":
                    if sess.tts is None:
                        print("no TTS voice loaded")
                    else:
                        p = sess.soundboard.add_tts(arg, sess.tts, profile_id=sess.profile_id)
                        sess.apply_hotkeys()
                        print(f"added {p.id} ({p.duration_s:.1f}s)")
                elif cmd == "addfile":
                    p = sess.soundboard.add_file(Path(arg.strip('"')))
                    sess.apply_hotkeys()
                    print(f"added {p.id} ({p.duration_s:.1f}s)")
                elif cmd == "stats":
                    print(_fmt_stats(sess.router.snapshot()))
                else:
                    print("unknown command; /help")
            except (ValueError, KeyError) as exc:
                print(f"error: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping…")
        sess.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
