"""Real-time audio router: mic -> voice changer -> mixer -> virtual cable + monitor.

Threads (none of them ever waits on another)::

  PortAudio input cb ──► mic_ring ──► [vc thread] LiveConverter (gate+model+SOLA)
                                               │
                                               ▼
  TTS engine thread ─────────────────────► voice_ring    tts_ring ◄── TtsEngine sink
                                               │             │
  Soundboard triggers (SimpleQueue) ──┐        ▼             ▼
                                      └► PortAudio cable-output cb: mix + ducking
                                                     + master + soft limiter
                                                     │──► virtual cable (Discord/OBS mic)
                                                     └──► monitor_ring ─► headphones cb

Input, cable and monitor run as separate PortAudio streams because they are
usually different devices with independent clocks. Ring-buffer fill levels
absorb the drift: the vc thread trims the voice ring when it grows beyond
its target, and an underrun is counted and padded with silence instead of
stalling. All heavy work (inference) happens on the vc thread; the
callbacks only copy, add and multiply arrays.
"""

from __future__ import annotations

import logging
import os
import platform
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from rvau.config import AudioSettings
from rvau.engine.ringbuffer import RingBuffer
from rvau.engine.sola import LiveConverter, rms_db
from rvau.engine.soundboard import Soundboard
from rvau.system import audio_devices

log = logging.getLogger("rvau.router")


def db_to_gain(db: float) -> float:
    return 0.0 if db <= -90 else float(10 ** (db / 20))


@dataclass
class RouterControls:
    """Live-tweakable parameters. Plain attribute writes are atomic, so the UI
    thread can set these while the audio threads read them."""

    live_enabled: bool = True        # False = voice channel muted ("Live" toggle off)
    bypass: bool = False             # True = dry mic instead of converted voice
    pitch: int = 0                   # -12..+12 semitones
    index_rate: float = 0.5          # 0..1 RVC retrieval strength
    formant: float = 0.0             # -6..+6 semitones (RVC only)
    gate_db: float = -50.0           # noise gate threshold
    voice_gain_db: float = 0.0
    tts_gain_db: float = 0.0
    board_gain_db: float = 0.0
    master_gain_db: float = 0.0
    ducking: bool = True             # lower live voice while TTS/soundboard play
    duck_db: float = -60.0           # -60 ≈ mute; -12 = just lower
    duck_attack_ms: float = 15.0
    duck_release_ms: float = 350.0
    monitor_enabled: bool = True
    monitor_gain_db: float = 0.0
    monitor_voice: bool = True       # hear your own converted voice in headphones


@dataclass
class DeviceChoice:
    input: int | str | None = None     # None = system default mic
    cable: int | str | None = "auto"   # "auto" = detected virtual cable
    monitor: int | str | None = None   # None = no monitor stream


@dataclass
class RouterStats:
    running: bool = False
    input_db: float = -120.0
    input_peak_db: float = -120.0
    output_db: float = -120.0
    output_peak_db: float = -120.0
    gate_open: bool = False
    infer_ms: float = 0.0
    latency_ms: float = 0.0
    voice_buffer_ms: float = 0.0
    tts_active: bool = False
    board_active: bool = False
    duck_gain: float = 1.0
    input_overflows: int = 0
    output_underruns: int = 0
    vc_late_blocks: int = 0
    stream_status_flags: int = 0
    engine: str = "none"
    devices: dict[str, str] = field(default_factory=dict)
    vc_errors: int = 0
    last_error: str = ""


def soft_limit(x: np.ndarray, knee: float = 0.89) -> np.ndarray:
    """Transparent below ``knee`` (≈ -1 dBFS), smooth tanh saturation above, never > 1."""
    a = np.abs(x)
    over = a > knee
    if not over.any():
        return x
    y = x.copy()
    head = 1.0 - knee
    y[over] = np.sign(x[over]) * (knee + head * np.tanh((a[over] - knee) / head))
    return y


class AudioRouter:
    def __init__(self, settings: AudioSettings | None = None,
                 soundboard: Soundboard | None = None) -> None:
        self.settings = settings or AudioSettings()
        self.sr = self.settings.bus_sample_rate
        self.controls = RouterControls()
        self.soundboard = soundboard
        self.stats = RouterStats()
        sr = self.sr
        self.mic_ring = RingBuffer(sr * 2)
        self.voice_ring = RingBuffer(sr * 2)
        self.tts_ring = RingBuffer(sr * 120)    # long TTS lines buffer ahead of playback
        self.monitor_ring = RingBuffer(sr)
        self._converter: LiveConverter | None = None
        self._pending_converter: LiveConverter | None = None
        self._streams: list[Any] = []
        self._failed_api: str | None = None
        self._running = False
        self._vc_thread: threading.Thread | None = None
        self._duck_gain = 1.0
        self._voice_primed = False
        self._io_latency_s = 0.0
        self._model_lookahead_ms = 0.0
        self._applied_params: tuple[int, float, float] | None = None
        self._scratch = np.zeros(0, dtype=np.float32)

    # ------------------------------------------------------------------ converter
    def set_converter(self, conv: LiveConverter | None, lookahead_ms: float = 0.0) -> None:
        """Swap the live voice model; picked up by the vc thread at the next block."""
        self._pending_converter = conv
        self._model_lookahead_ms = lookahead_ms
        if not self._running:
            self._converter = conv

    @property
    def block(self) -> int:
        conv = self._converter or self._pending_converter
        return conv.block if conv else self.sr * 20 // 1000

    def _voice_target_fill(self) -> int:
        # Keep ~1 block + 1 I/O block queued: enough to ride out jitter in
        # inference time, no more (every queued sample is latency).
        return self.block + self.settings.io_block_frames

    # ------------------------------------------------------------------ TTS / board
    def tts_sink(self, block: np.ndarray) -> None:
        """TtsEngine sink. Back-pressures the TTS thread when the buffer is full
        (never drops speech), but gives up if the buffer is being flushed."""
        x = np.asarray(block, dtype=np.float32)
        clears = self.tts_ring._clear_req
        while x.size:
            n = self.tts_ring.write(x)
            x = x[n:]
            if x.size:
                if self.tts_ring._clear_req != clears or not self._running:
                    return
                time.sleep(0.01)

    def flush_tts(self) -> None:
        self.tts_ring.request_clear()

    # ------------------------------------------------------------------ processing
    def process_input(self, indata: np.ndarray) -> None:
        """PortAudio input callback body (also used by tests)."""
        mono = indata[:, 0] if indata.ndim == 2 and indata.shape[1] == 1 else \
            (indata.mean(axis=1) if indata.ndim == 2 else indata)
        mono = np.asarray(mono, dtype=np.float32)
        self.mic_ring.write(mono, drop_oldest=True)
        if mono.size:
            peak = float(np.max(np.abs(mono)))
            self.stats.input_peak_db = 20 * np.log10(peak + 1e-9)
            self.stats.input_db = rms_db(mono)

    def vc_step(self) -> bool:
        """Convert one block if available. Returns False when idle."""
        if self._pending_converter is not self._converter:
            old, self._converter = self._converter, self._pending_converter
            self._applied_params = None
            if old is not None and old is not self._converter:
                threading.Thread(target=old.model.close, daemon=True).start()
        conv = self._converter
        block = self.block
        blk = self.mic_ring.read_exact(block)
        if blk is None:
            return False
        # If inference fell behind, don't let the mic backlog turn into
        # seconds of delay: keep at most two blocks queued behind this one.
        mic_backlog = self.mic_ring.fill - 2 * block
        if mic_backlog > 0:
            self.mic_ring.request_skip(mic_backlog)
        c = self.controls
        t0 = time.perf_counter()
        if not c.live_enabled:
            out = np.zeros(block, dtype=np.float32)
            self.stats.gate_open = False
        elif c.bypass or conv is None:
            out = blk
            self.stats.gate_open = True
        else:
            params = (c.pitch, c.index_rate, c.formant)
            if params != self._applied_params:
                conv.model.set_params(*params)
                self._applied_params = params
            conv.set_gate(c.gate_db)
            out, st = conv.process(blk)
            self.stats.gate_open = st.gate_open
            self.stats.infer_ms = conv.infer_ms_avg
        elapsed = time.perf_counter() - t0
        if elapsed > block / self.sr:
            self.stats.vc_late_blocks += 1   # inference slower than real time
        # Drift / backlog control: never let queued voice exceed the target by
        # more than one block (drop oldest instead of growing latency).
        backlog = self.voice_ring.fill - (self._voice_target_fill() + block)
        if backlog > 0:
            self.voice_ring.request_skip(backlog)
        self.voice_ring.write(out * db_to_gain(c.voice_gain_db))
        return True

    def _vc_loop(self) -> None:
        while self._running:
            try:
                if not self.vc_step():
                    time.sleep(0.001)
            except Exception as exc:  # noqa: BLE001
                # Never fall back to the dry mic: the user would go out to the
                # call with their real voice without noticing. Stay silent,
                # report the error, keep retrying (the worker restarts itself).
                log.exception("voice conversion failed")
                self.stats.vc_errors += 1
                self.stats.last_error = f"Voice conversion failed: {type(exc).__name__}: " \
                    f"{str(exc)[-600:]}"
                self.mic_ring.request_skip(self.mic_ring.fill)
                time.sleep(0.5)

    def _duck_ramp(self, active: bool, frames: int) -> np.ndarray:
        c = self.controls
        target = db_to_gain(c.duck_db) if (active and c.ducking) else 1.0
        tau_ms = c.duck_attack_ms if target < self._duck_gain else c.duck_release_ms
        alpha = 1.0 - np.exp(-frames / (self.sr * max(tau_ms, 1.0) / 1000.0))
        new = self._duck_gain + (target - self._duck_gain) * alpha
        ramp = np.linspace(self._duck_gain, new, frames, dtype=np.float32)
        self._duck_gain = float(new)
        self.stats.duck_gain = self._duck_gain
        return ramp

    def render_output(self, frames: int) -> np.ndarray:
        """Cable-output callback body: returns the mono bus mix for ``frames``."""
        c = self.controls
        voice = np.zeros(frames, dtype=np.float32)
        if not self._voice_primed:
            if self.voice_ring.fill >= self._voice_target_fill():
                self._voice_primed = True
        if self._voice_primed:
            got = self.voice_ring.read_into(voice)
            if got < frames:
                self._voice_primed = False   # underrun: re-prime instead of crackling
                self.stats.output_underruns += 1
        tts = np.zeros(frames, dtype=np.float32)
        tts_active = self.tts_ring.read_into(tts) > 0
        board = np.zeros(frames, dtype=np.float32)
        board_active = self.soundboard.mix_into(board) if self.soundboard else False

        duck = self._duck_ramp(tts_active or board_active, frames)
        mix = voice * duck + tts * db_to_gain(c.tts_gain_db) + board * db_to_gain(c.board_gain_db)
        mix = soft_limit(mix * db_to_gain(c.master_gain_db))

        if c.monitor_enabled:
            mon = mix if c.monitor_voice else soft_limit(
                tts * db_to_gain(c.tts_gain_db) + board * db_to_gain(c.board_gain_db))
            self.monitor_ring.write(mon * db_to_gain(c.monitor_gain_db))
        s = self.stats
        s.tts_active, s.board_active = tts_active, board_active
        s.output_db = rms_db(mix)
        s.output_peak_db = float(20 * np.log10(np.max(np.abs(mix)) + 1e-9)) if frames else -120.0
        s.voice_buffer_ms = 1000.0 * self.voice_ring.fill / self.sr
        s.latency_ms = self.estimate_latency_ms()
        return mix

    def estimate_latency_ms(self) -> float:
        """Mic-in to cable-out latency estimate (what the UI shows)."""
        conv = self._converter
        algo = 0.0
        if conv is not None and not self.controls.bypass:
            algo = conv.cfg.algorithmic_latency_ms + conv.infer_ms_avg + self._model_lookahead_ms
        else:
            algo = 1000.0 * self.block / self.sr
        buffered = 1000.0 * (self.voice_ring.fill + self.mic_ring.fill) / self.sr
        return round(self._io_latency_s * 1000.0 + algo + buffered, 1)

    # ------------------------------------------------------------------ devices
    def _resolve(self, sel: int | str | None, direction: str,
                 exclude_apis: tuple[str, ...] = ()) -> int | None:
        if sel is None or isinstance(sel, int):
            return sel
        devices = audio_devices.list_devices()
        if direction == "output" and sel == "auto":
            st = audio_devices.detect_virtual_cable(devices)
            if not st.found:
                raise RuntimeError("No virtual cable found. " + st.install_hint)
            if st.playback_device is None:  # Linux null sink via PULSE_SINK
                os.environ["PULSE_SINK"] = audio_devices.LINUX_SINK_NAME
                return self._resolve("pulse", "output")
            sel = st.playback_device.name
        dev = audio_devices.find_device(devices, sel, "input" if direction == "input" else
                                        "output", exclude_apis)
        if dev is None:
            raise RuntimeError(f"No {direction} device matching '{sel}'")
        return dev.index

    def start(self, devices: DeviceChoice | None = None) -> None:
        """Open the streams. On Windows, if a host API refuses a device (WASAPI
        format mismatch, WDM-KS driver errors), retry on the next API."""
        import sounddevice as sd

        if self._running:
            return
        devices = devices or DeviceChoice()
        excluded: tuple[str, ...] = ()
        last: Exception | None = None
        for _attempt in range(3):
            try:
                self._open(sd, devices, excluded)
                return
            except Exception as exc:  # noqa: BLE001 - PortAudioError, RuntimeError
                last = exc
                if isinstance(exc, RuntimeError) and "No " in str(exc)[:4]:
                    raise
                failed = self._failed_api
                if platform.system() != "Windows" or not failed or failed in excluded:
                    raise
                log.warning("Opening audio via %s failed (%s); trying another API", failed, exc)
                excluded = (*excluded, failed)
        assert last is not None
        raise last

    def _open(self, sd: Any, devices: DeviceChoice, exclude_apis: tuple[str, ...]) -> None:
        self._failed_api = None
        in_dev = self._resolve(devices.input, "input", exclude_apis)
        cable_dev = self._resolve(devices.cable, "output", exclude_apis)
        mon_dev = self._resolve(devices.monitor, "output", exclude_apis)

        def api_of(dev: int | None) -> str:
            if dev is None:
                dev = sd.default.device[0]
            return str(sd.query_hostapis(sd.query_devices(dev)["hostapi"])["name"])

        def wasapi_ok(dev: int | None) -> Any:
            if platform.system() != "Windows" or dev is None or "WASAPI" not in api_of(dev):
                return None
            try:  # let Windows resample if the device is not set to 48 kHz
                return sd.WasapiSettings(exclusive=False, auto_convert=True)
            except TypeError:
                return sd.WasapiSettings(exclusive=False)

        io = self.settings.io_block_frames

        def in_cb(indata: np.ndarray, frames: int, t: Any, status: Any) -> None:
            if status:
                self.stats.stream_status_flags += 1
            self.process_input(indata)

        def out_cb(outdata: np.ndarray, frames: int, t: Any, status: Any) -> None:
            if status:
                self.stats.stream_status_flags += 1
            outdata[:] = self.render_output(frames)[:, None]

        def mon_cb(outdata: np.ndarray, frames: int, t: Any, status: Any) -> None:
            buf = np.zeros(frames, dtype=np.float32)
            self.monitor_ring.read_into(buf)
            outdata[:] = buf[:, None]

        def channels(dev: int | None, kind: str) -> int:
            info = sd.query_devices(dev, kind)
            key = "max_input_channels" if kind == "input" else "max_output_channels"
            return max(1, min(2, int(info[key])))

        def open_stream(factory: Any, dev: int | None, **kw: Any) -> Any:
            try:
                return factory(device=dev, samplerate=self.sr, blocksize=io, dtype="float32",
                               latency="low", extra_settings=wasapi_ok(dev), **kw)
            except Exception:
                self._failed_api = api_of(dev)
                raise

        self._running = True
        try:
            s_in = open_stream(sd.InputStream, in_dev, channels=1, callback=in_cb)
            self._streams = [s_in]
            s_out = open_stream(sd.OutputStream, cable_dev,
                                channels=channels(cable_dev, "output"), callback=out_cb)
            self._streams.append(s_out)
            if mon_dev is not None and mon_dev != cable_dev:
                self._streams.append(open_stream(sd.OutputStream, mon_dev,
                                                 channels=channels(mon_dev, "output"),
                                                 callback=mon_cb))
            for st in self._streams:
                try:
                    st.start()
                except Exception:
                    self._failed_api = api_of(st.device)
                    raise
            self._vc_thread = threading.Thread(target=self._vc_loop, daemon=True, name="rvau-vc")
            self._vc_thread.start()
        except Exception:
            self.stop()
            raise
        self._io_latency_s = float(s_in.latency) + float(s_out.latency)
        names = {"input": sd.query_devices(s_in.device)["name"],
                 "cable": sd.query_devices(s_out.device)["name"]}
        if len(self._streams) > 2:
            names["monitor"] = sd.query_devices(self._streams[2].device)["name"]
        self.stats.devices = names
        self.stats.running = True
        self.stats.engine = self._converter.model.name if self._converter else "none"
        log.info("Router started: %s (%s), I/O latency %.1f ms", names,
                 api_of(s_out.device), self._io_latency_s * 1000)

    def stop(self) -> None:
        self._running = False
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._streams = []
        if self._vc_thread is not None:
            self._vc_thread.join(timeout=2)
            self._vc_thread = None
        self.stats.running = False

    def snapshot(self) -> dict[str, Any]:
        s = self.stats
        s.input_overflows = self.mic_ring.overflows
        return asdict(s)
