"""Audio device enumeration and virtual-microphone driver detection.

Routing model used throughout RVAU::

    mic ──► RVAU ──► [playback side of virtual cable] ══► [capture side] ──► Discord / OBS / game
                └──► headphones (monitor bus)

* Windows: VB-Audio Virtual Cable. RVAU plays into "CABLE Input"; other apps
  record from "CABLE Output". VoiceMeeter's virtual inputs also work.
* macOS: BlackHole. The same "BlackHole 2ch" device is both ends.
* Linux: a PipeWire/PulseAudio null sink plus a remapped source, created by
  :func:`create_linux_virtual_mic`.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Literal

Direction = Literal["input", "output"]


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    default_low_input_latency: float
    default_low_output_latency: float

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0


@dataclass(frozen=True)
class VirtualCableRule:
    driver: str
    # Device RVAU writes to (an output from PortAudio's point of view).
    playback_pattern: str
    # Device other apps select as their microphone (an input to PortAudio).
    capture_pattern: str
    install_hint: str


WINDOWS_RULES: tuple[VirtualCableRule, ...] = (
    VirtualCableRule(
        driver="VB-Audio Virtual Cable",
        playback_pattern=r"^CABLE(-[A-D])? Input",
        capture_pattern=r"^CABLE(-[A-D])? Output",
        install_hint="Download from https://vb-audio.com/Cable/, run "
                     "VBCABLE_Setup_x64.exe as Administrator, then reboot.",
    ),
    VirtualCableRule(
        driver="VB-Audio VoiceMeeter",
        playback_pattern=r"^VoiceMeeter (Aux )?Input",
        capture_pattern=r"^VoiceMeeter (Aux )?Out",
        install_hint="https://vb-audio.com/Voicemeeter/",
    ),
)
MAC_RULES: tuple[VirtualCableRule, ...] = (
    VirtualCableRule(
        driver="BlackHole",
        playback_pattern=r"^BlackHole \d+ch",
        capture_pattern=r"^BlackHole \d+ch",
        install_hint="brew install blackhole-2ch   (then reboot or restart coreaudiod)",
    ),
)
LINUX_SINK_NAME = "rvau_virtual_mic_sink"
LINUX_SOURCE_NAME = "rvau_virtual_mic"
LINUX_RULES: tuple[VirtualCableRule, ...] = (
    VirtualCableRule(
        driver="PipeWire/PulseAudio null sink",
        playback_pattern=rf"{LINUX_SINK_NAME}|RVAU_Virtual_Mic_Sink",
        capture_pattern=rf"{LINUX_SOURCE_NAME}\b|RVAU_Virtual_Mic(?!_Sink)",
        install_hint="python -m rvau.system.doctor --create-linux-mic",
    ),
)


@dataclass
class VirtualCableStatus:
    platform: str
    found: bool
    driver: str | None = None
    playback_device: AudioDevice | None = None
    capture_device: AudioDevice | None = None
    install_hint: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class LatencyProbeResult:
    ok: bool
    sample_rate: int
    block_frames: int
    input_latency_ms: float | None = None
    output_latency_ms: float | None = None
    callbacks: int = 0
    xruns: int = 0
    error: str | None = None

    @property
    def round_trip_ms(self) -> float | None:
        if self.input_latency_ms is None or self.output_latency_ms is None:
            return None
        return self.input_latency_ms + self.output_latency_ms


def _sd() -> Any:
    import sounddevice as sd

    return sd


def list_devices(raw: list[dict[str, Any]] | None = None,
                 host_apis: list[dict[str, Any]] | None = None) -> list[AudioDevice]:
    """Enumerate PortAudio devices. ``raw``/``host_apis`` are for tests."""
    if raw is None or host_apis is None:
        sd = _sd()
        raw = [dict(d) for d in sd.query_devices()]
        host_apis = [dict(h) for h in sd.query_hostapis()]
    devices: list[AudioDevice] = []
    for i, d in enumerate(raw):
        api_idx = int(d.get("hostapi", 0))
        api_name = str(host_apis[api_idx]["name"]) if api_idx < len(host_apis) else "?"
        devices.append(AudioDevice(
            index=int(d.get("index", i)),
            name=str(d["name"]),
            host_api=api_name,
            max_input_channels=int(d["max_input_channels"]),
            max_output_channels=int(d["max_output_channels"]),
            default_samplerate=float(d["default_samplerate"]),
            default_low_input_latency=float(d.get("default_low_input_latency", 0.0)),
            default_low_output_latency=float(d.get("default_low_output_latency", 0.0)),
        ))
    return devices


def preferred_host_api(system: str | None = None) -> str | None:
    system = system or platform.system()
    if system == "Windows":
        # WASAPI shared mode: ~10 ms buffers, native 48 kHz, no MME 2x overhead.
        return "Windows WASAPI"
    if system == "Darwin":
        return "Core Audio"
    return None  # Linux: whatever PortAudio exposes (ALSA via pipewire-alsa).


# Windows host APIs, best first. WDM-KS talks to drivers directly and fails on
# many devices ("WdmSyncIoctl ... GLE=0x490"), so it is only a last resort.
WINDOWS_API_ORDER = ("Windows WASAPI", "MME", "Windows DirectSound", "Windows WDM-KS")


def api_rank(host_api: str, system: str | None = None) -> int:
    """Sort key: lower is better for the current platform."""
    system = system or platform.system()
    if system == "Windows":
        return WINDOWS_API_ORDER.index(host_api) if host_api in WINDOWS_API_ORDER else 2
    return 0 if host_api == preferred_host_api(system) else 1


def find_device(devices: list[AudioDevice], name: str, direction: Direction,
                exclude_apis: tuple[str, ...] = (), system: str | None = None
                ) -> AudioDevice | None:
    """Device by name: exact matches before substring ones, best host API first."""
    def usable(d: AudioDevice) -> bool:
        return (d.is_input if direction == "input" else d.is_output) and \
            d.host_api not in exclude_apis
    want = name.strip().lower()
    exact = [d for d in devices if usable(d) and d.name.strip().lower() == want]
    # MME cuts names to 31 characters, so also match on a shared prefix.
    loose = [d for d in devices if usable(d) and d not in exact and
             (want in d.name.lower() or (len(d.name) >= 28 and want.startswith(d.name.lower())))]
    # Host API first (a working API beats an exact name), then exact names.
    ranked = sorted([(api_rank(d.host_api, system), 0, d.index, d) for d in exact] +
                    [(api_rank(d.host_api, system), 1, d.index, d) for d in loose],
                    key=lambda t: t[:3])
    return ranked[0][3] if ranked else None


def _pick(devices: list[AudioDevice], pattern: str, direction: Direction,
          host_api: str | None) -> AudioDevice | None:
    rx = re.compile(pattern, re.IGNORECASE)
    matches = [
        d for d in devices
        if rx.search(d.name) and (d.is_output if direction == "output" else d.is_input)
    ]
    if not matches:
        return None
    if host_api:
        preferred = [d for d in matches if d.host_api == host_api]
        if preferred:
            return preferred[0]
    return sorted(matches, key=lambda d: api_rank(d.host_api))[0]


def rules_for(system: str) -> tuple[VirtualCableRule, ...]:
    if system == "Windows":
        return WINDOWS_RULES
    if system == "Darwin":
        return MAC_RULES
    return LINUX_RULES


def detect_virtual_cable(devices: list[AudioDevice] | None = None,
                         system: str | None = None) -> VirtualCableStatus:
    system = system or platform.system()
    rules = rules_for(system)
    status = VirtualCableStatus(platform=system, found=False, install_hint=rules[0].install_hint)
    if devices is None:
        try:
            devices = list_devices()
        except Exception as exc:
            status.notes.append(f"Could not query audio devices: {exc}")
            return status
    api = preferred_host_api(system)
    for rule in rules:
        play = _pick(devices, rule.playback_pattern, "output", api)
        cap = _pick(devices, rule.capture_pattern, "input", api)
        if play is not None:
            status.found = True
            status.driver = rule.driver
            status.playback_device = play
            status.capture_device = cap
            status.install_hint = rule.install_hint
            if cap is None:
                status.notes.append("Playback side found but no capture side; "
                                    "other apps may not see the virtual mic.")
            if play.default_samplerate != 48_000:
                status.notes.append(
                    f"'{play.name}' defaults to {play.default_samplerate:.0f} Hz. Set it to "
                    "48000 Hz in Sound settings > Advanced to avoid resampling latency.")
            break
    if system == "Linux" and not status.found:
        server = linux_audio_server()
        if server is None:
            status.notes.append("No PulseAudio/PipeWire server detected (pactl missing).")
            return status
        status.notes.append(f"Audio server: {server}.")
        # PortAudio's ALSA backend usually exposes only "pulse"/"pipewire"/
        # "default", not individual sinks, so ask the server directly. The
        # router (Phase 4) targets the sink with the PULSE_SINK env var.
        if LINUX_SINK_NAME in _pactl_short_list("sinks"):
            status.found = True
            status.driver = LINUX_RULES[0].driver
            status.notes.append(
                f"Sink '{LINUX_SINK_NAME}' exists; RVAU will route to it via the "
                "'pulse'/'pipewire' PortAudio device with PULSE_SINK set.")
            if LINUX_SOURCE_NAME not in _pactl_short_list("sources"):
                status.notes.append(f"Remapped source '{LINUX_SOURCE_NAME}' missing; "
                                    "apps can still record from the sink's .monitor.")
    return status


def _pactl_short_list(kind: Literal["sinks", "sources"]) -> set[str]:
    pactl = shutil.which("pactl")
    if not pactl:
        return set()
    try:
        out = subprocess.run([pactl, "list", "short", kind], capture_output=True,
                             text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {line.split("\t")[1] for line in out.splitlines() if line.count("\t") >= 1}


def linux_audio_server() -> str | None:
    pactl = shutil.which("pactl")
    if not pactl:
        return None
    try:
        out = subprocess.run([pactl, "info"], capture_output=True, text=True,
                             timeout=5, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Server Name:\s*(.+)", out)
    return m.group(1).strip() if m else None


def create_linux_virtual_mic() -> tuple[bool, str]:
    """Create a null sink + remapped source that apps see as a microphone.

    Lasts until the audio server restarts. Works on PulseAudio and on
    PipeWire via pipewire-pulse.
    """
    pactl = shutil.which("pactl")
    if not pactl:
        return False, "pactl not found; install pulseaudio-utils (or pipewire-pulse)."
    cmds = [
        [pactl, "load-module", "module-null-sink", f"sink_name={LINUX_SINK_NAME}",
         "sink_properties=device.description=RVAU_Virtual_Mic_Sink",
         "rate=48000", "channels=2"],
        [pactl, "load-module", "module-remap-source", f"master={LINUX_SINK_NAME}.monitor",
         f"source_name={LINUX_SOURCE_NAME}",
         "source_properties=device.description=RVAU_Virtual_Mic"],
    ]
    for cmd in cmds:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return False, res.stderr.strip() or f"{' '.join(cmd)} failed"
    return True, (f"Created sink '{LINUX_SINK_NAME}' and mic '{LINUX_SOURCE_NAME}'. "
                  "Select 'RVAU_Virtual_Mic' as the microphone in other apps.")


def probe_duplex_latency(input_device: int | None = None, output_device: int | None = None,
                         sample_rate: int = 48_000, block_frames: int = 480,
                         duration_s: float = 1.5) -> LatencyProbeResult:
    """Open a pass-through duplex stream and report PortAudio's latencies.

    Output is silent (zeros) so nothing is played; this only measures what
    the driver stack adds before any model inference.
    """
    result = LatencyProbeResult(ok=False, sample_rate=sample_rate, block_frames=block_frames)
    try:
        sd = _sd()
    except Exception as exc:
        result.error = f"sounddevice unavailable: {exc}"
        return result

    counters = {"callbacks": 0, "xruns": 0}

    def callback(indata: Any, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        counters["callbacks"] += 1
        if status.input_overflow or status.output_underflow:
            counters["xruns"] += 1
        outdata.fill(0)

    extra: Any = None
    if platform.system() == "Windows":
        try:
            extra = sd.WasapiSettings(exclusive=False)
        except Exception:
            extra = None
    try:
        with sd.Stream(device=(input_device, output_device), samplerate=sample_rate,
                       blocksize=block_frames, channels=1, dtype="float32",
                       latency="low", callback=callback, extra_settings=extra) as stream:
            sd.sleep(int(duration_s * 1000))
            in_lat, out_lat = stream.latency
    except Exception as first_exc:
        if extra is None:
            result.error = str(first_exc)
            return result
        try:  # Retry without WASAPI settings (e.g. MME default devices).
            with sd.Stream(device=(input_device, output_device), samplerate=sample_rate,
                           blocksize=block_frames, channels=1, dtype="float32",
                           latency="low", callback=callback) as stream:
                sd.sleep(int(duration_s * 1000))
                in_lat, out_lat = stream.latency
        except Exception as exc:
            result.error = str(exc)
            return result
    result.ok = True
    result.input_latency_ms = round(float(in_lat) * 1000, 1)
    result.output_latency_ms = round(float(out_lat) * 1000, 1)
    result.callbacks = counters["callbacks"]
    result.xruns = counters["xruns"]
    return result
