"""RVAU environment doctor.

    python -m rvau.system.doctor                 # full report
    python -m rvau.system.doctor --json          # machine-readable (used by the UI)
    python -m rvau.system.doctor --latency-test  # also open a duplex stream
    python -m rvau.system.doctor --create-linux-mic

Exit code 0 = ready, 1 = blocking problem, 2 = ready with warnings.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from rvau.config import AppPaths
from rvau.system import audio_devices, ffmpeg, hardware


class Level(str, Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class CheckResult:
    name: str
    level: Level
    summary: str
    fix: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


# (import name, distribution name, required?)
PACKAGES: tuple[tuple[str, str, bool], ...] = (
    ("torch", "torch", True),
    ("torchaudio", "torchaudio", True),
    ("numpy", "numpy", True),
    ("scipy", "scipy", True),
    ("librosa", "librosa", True),
    ("soundfile", "soundfile", True),
    ("soxr", "soxr", True),
    ("pyloudnorm", "pyloudnorm", True),
    ("ffmpeg", "ffmpeg-python", True),
    ("sounddevice", "sounddevice", True),
    ("faiss", "faiss-cpu", True),
    ("onnxruntime", "onnxruntime", True),
    ("audio_separator.separator", "audio-separator", True),  # submodule pulls torch/ORT
    ("silero_vad", "silero-vad", True),
    ("pyannote.audio", "pyannote.audio", True),
    ("torchcodec", "torchcodec", True),
    ("transformers", "transformers", True),
    ("faster_whisper", "faster-whisper", True),
    ("httpx", "httpx", True),
    ("pynput", "pynput", True),
    ("fastapi", "fastapi", True),
    ("uvicorn", "uvicorn", True),
    ("PySide6", "PySide6", True),
    ("psutil", "psutil", False),
)

MIN_PY = (3, 11)
MAX_TESTED_PY = (3, 13)
MIN_FREE_DISK_GB = 20.0


def _dist_version(dist: str) -> str | None:
    for candidate in (dist, "onnxruntime-gpu" if dist == "onnxruntime" else dist):
        try:
            return md.version(candidate)
        except md.PackageNotFoundError:
            continue
    return None


def check_python() -> CheckResult:
    v = sys.version_info[:3]
    vs = ".".join(map(str, v))
    if v[:2] < MIN_PY:
        return CheckResult("Python", Level.FAIL, f"{vs} is too old",
                           fix="Install Python 3.12 from python.org (64-bit).")
    if v[:2] > MAX_TESTED_PY:
        return CheckResult("Python", Level.WARN, f"{vs} is newer than tested",
                           fix="Python 3.12 is recommended; some voice libraries lag new releases.")
    if platform.architecture()[0] != "64bit":
        return CheckResult("Python", Level.FAIL, f"{vs} is 32-bit",
                           fix="Install the 64-bit build of Python.")
    in_venv = sys.prefix != sys.base_prefix
    return CheckResult("Python", Level.OK if in_venv else Level.WARN,
                       f"{vs} ({'venv' if in_venv else 'system interpreter'})",
                       fix=None if in_venv else "Run inside the .venv created by setup_env.py.",
                       details={"executable": sys.executable})


def check_packages() -> CheckResult:
    missing: list[str] = []
    broken: dict[str, str] = {}
    versions: dict[str, str | None] = {}
    for mod, dist, required in PACKAGES:
        versions[dist] = _dist_version(dist)
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            if versions[dist] is None:
                if required:
                    missing.append(dist)
            else:
                broken[dist] = str(exc).splitlines()[0][:160]
        except Exception as exc:
            broken[dist] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    if missing or broken:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(missing)}")
        if broken:
            parts.append("fail to import: " + "; ".join(f"{d} ({e})" for d, e in broken.items()))
        fix = "Run: python setup_env.py"
        if "torchcodec" in broken:
            fix = ("torchcodec needs FFmpeg 4-8 *shared* libraries. Click 'Install FFmpeg' "
                   "on the System page, then close and reopen RVAU.")
        return CheckResult("Python packages", Level.FAIL, "; ".join(parts), fix=fix,
                           details={"versions": versions, "errors": broken})
    return CheckResult("Python packages", Level.OK, f"{len(PACKAGES)} packages import cleanly",
                       details={"versions": versions})


def check_accelerator() -> CheckResult:
    acc = hardware.detect_accelerator()
    smi = hardware.probe_nvidia_smi()
    details = asdict(acc)
    if smi is not None:
        details["nvidia_driver"] = smi.gpus[0].driver_version
        details["driver_cuda_api"] = smi.cuda_driver_api
    if acc.backend == "cuda":
        summary = (f"CUDA · {acc.device_name} · {acc.vram_total_gb} GB · {acc.precision} · "
                   f"torch {acc.torch_version}")
        level = Level.WARN if acc.warnings else Level.OK
        return CheckResult("Accelerator", level, summary,
                           fix="; ".join(acc.warnings) or None, details=details)
    if smi is not None:
        # NVIDIA hardware is present but torch can't use it: the classic
        # "CPU wheel installed by plain pip install torch" mistake.
        return CheckResult(
            "Accelerator", Level.FAIL,
            f"NVIDIA {smi.gpus[0].name} found but PyTorch cannot use CUDA "
            f"(torch {acc.torch_version}, CUDA build {acc.torch_cuda_build})",
            fix="python setup_env.py --accelerator cuda --reinstall-torch", details=details)
    if acc.backend == "mps":
        return CheckResult("Accelerator", Level.OK, f"MPS · {acc.device_name} · {acc.precision}",
                           details=details)
    return CheckResult("Accelerator", Level.WARN, f"CPU only · {acc.device_name}",
                       fix="; ".join(acc.warnings), details=details)


def check_ffmpeg() -> CheckResult:
    info = ffmpeg.detect_ffmpeg()
    details = asdict(info)
    if info.ffmpeg_path is None or info.ffprobe_path is None:
        return CheckResult("FFmpeg", Level.FAIL, "ffmpeg/ffprobe not on PATH",
                           fix=ffmpeg.install_hint(), details=details)
    if not info.ok:
        problems = []
        if (info.major_version or 0) < ffmpeg.MIN_MAJOR_VERSION:
            problems.append(f"version {info.version} < {ffmpeg.MIN_MAJOR_VERSION}")
        if info.missing_decoders:
            problems.append(f"missing decoders {info.missing_decoders}")
        if info.missing_demuxers:
            problems.append(f"missing demuxers {info.missing_demuxers}")
        return CheckResult("FFmpeg", Level.FAIL, "; ".join(problems),
                           fix=ffmpeg.install_hint(), details=details)
    if not info.shared_libs_found:
        return CheckResult("FFmpeg", Level.WARN,
                           f"{info.version} (CLI ok, shared libraries not found)",
                           fix=ffmpeg.install_hint(), details=details)
    return CheckResult("FFmpeg", Level.OK, f"{info.version} · shared libs in {info.shared_libs_dir}",
                       details=details)


def check_virtual_cable() -> CheckResult:
    st = audio_devices.detect_virtual_cable()
    details: dict[str, Any] = {
        "driver": st.driver,
        "playback_device": asdict(st.playback_device) if st.playback_device else None,
        "capture_device": asdict(st.capture_device) if st.capture_device else None,
        "notes": st.notes,
    }
    if not st.found:
        return CheckResult("Virtual mic", Level.WARN,
                           f"No virtual audio driver found ({st.platform})",
                           fix=st.install_hint + (" " + " ".join(st.notes) if st.notes else ""),
                           details=details)
    name = st.playback_device.name if st.playback_device else st.driver
    api = f" [{st.playback_device.host_api}]" if st.playback_device else ""
    summary = f"{st.driver}: RVAU → '{name}'{api}"
    if st.capture_device:
        summary += f", apps record from '{st.capture_device.name}'"
    return CheckResult("Virtual mic", Level.WARN if st.notes else Level.OK, summary,
                       fix=" ".join(st.notes) or None, details=details)


def check_host_api() -> CheckResult:
    try:
        devices = audio_devices.list_devices()
    except Exception as exc:
        return CheckResult("Audio host API", Level.FAIL, f"PortAudio failed: {exc}",
                           fix="Reinstall sounddevice; on Linux install libportaudio2.")
    apis = sorted({d.host_api for d in devices})
    want = audio_devices.preferred_host_api()
    ins = sum(d.is_input for d in devices)
    outs = sum(d.is_output for d in devices)
    details = {"host_apis": apis, "inputs": ins, "outputs": outs}
    if ins == 0:
        return CheckResult("Audio host API", Level.WARN, "No input (microphone) devices found",
                           fix="Plug in a mic and allow microphone access in Windows Privacy "
                               "settings for desktop apps.", details=details)
    if want and want not in apis:
        return CheckResult("Audio host API", Level.WARN, f"{want} unavailable; found {apis}",
                           details=details)
    return CheckResult("Audio host API", Level.OK,
                       f"{want or ', '.join(apis)} · {ins} inputs · {outs} outputs", details=details)


def check_latency() -> CheckResult:
    res = audio_devices.probe_duplex_latency()
    if not res.ok:
        return CheckResult("Driver latency", Level.WARN, f"Could not open duplex stream: {res.error}")
    rt = res.round_trip_ms or 0.0
    lvl = Level.OK if rt <= 60 and res.xruns == 0 else Level.WARN
    return CheckResult(
        "Driver latency", lvl,
        f"in {res.input_latency_ms} ms + out {res.output_latency_ms} ms = {rt:.1f} ms "
        f"before inference; {res.xruns} xruns / {res.callbacks} callbacks",
        fix=None if lvl is Level.OK else
        "Use WASAPI devices, set them to 48 kHz, and disable audio 'enhancements'.",
        details=asdict(res))


def check_disk(paths: AppPaths) -> CheckResult:
    usage = shutil.disk_usage(paths.root)
    free_gb = usage.free / 1024**3
    lvl = Level.OK if free_gb >= MIN_FREE_DISK_GB else Level.WARN
    return CheckResult("Disk space", lvl, f"{free_gb:.1f} GB free at {paths.root}",
                       fix=None if lvl is Level.OK else
                       f"Models + datasets need ~{MIN_FREE_DISK_GB:.0f} GB.")


def check_tools() -> CheckResult:
    git = shutil.which("git")
    if git is None:
        return CheckResult("git", Level.OK,
                           "not installed (optional: voice engines are downloaded as zips)")
    return CheckResult("git", Level.OK, git)


def check_hf_token() -> CheckResult:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return CheckResult("Hugging Face token", Level.OK, "set")
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        return CheckResult("Hugging Face token", Level.OK, f"found in {token_file}")
    return CheckResult(
        "Hugging Face token", Level.WARN, "not set (needed for speaker diarisation)",
        fix="Accept the terms at huggingface.co/pyannote/speaker-diarization-community-1, "
            "then run: hf auth login")


def check_engines() -> CheckResult:
    try:
        from rvau.engine.engines import EngineManager

        status = EngineManager().status()
    except Exception as exc:
        return CheckResult("Voice engines", Level.WARN, f"could not check: {exc}")
    missing = [s.name for s in status if not s.installed]
    if missing:
        return CheckResult("Voice engines", Level.WARN, f"not installed: {', '.join(missing)}",
                           fix="Click 'Install voice engines' on the System page "
                               "(or run: python -m rvau.engine.engines install all).",
                           details={"engines": [s.name for s in status if s.installed]})
    return CheckResult("Voice engines", Level.OK, "Applio RVC, Seed-VC, GPT-SoVITS installed")


TORCH_SERIES = ("2.11", "2.11", "0.26")   # torch, torchaudio, torchvision


def check_torch_stack() -> CheckResult:
    """Version match from metadata only: importing a torchvision built for another
    torch pops up a blocking "Entry Point Not Found" dialog on Windows."""
    names = ("torch", "torchaudio", "torchvision")
    found = {n: _dist_version(n) for n in names}
    bad = [f"{n} {v}" for (n, v), want in zip(found.items(), TORCH_SERIES, strict=True)
           if v is not None and not v.startswith(want)]
    summary = " · ".join(f"{n} {v}" for n, v in found.items() if v)
    if found["torch"] is None:
        return CheckResult("PyTorch versions", Level.FAIL, "torch not installed",
                           fix="python setup_env.py")
    if bad:
        idx = "cu128" if "+cu" in (found["torch"] or "") else "cpu"
        return CheckResult(
            "PyTorch versions", Level.FAIL, "mismatched: " + ", ".join(bad),
            fix=(f'python -m pip install --force-reinstall --no-deps "torch==2.11.*" '
                 f'"torchaudio==2.11.*" "torchvision==0.26.*" '
                 f"--index-url https://download.pytorch.org/whl/{idx}"))
    return CheckResult("PyTorch versions", Level.OK, summary)


def run_all(latency_test: bool = False) -> list[CheckResult]:
    paths = AppPaths.default()
    checks = [check_python(), check_torch_stack(), check_packages(), check_accelerator(),
              check_ffmpeg(), check_host_api(), check_virtual_cable(), check_tools(), check_hf_token(),
              check_engines(), check_disk(paths)]
    if latency_test:
        checks.append(check_latency())
    return checks


_COLORS = {Level.OK: "\033[32m", Level.WARN: "\033[33m", Level.FAIL: "\033[31m"}
_ICONS = {Level.OK: "OK  ", Level.WARN: "WARN", Level.FAIL: "FAIL"}


def _enable_ansi() -> bool:
    if not sys.stdout.isatty():
        return False
    if os.name == "nt":
        os.system("")
    return True


def print_report(results: list[CheckResult]) -> None:
    color = _enable_ansi()
    reset = "\033[0m" if color else ""
    print(f"\nRVAU environment check · {platform.system()} {platform.release()} "
          f"· {platform.machine()}\n")
    width = max(len(r.name) for r in results)
    for r in results:
        tag = f"{_COLORS[r.level] if color else ''}[{_ICONS[r.level]}]{reset}"
        print(f"  {tag} {r.name.ljust(width)}  {r.summary}")
        if r.fix and r.level is not Level.OK:
            print(f"         {' ' * width}  → {r.fix}")
    fails = sum(r.level is Level.FAIL for r in results)
    warns = sum(r.level is Level.WARN for r in results)
    print(f"\n  {fails} blocking, {warns} warnings.\n")


def exit_code(results: list[CheckResult]) -> int:
    if any(r.level is Level.FAIL for r in results):
        return 1
    if any(r.level is Level.WARN for r in results):
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-doctor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ap.add_argument("--latency-test", action="store_true",
                    help="open the default mic/speakers briefly to measure driver latency")
    ap.add_argument("--create-linux-mic", action="store_true",
                    help="create the RVAU PipeWire/PulseAudio virtual mic, then exit")
    args = ap.parse_args(argv)

    if args.create_linux_mic:
        if platform.system() != "Linux":
            print("--create-linux-mic only applies to Linux.")
            return 1
        ok, msg = audio_devices.create_linux_virtual_mic()
        print(msg)
        return 0 if ok else 1

    results = run_all(latency_test=args.latency_test)
    if args.json:
        print(json.dumps([{**asdict(r), "level": r.level.value} for r in results],
                         indent=2, default=str))
    else:
        print_report(results)
    return exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
