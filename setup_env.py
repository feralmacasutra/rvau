#!/usr/bin/env python3
"""RVAU one-shot environment setup (standard library only).

    python setup_env.py                       # auto-detect GPU, create .venv, install, check
    python setup_env.py --accelerator cpu     # force CPU build
    python setup_env.py --reinstall-torch     # fix a CPU-only torch on an NVIDIA machine
    python setup_env.py --dry-run             # print the plan, change nothing

Order matters: PyTorch is installed first from the correct wheel index
(a plain `pip install torch` on Windows silently gives a CPU-only build),
then the matching ONNX Runtime, then requirements.txt, then the doctor.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import subprocess
import sys
import time
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Stdlib-only module; safe to import before anything is installed.
from rvau.system.hardware import probe_nvidia_smi  # noqa: E402

TORCH_INDEX = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cpu": "https://download.pytorch.org/whl/cpu",
}
# cu128 needs driver >= 570 (Windows 572.x). Older drivers get cu126 (>= 560).
CU128_MIN_DRIVER = 570
CU126_MIN_DRIVER = 560
SUPPORTED_PY = ((3, 11), (3, 13))


def log(msg: str) -> None:
    print(f"[rvau-setup] {msg}", flush=True)


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def run(cmd: list[str], dry: bool) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    log(f"$ {printable}")
    if dry:
        return
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        # Windows: antivirus or the search indexer briefly locks freshly written
        # DLLs ("[WinError 5] Access is denied"). One retry clears most of these.
        log(f"Command failed with exit code {res.returncode}; retrying once in 10 s...")
        time.sleep(10)
        res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        log(f"Command failed with exit code {res.returncode}.")
        raise SystemExit(res.returncode)


def dist_installed(vpy: Path, name: str) -> bool:
    """Is distribution ``name`` installed in the venv? (metadata only, no import)"""
    code = ("import importlib.metadata as m, sys\n"
            f"try:\n    m.version({name!r})\nexcept m.PackageNotFoundError:\n    sys.exit(1)\n")
    return subprocess.run([str(vpy), "-c", code], check=False).returncode == 0


def choose_accelerator(requested: str) -> tuple[str, str | None]:
    """Return (accelerator, torch index key or None for default PyPI)."""
    system = platform.system()
    if system == "Darwin":
        if requested == "cuda":
            log("CUDA is not available on macOS; using MPS/CPU build.")
        return ("mps" if platform.machine() == "arm64" else "cpu"), None

    if requested == "cpu":
        return "cpu", "cpu"

    smi = probe_nvidia_smi()
    if smi is None:
        if requested == "cuda":
            log("ERROR: --accelerator cuda but no NVIDIA driver found (nvidia-smi missing).")
            log("Install the latest Game Ready / Studio driver from nvidia.com and retry.")
            raise SystemExit(1)
        log("No NVIDIA GPU detected; installing CPU build.")
        return "cpu", "cpu"

    gpu = smi.gpus[0]
    log(f"NVIDIA GPU: {gpu.name} · {gpu.memory_total_mb / 1024:.1f} GB · driver "
        f"{gpu.driver_version} · driver CUDA API {smi.cuda_driver_api}")
    drv = smi.driver_major or 0
    if drv >= CU128_MIN_DRIVER:
        return "cuda", "cu128"
    if drv >= CU126_MIN_DRIVER:
        log("Driver is older than 570; using CUDA 12.6 wheels. RTX 50-series needs a newer driver.")
        return "cuda", "cu126"
    log(f"ERROR: NVIDIA driver {gpu.driver_version} is too old for current PyTorch "
        f"(need >= {CU126_MIN_DRIVER}). Update the driver, or rerun with --accelerator cpu.")
    raise SystemExit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venv", default=str(ROOT / ".venv"), help="virtualenv directory")
    ap.add_argument("--accelerator", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--reinstall-torch", action="store_true",
                    help="force-reinstall torch/torchaudio (fixes CPU-only installs)")
    ap.add_argument("--dev", action="store_true", help="also install pytest/mypy/ruff")
    ap.add_argument("--skip-doctor", action="store_true")
    ap.add_argument("--installer", action="store_true",
                    help="non-interactive mode used by RVAU-Setup.exe: doctor problems "
                         "are reported but do not fail the install")
    ap.add_argument("--no-ffmpeg", action="store_true",
                    help="Windows: do not download the app-local FFmpeg shared build")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    py = sys.version_info[:2]
    if not (SUPPORTED_PY[0] <= py <= SUPPORTED_PY[1]):
        log(f"ERROR: Python {py[0]}.{py[1]} found; RVAU needs 3.11-3.13 (3.12 recommended).")
        if os.name == "nt":
            log("Install it with: winget install Python.Python.3.12   then: py -3.12 setup_env.py")
        return 1
    if platform.architecture()[0] != "64bit":
        log("ERROR: 64-bit Python is required.")
        return 1

    accel, index_key = choose_accelerator(args.accelerator)
    log(f"Accelerator: {accel} (torch wheels: {index_key or 'PyPI default'})")

    venv_dir = Path(args.venv).resolve()
    vpy = venv_python(venv_dir)
    if not vpy.exists():
        log(f"Creating virtualenv at {venv_dir}")
        if not args.dry_run:
            venv.EnvBuilder(with_pip=True, upgrade_deps=False).create(venv_dir)
    pip = [str(vpy), "-m", "pip"]
    run(pip + ["install", "--upgrade", "pip", "setuptools", "wheel"], args.dry_run)

    # 1) PyTorch from the right index.
    torch_req = ROOT / ("requirements-cuda.txt" if accel == "cuda" else "requirements-cpu.txt")
    torch_cmd = pip + ["install", "-r", str(torch_req)]
    if index_key is not None:
        torch_cmd += ["--index-url", TORCH_INDEX[index_key]]
    if args.reinstall_torch:
        torch_cmd.append("--force-reinstall")
    run(torch_cmd, args.dry_run)

    # 2) ONNX Runtime + UVR separator with the matching provider. These two
    #    ORT wheels conflict, so remove the wrong one first.
    if accel == "cuda":
        cpu_ort = not args.dry_run and dist_installed(vpy, "onnxruntime")
        if cpu_ort:
            # Both wheels write the same onnxruntime/ folder: removing the CPU one
            # deletes files the GPU one needs, so the GPU one is reinstalled below.
            run(pip + ["uninstall", "-y", "onnxruntime"], args.dry_run)
        run(pip + ["install", "onnxruntime-gpu>=1.20,<2", "audio-separator[gpu]>=0.40,<1"],
            args.dry_run)
        if cpu_ort:
            run(pip + ["install", "--force-reinstall", "--no-deps", "onnxruntime-gpu>=1.20,<2"],
                args.dry_run)
    else:
        run(pip + ["uninstall", "-y", "onnxruntime-gpu"], args.dry_run)
        run(pip + ["install", "onnxruntime>=1.20,<2", "audio-separator[cpu]>=0.40,<1"],
            args.dry_run)

    # 3) Everything else. torch is already satisfied so pip will not replace it.
    req = ROOT / ("requirements-dev.txt" if args.dev else "requirements.txt")
    run(pip + ["install", "-r", str(req)], args.dry_run)
    # Without its CPU onnxruntime dependency (see requirements.txt).
    run(pip + ["install", "--no-deps", "faster-whisper>=1.1,<2"], args.dry_run)

    # 4) Guard: a dependency may have pulled torch/torchvision from PyPI (CPU build,
    #    or a torchvision compiled for another torch -> "Entry Point Not Found").
    #    Run in a child process so a broken DLL cannot take setup down with it.
    want_cuda = "1" if accel == "cuda" else "0"
    # Versions are read from package metadata (no import): importing a mismatched
    # torchvision on Windows pops up a blocking "Entry Point Not Found" dialog.
    check = [str(vpy), "-c",
             "import sys, importlib.metadata as md\n"
             "def v(n):\n"
             "    try:\n"
             "        return md.version(n)\n"
             "    except md.PackageNotFoundError:\n"
             "        return None\n"
             "t, a, tv = v('torch'), v('torchaudio'), v('torchvision')\n"
             "ok = bool(t and t.startswith('2.11') and a and a.startswith('2.11'))\n"
             f"ok = ok and (not {want_cuda} or '+cu' in t)\n"
             "ok = ok and (tv is None or tv.startswith('0.26'))\n"
             "sys.exit(0 if ok else 4)\n"]
    log("$ verifying the PyTorch stack (torch / torchaudio / torchvision)")
    if not args.dry_run and subprocess.run(check, check=False).returncode != 0:
        log("PyTorch packages do not match; reinstalling them from the PyTorch index.")
        fix = pip + ["install", "-r", str(torch_req), "--force-reinstall", "--no-deps"]
        if index_key is not None or accel == "cuda":
            fix += ["--index-url", TORCH_INDEX[index_key or "cu128"]]
        run(fix, args.dry_run)

    # 5) ORT guard: CPU `onnxruntime` (same import name) must not shadow
    #    onnxruntime-gpu, and an interrupted install can leave the GPU build
    #    half-overwritten. Check it loads with CUDA; otherwise reinstall it.
    if accel == "cuda" and not args.dry_run:
        probe_ort = [str(vpy), "-c", "import onnxruntime as o, sys; "
                     "sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 3)"]
        if dist_installed(vpy, "onnxruntime"):
            run(pip + ["uninstall", "-y", "onnxruntime"], args.dry_run)
            ort_ok = False
        else:
            ort_ok = subprocess.run(probe_ort, check=False, capture_output=True).returncode == 0
        if not ort_ok:
            log("Repairing onnxruntime-gpu.")
            run(pip + ["install", "--force-reinstall", "--no-deps", "onnxruntime-gpu>=1.20,<2"],
                args.dry_run)

    for d in ("data/voices", "data/soundboard", "models", "third_party", "logs"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    # 6) Windows: FFmpeg *shared* build next to the app (no winget, no PATH edits).
    #    Always the app's own copy: a system FFmpeg may be a version torchcodec
    #    cannot load. fetch_ffmpeg_shared() is a no-op when it is already there.
    if os.name == "nt" and not args.no_ffmpeg and not args.dry_run:
        from rvau.system.fetch import fetch_ffmpeg_shared
        try:
            if fetch_ffmpeg_shared(ROOT) is None:
                log("WARNING: could not download FFmpeg. Use System > Install FFmpeg later.")
        except Exception as exc:  # noqa: BLE001 - report, keep going
            log(f"WARNING: could not download FFmpeg ({exc}). "
                "Use System > Install FFmpeg in the app later.")

    if args.skip_doctor or args.dry_run:
        log("Done.")
        return 0
    log("Running environment doctor...")
    rc = subprocess.run([str(vpy), "-m", "rvau.system.doctor"], cwd=ROOT, check=False).returncode
    if args.installer and rc != 0:
        log("Some checks need attention; open RVAU > System to see them. Install finished.")
        return 0
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
