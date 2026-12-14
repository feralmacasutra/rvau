"""Accelerator detection: NVIDIA CUDA -> Apple MPS -> ONNX Runtime CPU.

Two layers:
* ``probe_nvidia_smi`` uses only the standard library, so ``setup_env.py`` can
  choose the right PyTorch wheel *before* torch is installed.
* ``detect_accelerator`` imports torch / onnxruntime and returns the runtime
  decision (device string, precision) every engine in RVAU must use.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Literal

Backend = Literal["cuda", "mps", "cpu"]
Precision = Literal["fp16", "fp32"]

# GTX 16xx (Turing without tensor cores) and Pascal produce NaNs / garbage in
# RVC and HuBERT under fp16. Force fp32 for them.
_FP16_BLOCKLIST = re.compile(r"GTX\s*16\d\d|P40|P100|GTX\s*10\d\d|MX\d{3}", re.IGNORECASE)

MIN_VRAM_GB_TRAINING = 6.0
MIN_VRAM_GB_REALTIME = 4.0


@dataclass(frozen=True)
class NvidiaSmiGpu:
    index: int
    name: str
    driver_version: str
    memory_total_mb: int
    memory_free_mb: int
    compute_cap: tuple[int, int] | None


@dataclass(frozen=True)
class NvidiaSmiInfo:
    gpus: tuple[NvidiaSmiGpu, ...]
    cuda_driver_api: str | None  # highest CUDA version the driver supports

    @property
    def driver_major(self) -> int | None:
        if not self.gpus:
            return None
        try:
            return int(self.gpus[0].driver_version.split(".")[0])
        except ValueError:
            return None


@dataclass
class AcceleratorInfo:
    backend: Backend
    torch_device: str
    device_name: str
    precision: Precision
    torch_version: str | None = None
    torch_cuda_build: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    compute_capability: tuple[int, int] | None = None
    onnx_providers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def use_fp16(self) -> bool:
        return self.precision == "fp16"

    @property
    def can_train_rvc(self) -> bool:
        if self.backend == "cuda":
            return (self.vram_total_gb or 0.0) >= MIN_VRAM_GB_TRAINING
        # MPS training works but is slow; CPU training is impractical.
        return self.backend == "mps"


def parse_nvidia_smi_csv(csv_text: str) -> list[NvidiaSmiGpu]:
    """Parse ``nvidia-smi --query-gpu=index,name,driver_version,memory.total,
    memory.free,compute_cap --format=csv,noheader,nounits`` output."""
    gpus: list[NvidiaSmiGpu] = []
    for line in csv_text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        cap: tuple[int, int] | None = None
        if len(parts) >= 6 and re.fullmatch(r"\d+\.\d+", parts[5]):
            major, minor = parts[5].split(".")
            cap = (int(major), int(minor))
        try:
            gpus.append(NvidiaSmiGpu(
                index=int(parts[0]),
                name=parts[1],
                driver_version=parts[2],
                memory_total_mb=int(float(parts[3])),
                memory_free_mb=int(float(parts[4])),
                compute_cap=cap,
            ))
        except ValueError:
            continue
    return gpus


def parse_cuda_driver_api(smi_banner: str) -> str | None:
    m = re.search(r"CUDA Version:\s*([\d.]+)", smi_banner)
    return m.group(1) if m else None


def _nvidia_smi_path() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if platform.system() == "Windows":
        # Older drivers install it here and don't add it to PATH.
        candidate = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
        if os.path.isfile(candidate):
            return candidate
    return None


def probe_nvidia_smi(timeout_s: float = 10.0) -> NvidiaSmiInfo | None:
    """Stdlib-only NVIDIA probe. Returns None if no NVIDIA driver is present."""
    exe = _nvidia_smi_path()
    if exe is None:
        return None
    query = "index,name,driver_version,memory.total,memory.free,compute_cap"
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
        if out.returncode != 0:
            # Very old drivers lack compute_cap; retry without it.
            out = subprocess.run(
                [exe, f"--query-gpu={query.rsplit(',', 1)[0]}",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        banner = subprocess.run(
            [exe], capture_output=True, text=True, timeout=timeout_s, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    gpus = parse_nvidia_smi_csv(out.stdout)
    if not gpus:
        return None
    return NvidiaSmiInfo(gpus=tuple(gpus), cuda_driver_api=parse_cuda_driver_api(banner))


def choose_precision(device_name: str, compute_cap: tuple[int, int] | None) -> Precision:
    if _FP16_BLOCKLIST.search(device_name):
        return "fp32"
    if compute_cap is not None and compute_cap < (7, 0):
        return "fp32"
    return "fp16"


def _onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    try:
        return list(ort.get_available_providers())
    except Exception:
        return []


def detect_accelerator(prefer: Backend | None = None) -> AcceleratorInfo:
    """Return the accelerator RVAU should use at runtime.

    ``prefer`` forces a backend (e.g. "cpu" for debugging); it falls back
    to CPU with a warning if the requested backend is unavailable.
    """
    providers = _onnx_providers()
    warnings: list[str] = []
    try:
        import torch
    except ImportError:
        return AcceleratorInfo(
            backend="cpu", torch_device="cpu", device_name=platform.processor() or "CPU",
            precision="fp32", onnx_providers=providers,
            warnings=["PyTorch is not installed; run setup_env.py."],
        )

    torch_version = str(torch.__version__)
    cuda_build = getattr(torch.version, "cuda", None)

    want_cuda = prefer in (None, "cuda")
    if want_cuda and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        cap = (int(props.major), int(props.minor))
        free_b, total_b = torch.cuda.mem_get_info(idx)
        name = str(props.name)
        precision = choose_precision(name, cap)
        if precision == "fp32":
            warnings.append(f"{name}: fp16 is unreliable on this GPU; using fp32.")
        total_gb = total_b / 1024**3
        if total_gb < MIN_VRAM_GB_REALTIME:
            warnings.append(f"Only {total_gb:.1f} GB VRAM; real-time conversion may stutter.")
        elif total_gb < MIN_VRAM_GB_TRAINING:
            warnings.append(f"{total_gb:.1f} GB VRAM: RVC training needs >= "
                            f"{MIN_VRAM_GB_TRAINING:.0f} GB; use zero-shot profiles.")
        if "CUDAExecutionProvider" not in providers and providers:
            warnings.append("onnxruntime has no CUDA provider; UVR/MDX separation "
                            "will run on CPU. Install onnxruntime-gpu.")
        return AcceleratorInfo(
            backend="cuda", torch_device=f"cuda:{idx}", device_name=name,
            precision=precision, torch_version=torch_version, torch_cuda_build=cuda_build,
            vram_total_gb=round(total_gb, 2), vram_free_gb=round(free_b / 1024**3, 2),
            compute_capability=cap, onnx_providers=providers, warnings=warnings,
        )
    if prefer == "cuda":
        warnings.append("CUDA requested but torch.cuda.is_available() is False.")
        if cuda_build is None:
            warnings.append("Installed torch is a CPU build; rerun setup_env.py "
                            "--accelerator cuda.")

    mps = getattr(torch.backends, "mps", None)
    if prefer in (None, "mps") and mps is not None and mps.is_available():
        return AcceleratorInfo(
            backend="mps", torch_device="mps",
            device_name=f"Apple {platform.machine()} GPU (Metal)",
            # MPS fp16 is fine for inference; HuBERT layer-norm is kept fp32
            # by the engines that need it.
            precision="fp16", torch_version=torch_version,
            onnx_providers=providers, warnings=warnings,
        )

    warnings.append("No GPU backend available: inference runs on CPU via "
                    "ONNX Runtime; expect higher latency and no RVC training.")
    return AcceleratorInfo(
        backend="cpu", torch_device="cpu",
        device_name=platform.processor() or platform.machine() or "CPU",
        precision="fp32", torch_version=torch_version, torch_cuda_build=cuda_build,
        onnx_providers=providers, warnings=warnings,
    )
