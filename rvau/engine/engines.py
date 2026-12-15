"""Installer and locator for the upstream voice engines.

    python -m rvau.engine.engines status
    python -m rvau.engine.engines install all          # or: applio | seed-vc | gpt-sovits | xtts
    python -m rvau.engine.engines install gpt-sovits --dry-run

Why three different arrangements:

* **Applio (RVC v2)** pins the same stack as RVAU (torch 2.11, numpy 2,
  transformers 5), so it installs into RVAU's own venv. That lets the live
  voice changer (Phase 4) run RVC in-process with no IPC hop.
* **Seed-VC** needs numpy<2, so it gets its own venv and runs as a worker
  process (``rvau/engine/workers/seedvc_worker.py``).
* **GPT-SoVITS** needs numpy<2, transformers<5 and pydantic<=2.10, so it
  gets its own venv and runs its official streaming HTTP server (api_v2.py)
  on 127.0.0.1.

Upstream commits are recorded in ``third_party/engines.lock.json`` on first
install and re-used afterwards, so every later install is reproducible.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import venv
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rvau.config import AppPaths

GIT_URLS = {
    "applio": "https://github.com/IAHispano/Applio.git",
    "gpt-sovits": "https://github.com/RVC-Boss/GPT-SoVITS.git",
}
SEED_VC_PIP = "seed-vc==0.4.3"
# XTTS v2 (Coqui, maintained fork): zero-shot TTS in 17 languages incl. French,
# German, Spanish... Covers what GPT-SoVITS cannot (it only does en/zh/ja/ko/yue).
# Model licence: Coqui Public Model License (non-commercial use).
XTTS_PIP = "coqui-tts==0.28.*"
# coqui-tts imports these without declaring them (six: TTS/tts/utils/text/punctuation.py).
# transformers 5.24+ changed generate()'s cache handling and breaks XTTS's GPT
# ("'NoneType' object has no attribute 'get_seq_length'"); 5.23 tested OK.
XTTS_EXTRA_DEPS = ["six", "transformers==5.23.*"]
# seed-vc's dependencies (from its metadata), with resemblyzer handled apart:
# resemblyzer needs `webrtcvad`, which is source-only and needs a C++ compiler
# on Windows. `webrtcvad-wheels` ships the same module as prebuilt wheels.
SEED_VC_DEPS = [
    "numpy>=1.24,<2.0", "scipy>=1.10", "librosa>=0.10.2", "soundfile>=0.12.1", "pydub>=0.25.1",
    "huggingface-hub>=0.28.1", "einops>=0.7", "munch>=4.0.0", "transformers>=4.46,<5",
    "accelerate>=0.33", "hydra-core==1.3.2", "PyYAML>=6.0", "python-dotenv>=1.0.1",
    "jiwer==3.0.3", "argbind", "pyloudnorm", "importlib-resources", "julius", "ffmpy",
    "ipython", "rich", "matplotlib", "pystoi", "torch_stoi", "flatten-dict", "markdown2",
    "randomname", "protobuf", "tensorboard", "tqdm", "webrtcvad-wheels", "audioread>=3.0",
]
TORCH_PINS = ["torch==2.11.*", "torchaudio==2.11.*", "torchvision==0.26.*"]
TORCHCODEC_PIN = "torchcodec==0.11.*"
# Accept the Coqui model licence non-interactively (shown to the user in the
# app/README) and keep downloads inside the engine folder.
XTTS_ENV = {"COQUI_TOS_AGREED": "1"}
# Constraints for every engine install: keep the CUDA torch, and librosa 0.x
# (1.x removed APIs and the audioread backend the engines still use).
CONSTRAINTS = [*TORCH_PINS, TORCHCODEC_PIN, "librosa<1"]
GPT_SOVITS_HF_REPO = "XXXXRT/GPT-SoVITS-Pretrained"
# Package lines RVAU manages itself (accelerator-specific) and must not let an
# engine's requirements file overwrite.
_MANAGED_PREFIXES = ("torch==", "torchaudio==", "torch>", "torchaudio>", "torch ", "torchaudio ",
                     "onnxruntime", "nvidia-", "--no-binary")


# Windows has no wheels for pyopenjtalk / jieba_fast (they need MSVC + CMake).
# pyopenjtalk-plus ships win_amd64 wheels of the same `pyopenjtalk` module, and
# plain `jieba` (pure Python) stands in for jieba_fast through a tiny shim.
_WIN_SWAPS = {"pyopenjtalk": "pyopenjtalk-plus>=0.4.1", "jieba_fast": None}
JIEBA_FAST_SHIM = {
    "__init__.py": (
        '"""RVAU shim: jieba_fast API on top of pure-Python jieba (Windows)."""\n'
        "from jieba import *  # noqa: F401,F403\n"
        "from jieba import setLogLevel, Tokenizer, dt  # noqa: F401\n"
    ),
    "posseg.py": "from jieba.posseg import *  # noqa: F401,F403\n",
}


def _req_name(line: str) -> str:
    import re

    m = re.match(r"\s*([A-Za-z0-9_.\-]+)", line)
    return m.group(1).lower().replace("-", "_") if m else ""


def windows_wheel_requirements(lines: list[str]) -> list[str]:
    """Swap requirement lines that would need a C++ compiler on Windows."""
    out: list[str] = []
    for ln in lines:
        name = _req_name(ln)
        if name in _WIN_SWAPS:
            if _WIN_SWAPS[name]:
                out.append(str(_WIN_SWAPS[name]))
            continue
        out.append(ln)
    if not any(_req_name(ln) == "jieba" for ln in out):
        out.append("jieba")
    return out


def install_jieba_fast_shim(py: Path) -> Path:
    """Write the jieba_fast shim into the venv of interpreter ``py``."""
    site = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    pkg = Path(site) / "jieba_fast"
    if (pkg / "__init__.py").is_file() and "RVAU shim" not in \
            (pkg / "__init__.py").read_text(encoding="utf-8", errors="ignore"):
        return pkg  # a real jieba_fast is installed; leave it
    pkg.mkdir(parents=True, exist_ok=True)
    for fname, body in JIEBA_FAST_SHIM.items():
        (pkg / fname).write_text(body, encoding="utf-8")
    return pkg


@dataclass(frozen=True)
class EngineStatus:
    name: str
    installed: bool
    path: Path
    python: Path | None
    commit: str | None
    detail: str


class EngineError(RuntimeError):
    pass


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def torch_index_url() -> str | None:
    """Wheel index matching the torch build in RVAU's own venv."""
    if platform.system() == "Darwin":
        return None
    try:
        import torch
    except ImportError:
        return "https://download.pytorch.org/whl/cpu"
    cuda = getattr(torch.version, "cuda", None)
    if not cuda:
        return "https://download.pytorch.org/whl/cpu"
    tag = "cu" + cuda.replace(".", "")[:3]
    return f"https://download.pytorch.org/whl/{tag}"


def filter_requirements(text: str) -> str:
    """Drop accelerator-managed lines from an upstream requirements file."""
    keep = []
    for line in text.splitlines():
        stripped = line.strip().lower()
        if any(stripped.startswith(p) for p in _MANAGED_PREFIXES):
            keep.append(f"# managed by RVAU: {line.strip()}")
        else:
            keep.append(line)
    return "\n".join(keep) + "\n"


class EngineManager:
    def __init__(self, paths: AppPaths | None = None, dry_run: bool = False) -> None:
        self.paths = paths or AppPaths.default()
        self.root = self.paths.third_party
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.root / "engines.lock.json"
        self.dry_run = dry_run

    # ------------------------------------------------------------ locations
    @property
    def applio_dir(self) -> Path:
        return self.root / "Applio"

    @property
    def seedvc_dir(self) -> Path:
        return self.root / "seed-vc"

    @property
    def gptsovits_dir(self) -> Path:
        return self.root / "GPT-SoVITS"

    def seedvc_python(self) -> Path:
        return _venv_python(self.seedvc_dir / ".venv")

    @property
    def xtts_dir(self) -> Path:
        return self.root / "xtts"

    def xtts_python(self) -> Path:
        return _venv_python(self.xtts_dir / ".venv")

    def gptsovits_python(self) -> Path:
        return _venv_python(self.gptsovits_dir / ".venv")

    # ------------------------------------------------------------ lock file
    def _lock(self) -> dict[str, dict[str, str]]:
        if self.lock_path.is_file():
            return dict(json.loads(self.lock_path.read_text(encoding="utf-8")))
        return {}

    def _record(self, name: str, **info: str) -> None:
        if self.dry_run:
            return
        lock = self._lock()
        lock[name] = {**lock.get(name, {}), **info,
                      "installed_at": datetime.now(UTC).isoformat(timespec="seconds")}
        self.lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")

    # ------------------------------------------------------------ helpers
    def _run(self, cmd: list[str | Path], cwd: Path | None = None,
             env: dict[str, str] | None = None) -> None:
        printable = " ".join(str(c) for c in cmd)
        print(f"[engines] $ {printable}", flush=True)
        if self.dry_run:
            return
        res = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, check=False)
        if res.returncode != 0:
            raise EngineError(f"command failed ({res.returncode}): {printable}")

    def _git_checkout(self, name: str, dest: Path, ref: str | None) -> str | None:
        pinned = ref or self._lock().get(name, {}).get("commit")
        if shutil.which("git") is None:
            return self._zip_checkout(name, dest, pinned)
        if not dest.exists():
            self._run(["git", "clone", "--filter=blob:none", GIT_URLS[name], dest])
        elif (dest / ".git").exists():
            self._run(["git", "-C", dest, "fetch", "--quiet", "origin"])
        else:  # earlier git-free install: keep it
            return self._zip_checkout(name, dest, pinned)
        if pinned:
            self._run(["git", "-C", dest, "checkout", "--quiet", pinned])
        if self.dry_run:
            return pinned
        sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        return sha

    def _zip_checkout(self, name: str, dest: Path, ref: str | None) -> str | None:
        """git-free path (one-click installer): download the source zip from GitHub."""
        marker = dest / ".rvau-source"
        want = ref or "HEAD"
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == want:
            return ref
        url = GIT_URLS[name].removesuffix(".git") + f"/archive/{want}.zip"
        print(f"[engines] git not found; downloading {url}", flush=True)
        if self.dry_run:
            return ref
        from rvau.system.fetch import download

        archive = self.root / f"{name}-src.zip"
        download(url, archive, label=f"{name} source")
        staging = self.root / f".{name}-unpack"
        if staging.exists():
            shutil.rmtree(staging)
        self._unpack(archive, staging)
        archive.unlink(missing_ok=True)
        tops = [p for p in staging.iterdir() if p.is_dir()]
        if len(tops) != 1:
            raise EngineError(f"unexpected layout in the {name} source archive")
        dest.mkdir(parents=True, exist_ok=True)
        # Merge over an existing folder so its .venv / downloaded models survive.
        shutil.copytree(tops[0], dest, dirs_exist_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
        marker.write_text(want + "\n", encoding="utf-8")
        return ref

    def _make_venv(self, venv_dir: Path) -> Path:
        py = _venv_python(venv_dir)
        if not py.exists():
            print(f"[engines] creating venv {venv_dir}")
            if not self.dry_run:
                venv.EnvBuilder(with_pip=True).create(venv_dir)
        self._run([py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        return py

    def _install_torch(self, py: Path, extra: list[str] | None = None) -> None:
        cmd: list[str | Path] = [py, "-m", "pip", "install", *TORCH_PINS, *(extra or [])]
        idx = torch_index_url()
        if idx:
            cmd += ["--index-url", idx]
        self._run(cmd)

    # ------------------------------------------------------------ Applio
    def install_applio(self, ref: str | None = None) -> None:
        sha = self._git_checkout("applio", self.applio_dir, ref)
        req = self.applio_dir / "requirements-engine.txt"
        filtered = self.root / "applio-requirements.rvau.txt"
        if not self.dry_run:
            filtered.write_text(filter_requirements(req.read_text(encoding="utf-8")),
                                encoding="utf-8")
        # Same interpreter as RVAU: shared venv.
        pins = self.root / "torch-constraints.txt"
        if not self.dry_run:
            pins.write_text("\n".join(CONSTRAINTS) + "\n", encoding="utf-8")
        self._run([sys.executable, "-m", "pip", "install", "-r", filtered, "-c", pins])
        # rmvpe.pt, contentvec, HiFi-GAN pretrained G/D for 32/40/48 kHz.
        env = {**os.environ, "APPLIO_ROOT": str(self.applio_dir)}
        self._run([sys.executable, "core.py", "prerequisites", "--pretraineds-hifigan",
                   "--models", "--no-exe"], cwd=self.applio_dir, env=env)
        self._record("applio", commit=sha or "unknown", repo=GIT_URLS["applio"])

    # ------------------------------------------------------------ Seed-VC
    def install_seedvc(self) -> None:
        self.seedvc_dir.mkdir(parents=True, exist_ok=True)
        py = self._make_venv(self.seedvc_dir / ".venv")
        self._install_torch(py)
        # Constraints keep pip from swapping the CUDA torch for a PyPI build.
        pins = self.seedvc_dir / "torch-constraints.txt"
        if not self.dry_run:
            pins.write_text("\n".join(CONSTRAINTS) + "\n", encoding="utf-8")
        self._run([py, "-m", "pip", "install", *SEED_VC_DEPS, "-c", pins])
        self._run([py, "-m", "pip", "install", "--no-deps", "resemblyzer==0.1.4", SEED_VC_PIP])
        # Download the real-time DiT, its config, CAMPPlus and the vocoder now,
        # not on the first live session.
        worker = Path(__file__).resolve().parent / "workers" / "seedvc_worker.py"
        self._run([py, worker, "--warmup"], cwd=self.seedvc_dir,
                  env={**os.environ, "PYTHONPATH": str(self.paths.root)})
        self._record("seed-vc", pip=SEED_VC_PIP)

    # ------------------------------------------------------------ XTTS
    def install_xtts(self) -> None:
        self.xtts_dir.mkdir(parents=True, exist_ok=True)
        py = self._make_venv(self.xtts_dir / ".venv")
        self._install_torch(py)
        pins = self.xtts_dir / "torch-constraints.txt"
        if not self.dry_run:
            pins.write_text("\n".join(CONSTRAINTS) + "\n", encoding="utf-8")
        self._run([py, "-m", "pip", "install", XTTS_PIP, *XTTS_EXTRA_DEPS, TORCHCODEC_PIN,
                   "-c", pins])
        # Download the XTTS v2 checkpoint (~1.9 GB) now, not on the first line spoken.
        worker = Path(__file__).resolve().parent / "workers" / "xtts_worker.py"
        self._run([py, worker, "--warmup"], cwd=self.xtts_dir,
                  env={**os.environ, "PYTHONPATH": str(self.paths.root), **XTTS_ENV})
        self._record("xtts", pip=XTTS_PIP)

    # ------------------------------------------------------------ GPT-SoVITS
    def _check_windows_build_tools(self) -> None:
        """Fallback hint when a source build is needed after all: MSVC + CMake."""
        if os.name != "nt":
            return
        vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
            "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        has_msvc = False
        if vswhere.is_file():
            out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath"],
                                 capture_output=True, text=True, check=False).stdout.strip()
            has_msvc = bool(out)
        has_cmake = shutil.which("cmake") is not None
        if not (has_msvc and has_cmake):
            missing = [n for n, ok in (("MSVC C++ build tools", has_msvc), ("CMake", has_cmake))
                       if not ok]
            raise EngineError(
                "GPT-SoVITS needs " + " and ".join(missing) + " to build pyopenjtalk/jieba_fast. "
                "Install with:\n  winget install Kitware.CMake\n  winget install "
                "Microsoft.VisualStudio.2022.BuildTools --override \"--quiet --wait --add "
                "Microsoft.VisualStudio.Workload.VCTools --includeRecommended\"\n"
                "then open a new terminal and re-run this command.")

    def _hf_download(self, filename: str) -> Path:
        print(f"[engines] downloading {GPT_SOVITS_HF_REPO}/{filename}")
        if self.dry_run:
            return Path(filename)
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(GPT_SOVITS_HF_REPO, filename,
                                    cache_dir=str(self.paths.models / "hf-cache")))

    def _unpack(self, archive: Path, dest: Path) -> None:
        print(f"[engines] unpacking {archive.name} -> {dest}")
        if self.dry_run:
            return
        dest.mkdir(parents=True, exist_ok=True)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                for m in z.namelist():  # refuse path traversal in archives
                    target = (dest / m).resolve()
                    if not str(target).startswith(str(dest.resolve())):
                        raise EngineError(f"unsafe path in {archive.name}: {m}")
                z.extractall(dest)
        else:
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")

    def install_gptsovits(self, ref: str | None = None) -> None:
        sha = self._git_checkout("gpt-sovits", self.gptsovits_dir, ref)
        py = self._make_venv(self.gptsovits_dir / ".venv")
        self._install_torch(py)
        # torchcodec from PyPI, pinned to the torch 2.11 series (an unpinned
        # one resolves to a newer release built for a newer torch).
        self._run([py, "-m", "pip", "install", TORCHCODEC_PIN])
        self._run([py, "-m", "pip", "install", "-r", self.gptsovits_dir / "extra-req.txt",
                   "--no-deps"], cwd=self.gptsovits_dir)
        filtered = self.gptsovits_dir / "requirements.rvau.txt"
        if not self.dry_run:
            text = (self.gptsovits_dir / "requirements.txt").read_text(encoding="utf-8")
            # Keep onnxruntime lines here (GPT-SoVITS's own venv); only drop
            # torch pins and the source-build flag for opencc (wheels exist).
            lines = [ln for ln in text.splitlines()
                     if not ln.strip().lower().startswith(("--no-binary", "torch==", "torchaudio=="))]
            if os.name == "nt":
                lines = windows_wheel_requirements(lines)
            filtered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            pins = self.gptsovits_dir / "torch-constraints.txt"
            if not self.dry_run:
                pins.write_text("\n".join(CONSTRAINTS) + "\n", encoding="utf-8")
            self._run([py, "-m", "pip", "install", "-r", filtered, "-c", pins],
                      cwd=self.gptsovits_dir)
        except EngineError:
            if os.name == "nt":
                self._check_windows_build_tools()  # raises with install steps if missing
            raise
        if os.name == "nt" and not self.dry_run:
            install_jieba_fast_shim(py)

        gs = self.gptsovits_dir / "GPT_SoVITS"
        if not (gs / "pretrained_models" / "sv").exists():
            self._unpack(self._hf_download("pretrained_models.zip"), gs)
        if not (gs / "text" / "G2PWModel").exists():
            self._unpack(self._hf_download("G2PWModel.zip"), gs / "text")
        if not self.dry_run:
            prefix = subprocess.run([str(py), "-c", "import sys; print(sys.prefix)"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            if not (Path(prefix) / "nltk_data").exists():
                self._unpack(self._hf_download("nltk_data.zip"), Path(prefix))
            jt = subprocess.run([str(py), "-c", "import os, pyopenjtalk; "
                                 "print(os.path.dirname(pyopenjtalk.__file__))"],
                                capture_output=True, text=True, check=False).stdout.strip()
            if jt and not any(Path(jt).glob("open_jtalk_dic*")):
                self._unpack(self._hf_download("open_jtalk_dic_utf_8-1.11.tar.gz"), Path(jt))
        self._record("gpt-sovits", commit=sha or "unknown", repo=GIT_URLS["gpt-sovits"])

    # ------------------------------------------------------------ status
    def status(self) -> list[EngineStatus]:
        lock = self._lock()
        out = []
        ap = self.applio_dir / "core.py"
        out.append(EngineStatus("applio", ap.is_file() and "applio" in lock, self.applio_dir,
                                Path(sys.executable), lock.get("applio", {}).get("commit"),
                                "RVC v2 training + inference (RVAU venv)"))
        sp = self.seedvc_python()
        out.append(EngineStatus("seed-vc", sp.exists() and "seed-vc" in lock, self.seedvc_dir, sp,
                                None, "zero-shot conversion worker (own venv)"))
        gp = self.gptsovits_python()
        out.append(EngineStatus("gpt-sovits", gp.exists() and "gpt-sovits" in lock,
                                self.gptsovits_dir, gp,
                                lock.get("gpt-sovits", {}).get("commit"),
                                "streaming TTS server (own venv)"))
        xp = self.xtts_python()
        out.append(EngineStatus("xtts", xp.exists() and "xtts" in lock, self.xtts_dir, xp, None,
                                "multilingual TTS incl. French (own venv)"))
        return out

    def require(self, name: str) -> EngineStatus:
        st = next(s for s in self.status() if s.name == name)
        if not st.installed:
            raise EngineError(f"Voice engine '{name}' is not installed. Open System and click "
                              "'Install voice engines', then click Build / train again.")
        return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-engines", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    ins = sub.add_parser("install")
    ins.add_argument("engine", choices=("all", "applio", "seed-vc", "gpt-sovits", "xtts"))
    ins.add_argument("--ref", help="git commit/tag to pin (applio / gpt-sovits)")
    ins.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "status":
        for s in EngineManager().status():
            mark = "OK  " if s.installed else "--  "
            commit = f" @ {s.commit[:10]}" if s.commit else ""
            print(f"  [{mark}] {s.name:<11} {s.detail}{commit}")
        return 0

    mgr = EngineManager(dry_run=args.dry_run)
    # Seed-VC first: pip-only, and it is what a new voice uses live.
    targets = (["seed-vc", "applio", "xtts", "gpt-sovits"] if args.engine == "all"
               else [args.engine])
    failed: list[str] = []
    for t in targets:
        print(f"\n=== Installing {t} ===")
        try:
            if t == "applio":
                mgr.install_applio(args.ref)
            elif t == "seed-vc":
                mgr.install_seedvc()
            elif t == "xtts":
                mgr.install_xtts()
            else:
                mgr.install_gptsovits(args.ref)
        except Exception as exc:  # noqa: BLE001 - one engine must not stop the others
            print(f"[engines] {t} FAILED: {type(exc).__name__}: {exc}", flush=True)
            failed.append(t)
    if failed:
        print(f"\nFailed: {', '.join(failed)}. Fix the message above and re-run; finished "
              "steps are skipped.")
        return 1
    print("\nAll requested engines installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
