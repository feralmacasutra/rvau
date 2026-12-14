"""Windows: make the FFmpeg *shared* build visible to this process.

Two separate lookups need FFmpeg on Windows:

* ``shutil.which("ffmpeg")`` (ingest pipeline) searches ``PATH``.
* torchcodec (used by pyannote.audio 4) loads ``avcodec-*.dll`` & co. Since
  Python 3.8, DLL dependencies of extension modules are *not* resolved via
  ``PATH``; the folder has to be registered with ``os.add_dll_directory``.

``winget install Gyan.FFmpeg.Shared`` puts the build under
``%LOCALAPPDATA%\\Microsoft\\WinGet\\Packages\\Gyan.FFmpeg.Shared_*\\ffmpeg-*\\bin``
and only updates PATH for *new* terminals, so a freshly installed copy is
also found by looking there directly. Stdlib only; safe to call repeatedly.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

_HANDLES: list[Any] = []   # keep add_dll_directory handles alive
_DONE: str | None = None


# torchcodec 0.11 loads FFmpeg 4-8, i.e. libavcodec majors 58-62. A newer
# FFmpeg on PATH (avcodec-63+) makes "Could not load libtorchcodec".
SUPPORTED_AVCODEC = range(58, 63)


def _avcodec_major(d: Path) -> int | None:
    for f in glob.glob(str(d / "avcodec-*.dll")):
        tail = Path(f).stem.split("-", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return None


def _has_shared_ffmpeg(d: Path) -> bool:
    try:
        major = _avcodec_major(d)
        return (d / "ffmpeg.exe").is_file() and major is not None and major in SUPPORTED_AVCODEC
    except OSError:
        return False


def candidate_dirs() -> list[Path]:
    """FFmpeg shared bin folders, most specific first (PATH order, then known installs)."""
    out: list[Path] = []
    # App-local copy fetched by setup / the installer always wins.
    out.append(Path(__file__).resolve().parents[2] / "ffmpeg" / "bin")
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p.strip():
            out.append(Path(p.strip().strip('"')))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        pkgs = Path(local) / "Microsoft" / "WinGet" / "Packages"
        found = glob.glob(str(pkgs / "Gyan.FFmpeg.Shared_*" / "*" / "bin"))
        out += sorted((Path(x) for x in found), reverse=True)
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"), r"C:\ffmpeg"):
        out += [Path(x) for x in glob.glob(str(Path(root) / "ffmpeg*" / "bin"))]
        out.append(Path(root) / "bin")
    return out


def find_ffmpeg_shared_dir() -> Path | None:
    seen: set[str] = set()
    for d in candidate_dirs():
        key = str(d).lower()
        if key in seen:
            continue
        seen.add(key)
        if _has_shared_ffmpeg(d):
            return d
    return None


def ensure_ffmpeg_shared() -> str | None:
    """Windows only: put the FFmpeg shared bin dir on PATH and the DLL search path.

    Returns the folder used, or None (not Windows / not found)."""
    global _DONE
    if os.name != "nt":
        return None
    if _DONE is not None:
        return _DONE
    d = find_ffmpeg_shared_dir()
    if d is None:
        return None
    path = os.environ.get("PATH", "")
    if str(d).lower() not in (p.lower() for p in path.split(os.pathsep)):
        os.environ["PATH"] = str(d) + os.pathsep + path   # also inherited by subprocesses
    try:
        _HANDLES.append(os.add_dll_directory(str(d)))  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        pass
    _DONE = str(d)
    return _DONE
