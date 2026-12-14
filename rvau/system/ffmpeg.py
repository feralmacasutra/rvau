"""FFmpeg / FFprobe detection and capability check.

RVAU needs FFmpeg for two separate things:
1. The CLI (``ffmpeg`` / ``ffprobe``) to demux video containers and resample
   audio in the ingest pipeline.
2. The *shared* libraries (avcodec-*.dll etc.) because torchcodec, which
   pyannote.audio 4 uses for decoding, loads them at runtime. On Windows the
   common "essentials" static build does not ship them; the "full-shared"
   build (``winget install Gyan.FFmpeg.Shared``) does.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# Decoders and demuxers needed for .mp4 .mkv .mov .wav .mp3 .flac .m4a input.
REQUIRED_DECODERS: tuple[str, ...] = ("aac", "mp3", "flac", "pcm_s16le", "opus", "vorbis", "alac")
REQUIRED_DEMUXERS: tuple[str, ...] = ("mov", "matroska", "mp3", "wav", "flac")
MIN_MAJOR_VERSION = 5


@dataclass
class FFmpegInfo:
    ffmpeg_path: str | None
    ffprobe_path: str | None
    version: str | None = None
    major_version: int | None = None
    missing_decoders: list[str] = field(default_factory=list)
    missing_demuxers: list[str] = field(default_factory=list)
    shared_libs_found: bool = False
    shared_libs_dir: str | None = None

    @property
    def ok(self) -> bool:
        return (
            self.ffmpeg_path is not None
            and self.ffprobe_path is not None
            and not self.missing_decoders
            and not self.missing_demuxers
            and (self.major_version or 0) >= MIN_MAJOR_VERSION
        )


def parse_version(banner: str) -> tuple[str | None, int | None]:
    """Parse the first line of ``ffmpeg -version``.

    Handles release builds ("ffmpeg version 7.1-full_build-www.gyan.dev"),
    distro builds ("ffmpeg version 6.1.1-3ubuntu5") and git builds
    ("ffmpeg version N-118000-g1234abcd" or "2024-11-20-git-..."), which
    are treated as recent.
    """
    m = re.search(r"ffmpeg version (\S+)", banner)
    if not m:
        return None, None
    ver = m.group(1)
    num = re.match(r"n?(\d+)\.", ver)
    if num:
        return ver, int(num.group(1))
    if ver.startswith("N-") or re.match(r"\d{4}-\d{2}-\d{2}", ver):
        return ver, 99
    return ver, None


def parse_codec_list(listing: str) -> set[str]:
    """Parse ``ffmpeg -decoders`` / ``-demuxers`` output into a set of names."""
    names: set[str] = set()
    past_header = False
    for line in listing.splitlines():
        if line.strip().startswith("--") or line.strip() == "---":
            past_header = True
            continue
        if not past_header:
            continue
        parts = line.split()
        if len(parts) >= 2:
            # Demuxer lines may list aliases: "D  mov,mp4,m4a,3gp,3g2,mj2"
            for name in parts[1].split(","):
                names.add(name)
    return names


def _find_shared_libs(ffmpeg_path: str) -> str | None:
    system = platform.system()
    bin_dir = Path(ffmpeg_path).resolve().parent
    if system == "Windows":
        search_dirs = [bin_dir] + [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        pattern = "avcodec-*.dll"
    elif system == "Darwin":
        search_dirs = [bin_dir.parent / "lib", Path("/opt/homebrew/lib"), Path("/usr/local/lib")]
        pattern = "libavcodec.*dylib"
    else:
        search_dirs = [bin_dir.parent / "lib", Path("/usr/lib"), Path("/usr/lib/x86_64-linux-gnu"),
                       Path("/usr/lib/aarch64-linux-gnu"), Path("/usr/local/lib")]
        pattern = "libavcodec.so*"
    for d in search_dirs:
        try:
            if d.is_dir() and glob.glob(str(d / pattern)):
                return str(d)
        except OSError:
            continue
    return None


def _run(args: list[str], timeout_s: float = 15.0) -> str:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s,
                             check=False, encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return res.stdout


def detect_ffmpeg() -> FFmpegInfo:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    info = FFmpegInfo(ffmpeg_path=ffmpeg, ffprobe_path=ffprobe)
    if ffmpeg is None:
        return info
    info.version, info.major_version = parse_version(_run([ffmpeg, "-hide_banner", "-version"]) or
                                                     _run([ffmpeg, "-version"]))
    decoders = parse_codec_list(_run([ffmpeg, "-hide_banner", "-decoders"]))
    demuxers = parse_codec_list(_run([ffmpeg, "-hide_banner", "-demuxers"]))
    info.missing_decoders = [d for d in REQUIRED_DECODERS if d not in decoders]
    info.missing_demuxers = [d for d in REQUIRED_DEMUXERS if d not in demuxers]
    info.shared_libs_dir = _find_shared_libs(ffmpeg)
    info.shared_libs_found = info.shared_libs_dir is not None
    return info


def install_hint() -> str:
    system = platform.system()
    if system == "Windows":
        return ("Click 'Install FFmpeg' on the System page (downloads the shared build into "
                "the app folder), or run: winget install --id Gyan.FFmpeg.Shared -e. The "
                "*shared* build is required for torchcodec/pyannote.")
    if system == "Darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg   (or: sudo dnf install ffmpeg / sudo pacman -S ffmpeg)"
