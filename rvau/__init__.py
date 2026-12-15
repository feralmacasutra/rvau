"""RVAU: Real-Time Voice & Audio Mimicry Utility."""

from __future__ import annotations

import os

__all__ = ["__version__"]

__version__ = "0.5.10"

if os.name == "nt":
    # Make a winget-installed FFmpeg *shared* build usable without reopening the
    # terminal, and visible to torchcodec/pyannote (DLLs are not found via PATH).
    try:
        from rvau.system.dllpath import ensure_ffmpeg_shared

        ensure_ffmpeg_shared()
    except Exception:  # noqa: BLE001,S110 - never block startup on this
        pass
