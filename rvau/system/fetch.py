"""Small stdlib-only download helpers (used by setup before any package exists).

* :func:`download` streams a URL to a file with coarse progress lines.
* :func:`fetch_ffmpeg_shared` puts an LGPL *shared* FFmpeg build under
  ``<root>/ffmpeg/bin`` on Windows, so RVAU no longer depends on winget or
  on PATH. torchcodec supports FFmpeg 4-8, so a release branch (not master)
  is used.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

USER_AGENT = "rvau-setup/1.0"
# BtbN publishes the newest release branches under the rolling "latest" tag;
# try a few so a branch bump does not break installs.
FFMPEG_BRANCHES = ("8.1", "8.2", "8.3", "8.0", "7.1")
FFMPEG_URL = ("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
              "ffmpeg-n{v}-latest-win64-lgpl-shared-{v}.zip")


def _say(msg: str) -> None:
    print(f"[rvau-setup] {msg}", flush=True)


def download(url: str, dest: Path, label: str | None = None, timeout: float = 60.0) -> Path:
    """Download ``url`` to ``dest`` (atomic rename). Raises urllib errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:  # noqa: S310
        total = int(resp.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                _say(f"{label or dest.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                next_report += 0.2
    tmp.replace(dest)
    return dest


def _flatten_extract(archive: Path, target: Path) -> None:
    """Extract a zip whose content sits in one top folder into ``target``."""
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(td)
        entries = list(Path(td).iterdir())
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else Path(td)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(root), str(target))


def fetch_ffmpeg_shared(app_root: Path) -> Path | None:
    """Windows: download FFmpeg (shared, LGPL) into ``app_root/ffmpeg``.

    Returns the ``bin`` folder, or None if every download failed."""
    target = app_root / "ffmpeg"
    bin_dir = target / "bin"
    if (bin_dir / "ffmpeg.exe").is_file() and any(bin_dir.glob("avcodec-*.dll")):
        return bin_dir
    for v in FFMPEG_BRANCHES:
        url = FFMPEG_URL.format(v=v)
        archive = app_root / "downloads" / f"ffmpeg-{v}-shared.zip"
        try:
            _say(f"Downloading FFmpeg {v} (shared build)...")
            download(url, archive, label=f"FFmpeg {v}")
        except (urllib.error.URLError, OSError) as exc:
            _say(f"  not available ({exc}); trying the next version")
            continue
        try:
            _flatten_extract(archive, target)
        finally:
            archive.unlink(missing_ok=True)
        if (bin_dir / "ffmpeg.exe").is_file():
            _say(f"FFmpeg {v} installed in {bin_dir}")
            return bin_dir
    return None


if __name__ == "__main__":
    out = fetch_ffmpeg_shared(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
    raise SystemExit(0 if out else 1)
