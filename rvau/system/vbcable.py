"""VB-Audio Virtual Cable helper (Windows).

VB-Cable is a kernel audio driver (donationware by VB-Audio), so RVAU cannot
bundle or silently install it: Windows asks for administrator approval and a
reboot is recommended. This module downloads the official driver pack from
vb-audio.com, unpacks it and launches its setup *elevated* (UAC prompt). If
the download fails it opens the official download page instead.

    python -m rvau.system.vbcable           # install (asks for admin)
    python -m rvau.system.vbcable --check   # exit 0 if a CABLE device exists
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.error
import webbrowser
import zipfile
from pathlib import Path

from rvau.system.fetch import download

PAGE_URL = "https://vb-audio.com/Cable/"
# Newest first. The vendor bumps the pack number on driver updates.
PACK_URLS = tuple(
    f"https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack{n}.zip"
    for n in (46, 45, 44, 43)
)


def _say(msg: str) -> None:
    print(f"[rvau-vbcable] {msg}", flush=True)


def is_installed() -> bool:
    """True if an audio device named like 'CABLE Input' is visible."""
    try:
        import sounddevice as sd  # optional; needs PortAudio
        names = [str(d.get("name", "")) for d in sd.query_devices()]
    except Exception:  # noqa: BLE001 - no PortAudio / no devices
        return False
    return any("cable input" in n.lower() or "cable output" in n.lower() for n in names)


def _run_elevated(exe: Path, args: str = "") -> bool:
    """ShellExecute 'runas' (UAC prompt). Returns False if refused/failed."""
    import ctypes

    rc = ctypes.windll.shell32.ShellExecuteW(  # type: ignore[attr-defined]
        None, "runas", str(exe), args or None, str(exe.parent), 1)
    return int(rc) > 32


def fetch_pack(work: Path) -> Path | None:
    """Download and unpack the driver pack; returns the setup exe or None."""
    for url in PACK_URLS:
        archive = work / "vbcable.zip"
        try:
            _say(f"Downloading {url.rsplit('/', 1)[-1]} ...")
            download(url, archive, label="VB-Cable")
        except (urllib.error.URLError, OSError) as exc:
            _say(f"  not available ({exc})")
            continue
        out = work / "pack"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(out)
        exe = next(iter(out.rglob("VBCABLE_Setup_x64.exe")), None)
        if exe is not None:
            return exe
    return None


def install(open_page_on_failure: bool = True) -> int:
    """0 = setup launched, 1 = fell back to the web page, 2 = not Windows."""
    if os.name != "nt":
        _say(f"VB-Cable is Windows-only here. See {PAGE_URL} for the Mac version.")
        return 2
    work = Path(tempfile.mkdtemp(prefix="rvau-vbcable-"))
    exe = fetch_pack(work)
    if exe is not None:
        _say("Starting the VB-Cable installer. Approve the Windows prompt, click "
             "'Install Driver', then restart your PC.")
        # -i -h: install, hide the dialog (supported by VBCABLE_Setup). If the
        # silent flags are ignored the normal dialog just shows instead.
        if _run_elevated(exe, "-i -h"):
            return 0
        _say("The administrator prompt was declined or failed.")
    if open_page_on_failure:
        _say(f"Opening {PAGE_URL} - download the pack, unzip it, right-click "
             "VBCABLE_Setup_x64.exe > Run as administrator > Install Driver.")
        webbrowser.open(PAGE_URL)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Install the VB-Audio Virtual Cable driver.")
    ap.add_argument("--check", action="store_true", help="only check if it is installed")
    args = ap.parse_args(argv)
    if args.check:
        ok = is_installed()
        _say("installed" if ok else "not found")
        return 0 if ok else 1
    return install()


if __name__ == "__main__":
    sys.exit(main())
