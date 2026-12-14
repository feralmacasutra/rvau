"""Installer helpers: Windows wheel swaps, jieba_fast shim, app-local FFmpeg."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from rvau.engine.engines import (
    JIEBA_FAST_SHIM,
    install_jieba_fast_shim,
    windows_wheel_requirements,
)
from rvau.system import dllpath


def test_windows_wheel_requirements_swaps_compiled_packages() -> None:
    lines = ["numpy<2.0", "pyopenjtalk>=0.4.1", "jieba_fast", "g2p_en",
             "python_mecab_ko; sys_platform != 'win32'"]
    out = windows_wheel_requirements(lines)
    assert "pyopenjtalk-plus>=0.4.1" in out
    assert not any(ln.startswith(("pyopenjtalk>", "jieba_fast")) for ln in out)
    assert "jieba" in out and "numpy<2.0" in out and "g2p_en" in out


def test_jieba_fast_shim_written_to_site_packages(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "site"
    site.mkdir()

    def fake_run(*_a, **_k):
        return subprocess.CompletedProcess([], 0, stdout=str(site) + "\n")

    monkeypatch.setattr("rvau.engine.engines.subprocess.run", fake_run)
    pkg = install_jieba_fast_shim(Path(sys.executable))
    assert {p.name for p in pkg.iterdir()} == set(JIEBA_FAST_SHIM)
    assert "RVAU shim" in (pkg / "__init__.py").read_text(encoding="utf-8")


def test_app_local_ffmpeg_is_first_candidate() -> None:
    first = dllpath.candidate_dirs()[0]
    assert first.parts[-2:] == ("ffmpeg", "bin")
    assert (first.parent.parent / "rvau").is_dir()


def test_ffmpeg_too_new_for_torchcodec_is_skipped(tmp_path: Path) -> None:
    ok, new = tmp_path / "ok", tmp_path / "new"
    for d, lib in ((ok, "avcodec-62.dll"), (new, "avcodec-63.dll")):
        d.mkdir()
        (d / "ffmpeg.exe").write_bytes(b"")
        (d / lib).write_bytes(b"")
    assert dllpath._has_shared_ffmpeg(ok)
    assert not dllpath._has_shared_ffmpeg(new)


def test_find_device_prefers_wasapi_then_mme_never_wdmks_first() -> None:
    from rvau.system.audio_devices import AudioDevice, find_device

    def dev(i: int, name: str, api: str) -> AudioDevice:
        return AudioDevice(i, name, api, 0, 2, 48000.0, 0.01, 0.01)

    devs = [dev(0, "CABLE Input (VB-Audio Virtual Cable)", "Windows WDM-KS"),
            dev(1, "CABLE Input (VB-Audio Virtual C", "MME"),
            dev(2, "CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI")]
    name = "CABLE Input (VB-Audio Virtual Cable)"
    assert find_device(devs, name, "output", system="Windows").index == 2
    got = find_device(devs, name, "output", exclude_apis=("Windows WASAPI",), system="Windows")
    assert got.index == 1  # MME (31-char name) beats WDM-KS
