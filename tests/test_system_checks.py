"""Unit tests for the Phase 1 probes. They use canned tool output and fake
device lists, so they run on any machine without a GPU or audio hardware."""

from __future__ import annotations

from typing import Any

from rvau.config import AppPaths, Settings
from rvau.system import audio_devices, ffmpeg, hardware

SMI_CSV = "0, NVIDIA GeForce RTX 4070, 572.83, 12282, 10950, 8.9\n"
SMI_BANNER = "| NVIDIA-SMI 572.83   Driver Version: 572.83   CUDA Version: 12.8     |"


def test_parse_nvidia_smi() -> None:
    gpus = hardware.parse_nvidia_smi_csv(SMI_CSV)
    assert len(gpus) == 1
    g = gpus[0]
    assert g.name == "NVIDIA GeForce RTX 4070"
    assert g.memory_total_mb == 12282
    assert g.compute_cap == (8, 9)
    assert hardware.parse_cuda_driver_api(SMI_BANNER) == "12.8"
    info = hardware.NvidiaSmiInfo(gpus=tuple(gpus), cuda_driver_api="12.8")
    assert info.driver_major == 572


def test_parse_nvidia_smi_without_compute_cap() -> None:
    gpus = hardware.parse_nvidia_smi_csv("0, Quadro P4000, 470.10, 8192, 8000\n")
    assert gpus[0].compute_cap is None


def test_precision_policy() -> None:
    assert hardware.choose_precision("NVIDIA GeForce RTX 3060", (8, 6)) == "fp16"
    assert hardware.choose_precision("NVIDIA GeForce GTX 1660 SUPER", (7, 5)) == "fp32"
    assert hardware.choose_precision("NVIDIA GeForce GTX 1080", (6, 1)) == "fp32"
    assert hardware.choose_precision("Tesla P100", (6, 0)) == "fp32"


def test_ffmpeg_version_parsing() -> None:
    assert ffmpeg.parse_version("ffmpeg version 7.1-full_build-www.gyan.dev Copyright") == (
        "7.1-full_build-www.gyan.dev", 7)
    assert ffmpeg.parse_version("ffmpeg version 6.1.1-3ubuntu5 Copyright")[1] == 6
    assert ffmpeg.parse_version("ffmpeg version n7.0.2 Copyright")[1] == 7
    assert ffmpeg.parse_version("ffmpeg version N-118000-gabc Copyright")[1] == 99
    assert ffmpeg.parse_version("garbage") == (None, None)


def test_ffmpeg_codec_listing() -> None:
    decoders = """Decoders:
 V..... = Video
 A..... = Audio
 ------
 A....D aac                  AAC (Advanced Audio Coding)
 A....D flac                 FLAC (Free Lossless Audio Codec)
"""
    demuxers = """File formats:
 D. = Demuxing supported
 .E = Muxing supported
 --
 D  mov,mp4,m4a,3gp,3g2,mj2 QuickTime / MOV
 D  matroska,webm    Matroska / WebM
"""
    assert ffmpeg.parse_codec_list(decoders) == {"aac", "flac"}
    assert {"mov", "mp4", "m4a", "matroska", "webm"} <= ffmpeg.parse_codec_list(demuxers)


def _dev(name: str, api: int, ins: int, outs: int, sr: float = 48000.0) -> dict[str, Any]:
    return {"name": name, "hostapi": api, "max_input_channels": ins,
            "max_output_channels": outs, "default_samplerate": sr,
            "default_low_input_latency": 0.01, "default_low_output_latency": 0.01}


WIN_APIS = [{"name": "MME"}, {"name": "Windows DirectSound"}, {"name": "Windows WASAPI"}]


def test_vb_cable_prefers_wasapi() -> None:
    raw = [
        _dev("CABLE Input (VB-Audio Virtual C", 0, 0, 2, 44100.0),
        _dev("CABLE Output (VB-Audio Virtual ", 0, 2, 0, 44100.0),
        _dev("Microphone (USB Audio)", 2, 1, 0),
        _dev("CABLE Input (VB-Audio Virtual Cable)", 2, 0, 2),
        _dev("CABLE Output (VB-Audio Virtual Cable)", 2, 2, 0),
    ]
    devices = audio_devices.list_devices(raw, WIN_APIS)
    st = audio_devices.detect_virtual_cable(devices, system="Windows")
    assert st.found and st.driver == "VB-Audio Virtual Cable"
    assert st.playback_device is not None and st.playback_device.host_api == "Windows WASAPI"
    assert st.capture_device is not None and st.capture_device.name.startswith("CABLE Output")
    assert st.notes == []


def test_vb_cable_missing_and_sample_rate_note() -> None:
    devices = audio_devices.list_devices([_dev("Speakers (Realtek)", 2, 0, 2)], WIN_APIS)
    st = audio_devices.detect_virtual_cable(devices, system="Windows")
    assert not st.found and "vb-audio.com" in st.install_hint

    devices = audio_devices.list_devices(
        [_dev("CABLE Input (VB-Audio Virtual Cable)", 2, 0, 2, 44100.0),
         _dev("CABLE Output (VB-Audio Virtual Cable)", 2, 2, 0, 44100.0)], WIN_APIS)
    st = audio_devices.detect_virtual_cable(devices, system="Windows")
    assert st.found and any("48000" in n for n in st.notes)


def test_voicemeeter_fallback() -> None:
    devices = audio_devices.list_devices(
        [_dev("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)", 2, 0, 2),
         _dev("VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)", 2, 2, 0)], WIN_APIS)
    st = audio_devices.detect_virtual_cable(devices, system="Windows")
    assert st.found and st.driver == "VB-Audio VoiceMeeter"


def test_blackhole() -> None:
    devices = audio_devices.list_devices([_dev("BlackHole 2ch", 0, 2, 2)], [{"name": "Core Audio"}])
    st = audio_devices.detect_virtual_cable(devices, system="Darwin")
    assert st.found and st.playback_device == st.capture_device


def test_settings_roundtrip(tmp_path: Any) -> None:
    paths = AppPaths(tmp_path)
    s = Settings()
    s.audio.input_device = "Microphone (USB Audio)"
    s.save(paths)
    loaded = Settings.load(paths)
    assert loaded.audio.input_device == "Microphone (USB Audio)"
    assert loaded.audio.bus_sample_rate == 48_000

    paths.settings_file.write_text("{not json", encoding="utf-8")
    assert Settings.load(paths).audio.input_device is None  # corrupt file recovered
    assert paths.settings_file.with_suffix(".corrupt.json").exists()


def test_ffmpeg_shared_dir_found_in_winget_packages(tmp_path, monkeypatch) -> None:
    from rvau.system import dllpath

    pkgs = tmp_path / "Microsoft" / "WinGet" / "Packages"
    static = tmp_path / "static" / "bin"            # "essentials" build: exe but no DLLs
    static.mkdir(parents=True)
    (static / "ffmpeg.exe").touch()
    shared = pkgs / "Gyan.FFmpeg.Shared_8wekyb3d8bbwe" / "ffmpeg-8.0.1-full_build-shared" / "bin"
    shared.mkdir(parents=True)
    for f in ("ffmpeg.exe", "ffprobe.exe", "avcodec-62.dll", "avformat-62.dll"):
        (shared / f).touch()
    monkeypatch.setenv("PATH", str(static))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert dllpath.find_ffmpeg_shared_dir() == shared
    monkeypatch.setattr(dllpath.os, "name", "posix")
    assert dllpath.ensure_ffmpeg_shared() is None   # no-op off Windows
