"""FFmpeg audio extraction: any supported container -> mono float WAV.

Decoding runs in an ffmpeg subprocess that writes straight to disk, so a
multi-hour recording never has to fit in Python memory. Progress is read
from ``-progress pipe:1``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import ffmpeg  # ffmpeg-python: used to build the argument list safely

from rvau.config import SUPPORTED_MEDIA_EXTENSIONS
from rvau.pipeline.common import CancelToken, IngestError, ProgressFn, null_progress


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration_s: float
    container: str
    audio_codec: str
    audio_stream_index: int
    source_sample_rate: int
    source_channels: int
    has_video: bool


def probe(path: Path) -> MediaInfo:
    """Inspect a media file with ffprobe and pick its best audio stream."""
    if path.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
        raise IngestError(f"{path.name}: unsupported type {path.suffix!r}. Supported: "
                          f"{', '.join(sorted(SUPPORTED_MEDIA_EXTENSIONS))}")
    if not path.is_file():
        raise IngestError(f"File not found: {path}")
    if shutil.which("ffprobe") is None:
        raise IngestError("ffprobe not found on PATH. Run `python -m rvau.system.doctor`.")
    try:
        data = ffmpeg.probe(str(path))
    except ffmpeg.Error as exc:
        err = exc.stderr.decode("utf-8", "replace") if exc.stderr else str(exc)
        raise IngestError(f"{path.name}: ffprobe could not read the file ({err.strip()[-300:]})") \
            from exc

    streams = data.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio:
        raise IngestError(f"{path.name}: no audio track found")
    # Prefer the default-disposition track, then the one with most channels
    # (often the main mix in multi-track video), then the first.
    audio.sort(key=lambda s: (-int(s.get("disposition", {}).get("default", 0)),
                              -int(s.get("channels", 0))))
    best = audio[0]
    fmt = data.get("format", {})
    duration = float(best.get("duration") or fmt.get("duration") or 0.0)
    if duration <= 0:
        raise IngestError(f"{path.name}: could not determine duration")
    return MediaInfo(
        path=path,
        duration_s=duration,
        container=str(fmt.get("format_name", "?")),
        audio_codec=str(best.get("codec_name", "?")),
        audio_stream_index=int(best["index"]),
        source_sample_rate=int(best.get("sample_rate", 0) or 0),
        source_channels=int(best.get("channels", 0) or 0),
        has_video=any(s.get("codec_type") == "video" and
                      not s.get("disposition", {}).get("attached_pic") for s in streams),
    )


def build_extract_command(info: MediaInfo, out_wav: Path, sample_rate: int,
                          max_duration_s: float | None = None) -> list[str]:
    stream = ffmpeg.input(str(info.path), **({"t": max_duration_s} if max_duration_s else {}))
    audio = stream[str(info.audio_stream_index)]
    out = ffmpeg.output(
        audio, str(out_wav),
        ac=1,                       # downmix to mono
        ar=sample_rate,
        acodec="pcm_f32le",         # float: no requantisation before separation
        # soxr resampler at high precision; dither irrelevant for float output.
        af="aresample=resampler=soxr:precision=28",
        vn=None, sn=None, dn=None,  # drop video/subtitle/data streams
        f="wav",
        rf64="auto",                # >4 GB outputs (multi-hour) stay valid WAV
    )
    args: list[str] = ffmpeg.compile(out.global_args("-hide_banner", "-nostdin", "-y",
                                                     "-progress", "pipe:1", "-nostats",
                                                     "-loglevel", "error"))
    return args


def extract_audio(info: MediaInfo, out_wav: Path, sample_rate: int = 48_000,
                  progress: ProgressFn = null_progress, cancel: CancelToken | None = None,
                  stage: str = "extract") -> Path:
    """Decode ``info.path`` to a mono float32 WAV at ``sample_rate``."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_suffix(".partial.wav")
    cmd = build_extract_command(info, tmp, sample_rate)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if cancel is not None and cancel.cancelled:
                proc.kill()
                proc.wait()
                tmp.unlink(missing_ok=True)
                cancel.raise_if_cancelled()
            key, _, val = line.strip().partition("=")
            if key == "out_time_us" and val.isdigit():
                frac = min(1.0, int(val) / 1e6 / info.duration_s)
                progress(stage, frac, f"Decoding {info.path.name}")
        stderr = proc.stderr.read() if proc.stderr else ""
        code = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    if code != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise IngestError(f"{info.path.name}: ffmpeg failed ({stderr.strip()[-400:]})")
    tmp.replace(out_wav)
    progress(stage, 1.0, f"Decoded {info.path.name}")
    return out_wav


def file_fingerprint(path: Path, sample_bytes: int = 4 * 1024 * 1024) -> str:
    """Fast content fingerprint (size + head + tail) for resume/consent records.

    Hashing a multi-GB video in full would stall the import for minutes.
    """
    import hashlib

    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(sample_bytes))
        if size > sample_bytes:
            f.seek(max(0, size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()


def write_probe_json(info: MediaInfo, dest: Path) -> None:
    dest.write_text(json.dumps({
        "path": str(info.path), "duration_s": info.duration_s, "container": info.container,
        "audio_codec": info.audio_codec, "source_sample_rate": info.source_sample_rate,
        "source_channels": info.source_channels, "has_video": info.has_video,
    }, indent=2), encoding="utf-8")
