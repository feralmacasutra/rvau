"""Length-prefixed binary IPC for engine worker processes.

Frame = 4-byte little-endian header length | UTF-8 JSON header | payload.
The header carries ``nbytes`` for the payload (raw float32 PCM), so audio
crosses the pipe with no base64 or pickling. Stdlib + numpy only: this
module is imported inside engine venvs that do not have RVAU's deps.
"""

from __future__ import annotations

import json
import struct
from typing import Any, BinaryIO

import numpy as np

_LEN = struct.Struct("<I")
MAX_HEADER = 1 << 20


class IpcClosed(EOFError):
    pass


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise IpcClosed("peer closed the pipe")
        buf.extend(chunk)
    return bytes(buf)


def send(stream: BinaryIO, header: dict[str, Any], audio: np.ndarray | None = None) -> None:
    payload = b""
    if audio is not None:
        payload = np.ascontiguousarray(audio, dtype="<f4").tobytes()
    head = json.dumps({**header, "nbytes": len(payload)}).encode("utf-8")
    stream.write(_LEN.pack(len(head)) + head + payload)
    stream.flush()


def recv(stream: BinaryIO) -> tuple[dict[str, Any], np.ndarray | None]:
    (hlen,) = _LEN.unpack(_read_exact(stream, _LEN.size))
    if hlen > MAX_HEADER:
        raise ValueError(f"IPC header too large ({hlen} bytes)")
    header: dict[str, Any] = json.loads(_read_exact(stream, hlen).decode("utf-8"))
    n = int(header.get("nbytes", 0))
    audio = np.frombuffer(_read_exact(stream, n), dtype="<f4").copy() if n else None
    return header, audio
