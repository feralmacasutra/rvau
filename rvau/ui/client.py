"""Qt-side connection to the engine process.

* :class:`EngineProcess` starts ``python -m rvau.api.server`` as a child
  process, waits for ``/api/health`` and stops it cleanly on exit.
* :class:`EngineClient` sends REST calls with QNetworkAccessManager, which is
  asynchronous on the Qt event loop: the UI never blocks on the engine.
* :class:`EventStream` keeps one WebSocket open (auto-reconnect) and turns
  each JSON event into a Qt signal.
"""

from __future__ import annotations

import collections
import json
import os
import secrets
import socket
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QObject, QProcess, QProcessEnvironment, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWebSockets import QWebSocket

OkFn = Callable[[Any], None]
ErrFn = Callable[[str], None]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def new_token() -> str:
    return secrets.token_urlsafe(24)


def _error_text(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list):  # pydantic validation errors
            msgs = []
            for d in detail:
                if isinstance(d, dict):
                    loc = ".".join(str(x) for x in d.get("loc", [])[1:])
                    msg = str(d.get("msg", "")).removeprefix("Value error, ")
                    msgs.append(f"{loc}: {msg}" if loc else msg)
            if msgs:
                return "; ".join(msgs)
    return fallback


class EngineClient(QObject):
    error = Signal(str)   # unhandled request errors (shown in the status bar)

    def __init__(self, port: int, token: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.port = port
        self.token = token
        self.base = f"http://127.0.0.1:{port}"
        self.nam = QNetworkAccessManager(self)

    def url(self, endpoint: str, **query: str) -> QUrl:
        q = "&".join(f"{k}={bytes(QUrl.toPercentEncoding(v).data()).decode()}"
                     for k, v in {**query, "token": self.token}.items())
        return QUrl(f"{self.base}{endpoint}?{q}")

    def request(self, method: str, path: str, body: Any = None, on_ok: OkFn | None = None,
                on_err: ErrFn | None = None, timeout_ms: int = 0) -> QNetworkReply:
        req = QNetworkRequest(QUrl(self.base + path))
        req.setRawHeader(b"X-RVAU-Token", self.token.encode())
        req.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        if timeout_ms:
            req.setTransferTimeout(timeout_ms)
        data = QByteArray(json.dumps(body).encode()) if body is not None else QByteArray()
        reply = self.nam.sendCustomRequest(req, method.upper().encode(), data)
        reply.finished.connect(lambda: self._finished(reply, on_ok, on_err))
        return reply

    def get(self, path: str, on_ok: OkFn | None = None, on_err: ErrFn | None = None) -> None:
        self.request("GET", path, None, on_ok, on_err)

    def post(self, path: str, body: Any = None, on_ok: OkFn | None = None,
             on_err: ErrFn | None = None) -> None:
        self.request("POST", path, body if body is not None else {}, on_ok, on_err)

    def patch(self, path: str, body: Any, on_ok: OkFn | None = None,
              on_err: ErrFn | None = None) -> None:
        self.request("PATCH", path, body, on_ok, on_err)

    def put(self, path: str, body: Any, on_ok: OkFn | None = None,
            on_err: ErrFn | None = None) -> None:
        self.request("PUT", path, body, on_ok, on_err)

    def delete(self, path: str, on_ok: OkFn | None = None, on_err: ErrFn | None = None) -> None:
        self.request("DELETE", path, None, on_ok, on_err)

    def _finished(self, reply: QNetworkReply, on_ok: OkFn | None, on_err: ErrFn | None) -> None:
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        raw = bytes(reply.readAll().data())
        err = reply.error()
        err_str = reply.errorString()
        reply.deleteLater()
        try:
            payload = json.loads(raw) if raw else None
        except ValueError:
            payload = None
        ok = err == QNetworkReply.NetworkError.NoError and status is not None \
            and 200 <= int(status) < 300
        if ok:
            if on_ok is not None:
                on_ok(payload)
            return
        msg = _error_text(payload, err_str or f"HTTP {status}")
        if on_err is not None:
            on_err(msg)
        else:
            self.error.emit(msg)


class EventStream(QObject):
    received = Signal(object)
    connected = Signal()
    disconnected = Signal()

    def __init__(self, port: int, token: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._url = QUrl(f"ws://127.0.0.1:{port}/ws?token={token}")
        self.ws = QWebSocket()
        self.ws.setParent(self)
        self.ws.textMessageReceived.connect(self._on_text)
        self.ws.connected.connect(self.connected.emit)
        self.ws.disconnected.connect(self._on_lost)
        self._closing = False
        self._retry = QTimer(self)
        self._retry.setSingleShot(True)
        self._retry.setInterval(1000)
        self._retry.timeout.connect(self.open)
        self.is_connected = False
        self.connected.connect(lambda: setattr(self, "is_connected", True))

    def open(self) -> None:
        self._closing = False
        self.ws.open(self._url)

    def close(self) -> None:
        self._closing = True
        self._retry.stop()
        self.ws.close()

    def _on_text(self, text: str) -> None:
        try:
            ev = json.loads(text)
        except ValueError:
            return
        if isinstance(ev, dict):
            self.received.emit(ev)

    def _on_lost(self) -> None:
        was = self.is_connected
        self.is_connected = False
        if was:
            self.disconnected.emit()
        if not self._closing:
            self._retry.start()


def _engine_python() -> str:
    """python.exe next to pythonw.exe on Windows, so the engine has real stdio."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        cand = exe.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    return str(exe)


class EngineProcess(QObject):
    """Owns the engine child process."""

    ready = Signal()
    failed = Signal(str)
    output = Signal(str)

    STARTUP_TIMEOUT_S = 180   # the first start imports torch and may compile kernels

    def __init__(self, port: int, token: str, log_file: Path,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.port, self.token, self.log_file = port, token, log_file
        self.client = EngineClient(port, token, self)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._on_output)
        self.proc.finished.connect(self._on_finished)
        self.proc.errorOccurred.connect(self._on_error)
        self.tail: collections.deque[str] = collections.deque(maxlen=40)
        self._poll = QTimer(self)
        self._poll.setInterval(300)
        self._poll.timeout.connect(self._check_health)
        self._waited = 0.0
        self._ready = False
        self._stopping = False
        self._log: Any = None

    def start(self) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_file.open("a", encoding="utf-8", errors="replace")
        env = QProcessEnvironment.systemEnvironment()
        env.insert("RVAU_TOKEN", self.token)
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        if os.name == "nt" and hasattr(self.proc, "setCreateProcessArgumentsModifier"):
            def no_window(args: Any) -> None:
                args.flags |= 0x08000000  # CREATE_NO_WINDOW
            self.proc.setCreateProcessArgumentsModifier(no_window)
        self.proc.start(_engine_python(), ["-m", "rvau.api.server", "--port", str(self.port)])
        self._poll.start()

    def _on_output(self) -> None:
        text = bytes(self.proc.readAllStandardOutput().data()).decode("utf-8", "replace")
        for line in text.splitlines():
            self.tail.append(line)
            self.output.emit(line)
        if self._log is not None:
            self._log.write(text)
            self._log.flush()

    def _check_health(self) -> None:
        self._waited += self._poll.interval() / 1000.0
        if self._waited > self.STARTUP_TIMEOUT_S:
            self._poll.stop()
            self.failed.emit("The engine did not start in time.\n\n" + "\n".join(self.tail))
            return
        self.client.request("GET", "/api/health", None, self._healthy, lambda _e: None,
                            timeout_ms=1000)

    def _healthy(self, _payload: Any) -> None:
        if not self._ready:
            self._ready = True
            self._poll.stop()
            self.ready.emit()

    def _on_finished(self, code: int, _status: Any) -> None:
        self._poll.stop()
        if not self._stopping:
            self.failed.emit(f"The engine stopped unexpectedly (exit code {code}).\n\n"
                             + "\n".join(self.tail))

    def _on_error(self, err: QProcess.ProcessError) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self._poll.stop()
            self.failed.emit(f"Could not start Python: {self.proc.errorString()}")

    def stop(self, timeout_ms: int = 8000) -> None:
        """Blocking: ask the engine to exit, then kill it if it does not."""
        self._stopping = True
        self._poll.stop()
        if self.proc.state() != QProcess.ProcessState.NotRunning:
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/shutdown",
                                             data=b"{}", method="POST",
                                             headers={"X-RVAU-Token": self.token,
                                                      "Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=2).read()  # noqa: S310 - localhost only
            except OSError:
                pass
            if not self.proc.waitForFinished(timeout_ms):
                self.proc.kill()
                self.proc.waitForFinished(2000)
        if self._log is not None:
            self._log.close()
            self._log = None
