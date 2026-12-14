"""Client side of an engine worker process (see rvau/engine/ipc.py)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from rvau.engine import ipc


class WorkerError(RuntimeError):
    pass


class WorkerProcess:
    """One long-lived worker. Requests are serialised; the worker's stderr is
    drained on a thread (kept as a short tail for error messages)."""

    def __init__(self, python: Path, script: Path, cwd: Path, repo_root: Path,
                 extra_env: dict[str, str] | None = None) -> None:
        self.python = python
        self.script = script
        self.cwd = cwd
        self.repo_root = repo_root
        self.extra_env = extra_env or {}
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=40)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.running:
            return
        if not self.python.exists():
            raise WorkerError(f"worker interpreter not found: {self.python}")
        env = {**os.environ, **self.extra_env, "PYTHONPATH": str(self.repo_root),
               "PYTHONUNBUFFERED": "1"}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.cwd.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            [str(self.python), str(self.script)], cwd=self.cwd, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=flags,
        )
        threading.Thread(target=self._drain, daemon=True, name="worker-stderr").start()

    def _drain(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in self._proc.stderr:
            self._stderr_tail.append(raw.decode("utf-8", "replace").rstrip())

    def request(self, header: dict[str, Any], audio: np.ndarray | None = None
                ) -> tuple[dict[str, Any], np.ndarray | None]:
        with self._lock:
            self.start()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            try:
                ipc.send(self._proc.stdin, header, audio)  # type: ignore[arg-type]
                resp, out = ipc.recv(self._proc.stdout)  # type: ignore[arg-type]
            except (ipc.IpcClosed, BrokenPipeError, OSError) as exc:
                tail = "\n".join(list(self._stderr_tail)[-10:])
                raise WorkerError(f"worker {self.script.name} died: {exc}\n{tail}") from exc
        if not resp.get("ok"):
            raise WorkerError(str(resp.get("error", "unknown worker error")))
        return resp, out

    def stop(self, timeout: float = 5.0) -> None:
        if not self.running:
            return
        try:
            self.request({"cmd": "quit"})
        except WorkerError:
            pass
        assert self._proc is not None
        try:
            self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        self._proc = None
