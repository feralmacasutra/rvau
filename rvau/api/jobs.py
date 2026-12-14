"""Background jobs (ingest, build/train) run one at a time on a worker thread.

GPU jobs are serialised on purpose: separation, diarisation and RVC
training each want most of the VRAM. Progress is pushed through the
EventHub as ``{"type": "job", ...}`` events and kept for late subscribers.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from rvau.pipeline.common import CancelToken, IngestCancelled, ProgressFn

log = logging.getLogger("rvau.jobs")

JobState = Literal["queued", "running", "done", "failed", "cancelled"]
JobFn = Callable[["Job", ProgressFn], dict[str, Any]]


@dataclass
class Job:
    id: str
    kind: str
    title: str
    profile_id: str | None = None
    state: JobState = "queued"
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel: CancelToken = field(default_factory=CancelToken, repr=False)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "title": self.title,
                "profile_id": self.profile_id, "state": self.state, "stage": self.stage,
                "progress": round(self.progress, 4), "message": self.message,
                "error": self.error, "result": self.result, "created_at": self.created_at,
                "finished_at": self.finished_at}


class JobManager:
    def __init__(self, publish: Callable[[dict[str, Any]], None], keep: int = 50) -> None:
        self.publish = publish
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._fns: dict[str, JobFn] = {}
        self._q: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True, name="rvau-jobs")
        self._thread.start()

    # ------------------------------------------------------------------ API
    def submit(self, kind: str, title: str, fn: JobFn, profile_id: str | None = None) -> Job:
        job = Job(id=f"job{next(self._ids)}", kind=kind, title=title, profile_id=profile_id)
        with self._lock:
            self._jobs[job.id] = job
            self._fns[job.id] = fn
            self._trim()
        self._emit(job)
        self._q.put(job.id)
        return job

    def get(self, job_id: str) -> Job:
        return self._jobs[job_id]

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at)

    def busy_profile(self, profile_id: str) -> bool:
        return any(j.profile_id == profile_id and j.state in ("queued", "running")
                   for j in self.list())

    def cancel(self, job_id: str) -> Job:
        job = self._jobs[job_id]
        job.cancel.cancel()
        if job.state == "queued":
            job.state = "cancelled"
            job.finished_at = time.time()
            self._emit(job)
        return job

    def shutdown(self) -> None:
        for j in self.list():
            j.cancel.cancel()
        self._q.put(None)
        self._thread.join(timeout=5)

    # ------------------------------------------------------------------ internals
    def _trim(self) -> None:
        done = [j for j in self._jobs.values() if j.state in ("done", "failed", "cancelled")]
        for j in sorted(done, key=lambda j: j.created_at)[: max(0, len(self._jobs) - self.keep)]:
            self._jobs.pop(j.id, None)
            self._fns.pop(j.id, None)

    def _emit(self, job: Job) -> None:
        self.publish({"type": "job", "job": job.to_json()})

    def _run(self) -> None:
        while True:
            job_id = self._q.get()
            if job_id is None:
                return
            job = self._jobs.get(job_id)
            fn = self._fns.pop(job_id, None)
            if job is None or fn is None or job.state != "queued":
                continue
            job.state = "running"
            self._emit(job)
            last = [0.0]

            def progress(stage: str, frac: float, message: str, job: Job = job,
                         last: list[float] = last) -> None:
                job.stage, job.progress, job.message = stage, max(0.0, min(1.0, frac)), message
                now = time.monotonic()
                if now - last[0] >= 0.1 or frac >= 1.0:   # <= 10 updates/s per job
                    last[0] = now
                    self._emit(job)

            try:
                job.result = fn(job, progress) or {}
                job.state = "cancelled" if job.cancel.cancelled else "done"
                if job.state == "done":
                    job.progress = 1.0
            except IngestCancelled:
                job.state = "cancelled"
            except Exception as exc:  # noqa: BLE001 - report every failure to the UI
                log.error("job %s failed:\n%s", job.id, traceback.format_exc())
                job.state = "failed"
                job.error = str(exc) or type(exc).__name__
            job.finished_at = time.time()
            self._emit(job)
