"""RVAU engine process: FastAPI REST + WebSocket event stream.

    python -m rvau.api.server --port 8765 --token <secret>

Binds to 127.0.0.1 only. Every request must carry the session token
(``X-RVAU-Token`` header, or ``?token=`` for the WebSocket and audio file
URLs) so other local programs and web pages cannot drive the voice changer.
The desktop UI generates the token and starts this process itself.

WebSocket ``/ws`` pushes JSON events:

* ``stats``    ~20 Hz while audio runs (meters, latency, gate, playing pads)
* ``job``      ingest / build progress
* ``tts``      queued / started / first_audio / finished / interrupted / error
* ``voice``    voice loading / loaded / failed
* ``library``  the voice library changed
* ``soundboard`` pads changed
* ``log``      warnings worth showing (hotkey conflicts, fallbacks)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import secrets
import shutil
import threading
from collections.abc import AsyncIterator
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from rvau import __version__
from rvau.api.events import EventHub
from rvau.api.jobs import Job, JobManager
from rvau.api.models import (
    AudioSettingsPatch,
    BuildRequest,
    ControlsPatch,
    ExportRequest,
    HfTokenBody,
    HotkeysBody,
    ImportRequest,
    LiveStartRequest,
    LoadVoiceRequest,
    PadExportRequest,
    PadFileRequest,
    PadPatch,
    PadTtsRequest,
    SpeakRequest,
    TtsSettingsBody,
)
from rvau.config import AppPaths, Settings
from rvau.engine.audio_router import DeviceChoice
from rvau.engine.hotkeys import parse_combo
from rvau.engine.session import DEFAULT_HOTKEYS, LiveSession
from rvau.pipeline.common import ProgressFn
from rvau.profiles.schema import VoiceProfile
from rvau.profiles.store import ProfileStore

log = logging.getLogger("rvau.api")

STATS_HZ = 20.0

# Builder stages report 0..1 *within* a stage; map them onto one overall bar.
BUILD_BANDS: dict[str, tuple[float, float]] = {
    "references": (0.00, 0.03), "transcribe": (0.03, 0.08), "zero_shot": (0.08, 0.18),
    "tts": (0.18, 0.28), "rvc": (0.28, 0.98), "done": (1.0, 1.0),
}


def build_fraction(stage: str, frac: float) -> float:
    lo, hi = BUILD_BANDS.get(stage.split(":")[0], (0.0, 1.0))
    return lo + (hi - lo) * max(0.0, min(1.0, frac))


class Engine:
    """Everything the API drives. One per process."""

    def __init__(self, paths: AppPaths | None = None, settings: Settings | None = None,
                 session: LiveSession | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.paths.ensure()
        self.settings = settings or Settings.load(self.paths)
        self.store = ProfileStore(self.paths)
        self.hub = EventHub()
        self.jobs = JobManager(self.hub.publish)
        self.session = session or LiveSession(self.paths, self.settings)
        self.session.add_listener(self._on_session_event)
        self.voice_state: dict[str, Any] = {"state": "none", "profile_id": None, "error": None}
        self._voice_lock = threading.Lock()
        self._settings_lock = threading.Lock()

    def save_settings(self) -> None:
        with self._settings_lock:
            self.settings.save(self.paths)

    # ------------------------------------------------------------------ events
    def _on_session_event(self, src: str, kind: str, uid: int, info: dict[str, object]) -> None:
        self.hub.publish({"type": src, "kind": kind, "uid": uid, "info": _jsonable(info)})

    def log_event(self, level: str, message: str) -> None:
        self.hub.publish({"type": "log", "level": level, "message": message})

    def stats(self) -> dict[str, Any]:
        s = self.session
        snap = s.router.snapshot()
        snap["playing_pads"] = s.soundboard.playing
        snap["profile_id"] = s.profile_id
        snap["engine"] = s.engine_name
        snap["tts_queue"] = [{"uid": u, "text": t} for u, t in
                             (s.tts.queue_snapshot if s.tts is not None else [])]
        snap["latency_budget_ms"] = self.settings.audio.latency_budget_ms
        return snap

    # ------------------------------------------------------------------ library
    def library(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.paths.voices.is_dir():
            return out
        for d in sorted(self.paths.voices.iterdir()):
            if not d.is_dir():
                continue
            entry = self._library_entry(d)
            if entry is not None:
                out.append(entry)
        return out

    def _library_entry(self, d: Path) -> dict[str, Any] | None:
        pid = d.name
        pf, manifest = d / "profile.json", d / "ingest_manifest.json"
        entry: dict[str, Any]
        if pf.is_file():
            try:
                prof = VoiceProfile.model_validate_json(pf.read_text(encoding="utf-8"))
            except ValueError:
                return None
            entry = prof.model_dump(mode="json")
            entry.update(status="built", live_engine=prof.live_engine, tts_ready=prof.tts_ready)
        elif manifest.is_file():
            try:
                m = json.loads(manifest.read_text(encoding="utf-8"))
            except ValueError:
                return None
            entry = {"id": pid, "name": m.get("display_name", pid), "status": "ingested",
                     "dataset_seconds": m.get("total_speech_s", 0.0),
                     "dataset_clips": m.get("num_clips", 0), "live_engine": "none",
                     "tts_ready": False, "warnings": m.get("warnings", [])}
        elif self.jobs.busy_profile(pid):
            entry = {"id": pid, "name": pid, "status": "importing", "live_engine": "none",
                     "tts_ready": False}
        else:
            return None
        consent = d / "consent.json"
        if consent.is_file():
            with contextlib.suppress(ValueError, OSError):
                c = json.loads(consent.read_text(encoding="utf-8"))
                entry["consent"] = {k: c.get(k) for k in
                                    ("relationship", "voice_owner", "acknowledged_at")}
        entry["busy"] = self.jobs.busy_profile(pid)
        entry["loaded"] = pid == self.session.profile_id
        return entry

    def profile_file(self, profile_id: str, rel: str) -> Path:
        try:
            base = self.store.dir_for(profile_id).resolve()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        p = (base / rel).resolve()
        if base not in p.parents or not p.is_file():
            raise HTTPException(404, "file not found")
        return p

    # ------------------------------------------------------------------ jobs
    def submit_import(self, req: ImportRequest) -> Job:
        from rvau.pipeline.consent import ConsentRecord  # noqa: PLC0415

        files = [Path(f).expanduser() for f in req.files]
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise HTTPException(400, f"File(s) not found: {', '.join(missing)}")
        try:
            consent = ConsentRecord.acknowledge(req.consent, req.voice_owner)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        def run(job: Job, progress: ProgressFn) -> dict[str, Any]:
            from rvau.pipeline.ingest import IngestOptions, IngestPipeline  # noqa: PLC0415

            share = 0.35 if req.build_after else 1.0
            opts = IngestOptions(diarize=req.diarize, num_speakers=req.num_speakers,
                                 enrollment_path=Path(req.enrollment_file)
                                 if req.enrollment_file else None)
            from rvau.pipeline.ingest import make_profile_id  # noqa: PLC0415

            pipe = IngestPipeline(self.paths, self.settings, opts, cancel=job.cancel,
                                  progress=lambda s, f, m: progress(f"ingest:{s}", f * share, m))
            pid = make_profile_id(req.name)
            job.profile_id = pid
            try:
                res = pipe.run(req.name, files, consent, profile_id=pid)
            except BaseException:
                # A failed import leaves a half-written folder the library cannot
                # show or delete; remove it (a retry gets a fresh id anyway).
                pdir = self.paths.voices / pid
                if pdir.is_dir() and not (pdir / "ingest_manifest.json").exists():
                    shutil.rmtree(pdir, ignore_errors=True)
                raise
            job.profile_id = res.profile_id
            self.hub.publish({"type": "library"})
            result: dict[str, Any] = {"profile_id": res.profile_id, "clips": res.num_clips,
                                      "speech_s": round(res.total_speech_s, 1),
                                      "warnings": res.warnings}
            if req.build_after:
                prof = self._build(job, res.profile_id,
                                   BuildRequest(train_rvc=req.train_rvc, rvc_epochs=req.rvc_epochs,
                                                language=req.language),
                                   lambda s, f, m: progress(
                                       f"build:{s}", share + (1 - share) * build_fraction(s, f), m))
                result["live_engine"] = prof.live_engine
                result["tts_ready"] = prof.tts_ready
            return result

        return self.jobs.submit("import", f"Import “{req.name}”", run)

    SETUP_TASKS: dict[str, tuple[str, list[str]]] = {
        "engines": ("Install voice engines", ["-m", "rvau.engine.engines", "install", "all"]),
        "ffmpeg": ("Install FFmpeg", ["-m", "rvau.system.fetch"]),
        "vbcable": ("Install VB-Cable", ["-m", "rvau.system.vbcable"]),
    }

    def submit_setup(self, task: str) -> Job:
        """Run an install helper as a child process, streaming its lines as progress."""
        if task not in self.SETUP_TASKS:
            raise HTTPException(404, f"Unknown setup task {task!r}")
        title, args = self.SETUP_TASKS[task]
        if task == "ffmpeg":
            args = [*args, str(self.paths.root)]

        def run(job: Job, progress: ProgressFn) -> dict[str, Any]:
            import subprocess  # noqa: PLC0415
            import sys  # noqa: PLC0415

            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PIP_PROGRESS_BAR": "off",
                   "PYTHONUTF8": "1"}
            proc = subprocess.Popen([sys.executable, *args], cwd=self.paths.root, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", creationflags=flags)
            tail: list[str] = []
            frac = 0.0
            assert proc.stdout is not None
            log_path = self.paths.root / "logs" / f"install-{task}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logf = log_path.open("a", encoding="utf-8")
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                line = line.rstrip()
                if not line:
                    continue
                tail = (tail + [line])[-200:]
                frac += (0.95 - frac) * 0.01   # unknown length: creep towards 95 %
                progress(task, frac, line[-200:])
                if job.cancel.cancelled:
                    proc.terminate()
                    break
            rc = proc.wait()
            logf.close()
            job.cancel.raise_if_cancelled()
            if rc != 0 and not (task == "vbcable" and rc == 1):
                fails = [ln for ln in tail if "FAILED" in ln] or tail[-6:]
                raise RuntimeError(f"{title} failed (exit {rc}). Full log: {log_path}\n"
                                   + "\n".join(fails[-6:]))
            return {"task": task, "exit_code": rc, "log_tail": tail[-8:]}

        return self.jobs.submit("setup", title, run)

    def submit_build(self, profile_id: str, req: BuildRequest) -> Job:
        pdir = self.store.dir_for(profile_id)
        if not (pdir / "ingest_manifest.json").is_file():
            raise HTTPException(404, f"No imported voice named {profile_id!r}")
        if self.jobs.busy_profile(profile_id):
            raise HTTPException(409, "This voice already has a job running.")
        if self.session.profile_id == profile_id:
            raise HTTPException(409, "Unload this voice from the Live rack before rebuilding it.")

        def run(job: Job, progress: ProgressFn) -> dict[str, Any]:
            prof = self._build(job, profile_id, req,
                               lambda s, f, m: progress(f"build:{s}", build_fraction(s, f), m))
            return {"profile_id": profile_id, "live_engine": prof.live_engine,
                    "tts_ready": prof.tts_ready}

        return self.jobs.submit("build", f"Build “{profile_id}”", run, profile_id=profile_id)

    def _build(self, job: Job, profile_id: str, req: BuildRequest,
               progress: ProgressFn) -> VoiceProfile:
        from rvau.engine.cloner import BuildOptions, ProfileBuilder  # noqa: PLC0415

        builder = ProfileBuilder(self.paths, self.settings, progress=progress, cancel=job.cancel)
        try:
            return builder.build(profile_id, BuildOptions(train_rvc=req.train_rvc,
                                                          rvc_epochs=req.rvc_epochs,
                                                          language=req.language,
                                                          previews=req.previews))
        finally:
            self.hub.publish({"type": "library"})

    # ------------------------------------------------------------------ voice
    def load_voice(self, req: LoadVoiceRequest) -> None:
        """Blocking (seconds: model load + warm-up). Called from a worker thread."""
        with self._voice_lock:
            if req.profile_id is None:
                self.session.unload_profile()
                self._set_voice("none", None)
                return
            if self.jobs.busy_profile(req.profile_id):
                raise HTTPException(409, "This voice is still being built.")
            self._set_voice("loading", req.profile_id)
            try:
                self.session.load_profile(req.profile_id, engine=req.engine,
                                          with_tts=req.with_tts)
            except Exception as exc:
                self._set_voice("failed", req.profile_id, str(exc) or type(exc).__name__)
                raise
            self._set_voice("loaded", req.profile_id)
            self.session.start_hotkeys()

    def _set_voice(self, state: str, profile_id: str | None, error: str | None = None) -> None:
        self.voice_state = {"state": state, "profile_id": profile_id, "error": error,
                            "engine": self.session.engine_name,
                            "tts_ready": self.session.tts is not None}
        self.hub.publish({"type": "voice", **self.voice_state})
        self.hub.publish({"type": "library"})

    def require_tts(self) -> Any:
        if self.session.tts is None:
            raise HTTPException(409, "Load a voice with TTS in the Live rack first.")
        return self.session.tts

    def tts_settings(self, body: TtsSettingsBody) -> Any:
        tts = self.require_tts()
        vals = body.model_dump(include={f.name for f in fields(tts.defaults)})
        style = vals.get("style_reference")
        rt = self.session.runtime
        if style and rt is not None and not Path(style).is_absolute():
            p = (rt.dir / style).resolve()
            if rt.dir.resolve() not in p.parents or not p.is_file():
                raise HTTPException(400, f"Style reference not found: {style}")
            vals["style_reference"] = str(p)
        return replace(tts.defaults, **vals)

    def shutdown(self) -> None:
        self.jobs.shutdown()
        self.session.stop()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


def _pad_json(p: Any) -> dict[str, Any]:
    return asdict(p)


# =========================================================================== app
def create_app(engine: Engine, token: str) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine.hub.bind(asyncio.get_running_loop())
        task = asyncio.create_task(_stats_loop(engine))
        engine.session.start_hotkeys()
        for e in engine.session.events.errors:
            engine.log_event("warning", e)
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await asyncio.to_thread(engine.shutdown)

    app = FastAPI(title="RVAU engine", version=__version__, lifespan=lifespan)
    app.state.request_shutdown = None   # set by whoever owns the uvicorn.Server

    def auth(request: Request, token_q: str | None = Query(None, alias="token")) -> None:
        got = request.headers.get("x-rvau-token") or token_q
        if not got or not secrets.compare_digest(got, token):
            raise HTTPException(401, "bad or missing token")

    api = Depends(auth)
    s = engine.session

    # -------------------------------------------------------------- system
    @app.get("/api/health", dependencies=[api])
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "audio_running": s.audio_running,
                "voice": engine.voice_state, "jobs": len(engine.jobs.list())}

    @app.post("/api/shutdown", dependencies=[api])
    def shutdown() -> dict[str, Any]:
        cb = app.state.request_shutdown
        if cb is None:
            raise HTTPException(501, "shutdown not available in this mode")
        cb()
        return {"ok": True}

    @app.get("/api/system/doctor", dependencies=[api])
    def doctor(latency: bool = False) -> list[dict[str, Any]]:
        from rvau.system.doctor import run_all  # noqa: PLC0415

        return [{"name": r.name, "level": r.level.value, "summary": r.summary, "fix": r.fix}
                for r in run_all(latency_test=latency and not s.audio_running)]

    @app.post("/api/system/install/{task}", dependencies=[api])
    def install_task(task: str) -> dict[str, Any]:
        return engine.submit_setup(task).to_json()

    @app.post("/api/system/hf-token", dependencies=[api])
    def set_hf_token(body: HfTokenBody) -> dict[str, Any]:
        try:
            from huggingface_hub import login  # noqa: PLC0415

            login(token=body.token.strip(), add_to_git_credential=False)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(400, f"Token rejected: {exc}") from exc
        return {"ok": True}

    @app.get("/api/devices", dependencies=[api])
    def devices() -> dict[str, Any]:
        from rvau.system import audio_devices  # noqa: PLC0415

        try:
            devs = audio_devices.list_devices()
        except OSError as exc:  # PortAudio missing / audio service down
            raise HTTPException(503, f"Audio system unavailable: {exc}") from exc
        cable = audio_devices.detect_virtual_cable(devs)
        api_name = audio_devices.preferred_host_api()
        return {
            "preferred_host_api": api_name,
            "devices": [{"index": d.index, "name": d.name, "host_api": d.host_api,
                         "input": d.is_input, "output": d.is_output} for d in devs],
            "cable": {"found": cable.found, "driver": cable.driver,
                      "playback": cable.playback_device.name if cable.playback_device else None,
                      "hint": cable.install_hint},
        }

    @app.get("/api/settings", dependencies=[api])
    def get_settings() -> dict[str, Any]:
        return asdict(engine.settings)

    @app.patch("/api/settings/audio", dependencies=[api])
    def patch_audio(body: AudioSettingsPatch) -> dict[str, Any]:
        a = engine.settings.audio
        for k, v in body.model_dump(exclude_unset=True).items():
            setattr(a, k, v)
        engine.save_settings()
        return asdict(a)

    # -------------------------------------------------------------- library
    @app.get("/api/profiles", dependencies=[api])
    def profiles() -> list[dict[str, Any]]:
        return engine.library()

    @app.get("/api/profiles/{profile_id}", dependencies=[api])
    def profile(profile_id: str) -> dict[str, Any]:
        try:
            entry = engine._library_entry(engine.store.dir_for(profile_id))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if entry is None:
            raise HTTPException(404, "no such voice")
        return entry

    @app.get("/api/profiles/{profile_id}/file", dependencies=[api])
    def profile_file(profile_id: str, path: str) -> FileResponse:
        return FileResponse(engine.profile_file(profile_id, path), media_type="audio/wav")

    @app.delete("/api/profiles/{profile_id}", dependencies=[api])
    def delete_profile(profile_id: str) -> dict[str, Any]:
        if s.profile_id == profile_id:
            raise HTTPException(409, "Unload this voice first.")
        if engine.jobs.busy_profile(profile_id):
            raise HTTPException(409, "This voice has a job running.")
        engine.store.delete(profile_id)
        engine.hub.publish({"type": "library"})
        return {"ok": True}

    @app.post("/api/profiles/import", dependencies=[api])
    def import_voice(req: ImportRequest) -> dict[str, Any]:
        return engine.submit_import(req).to_json()

    @app.post("/api/profiles/{profile_id}/build", dependencies=[api])
    def build(profile_id: str, req: BuildRequest) -> dict[str, Any]:
        return engine.submit_build(profile_id, req).to_json()

    @app.get("/api/jobs", dependencies=[api])
    def jobs() -> list[dict[str, Any]]:
        return [j.to_json() for j in engine.jobs.list()]

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[api])
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return engine.jobs.cancel(job_id).to_json()
        except KeyError as exc:
            raise HTTPException(404, "no such job") from exc

    # -------------------------------------------------------------- live
    @app.get("/api/live", dependencies=[api])
    def live_state() -> dict[str, Any]:
        return {"running": s.audio_running, "voice": engine.voice_state,
                "controls": asdict(s.router.controls), "stats": engine.stats()}

    @app.post("/api/live/start", dependencies=[api])
    def live_start(req: LiveStartRequest) -> dict[str, Any]:
        if req.profile_id and req.profile_id != s.profile_id:
            engine.load_voice(LoadVoiceRequest(profile_id=req.profile_id, engine=req.engine))
        try:
            s.start_audio(DeviceChoice(req.input, req.cable, req.monitor))
        except Exception as exc:  # noqa: BLE001 - device errors go to the user verbatim
            raise HTTPException(400, f"Could not open audio devices: {exc}") from exc
        a = engine.settings.audio
        a.input_device = None if isinstance(req.input, int) else req.input
        a.virtual_cable_device = None if isinstance(req.cable, int) else req.cable
        a.monitor_device = None if isinstance(req.monitor, int) else req.monitor
        engine.save_settings()
        return {"running": True, "devices": s.router.stats.devices}

    @app.post("/api/live/stop", dependencies=[api])
    def live_stop() -> dict[str, Any]:
        s.stop_audio()
        return {"running": False}

    @app.post("/api/live/voice", dependencies=[api])
    def live_voice(req: LoadVoiceRequest) -> dict[str, Any]:
        engine.load_voice(req)
        return engine.voice_state

    @app.get("/api/live/controls", dependencies=[api])
    def get_controls() -> dict[str, Any]:
        return asdict(s.router.controls)

    @app.patch("/api/live/controls", dependencies=[api])
    def patch_controls(body: ControlsPatch) -> dict[str, Any]:
        c = s.router.controls
        for k, v in body.model_dump(exclude_unset=True, exclude_none=True).items():
            setattr(c, k, v)
        return asdict(c)

    @app.get("/api/live/stats", dependencies=[api])
    def stats() -> dict[str, Any]:
        return engine.stats()

    # -------------------------------------------------------------- TTS
    @app.post("/api/tts/speak", dependencies=[api])
    def speak(req: SpeakRequest) -> dict[str, Any]:
        tts = engine.require_tts()
        uid = tts.speak(req.text, engine.tts_settings(req))
        return {"uid": uid}

    @app.post("/api/tts/stop", dependencies=[api])
    def tts_stop() -> dict[str, Any]:
        s.stop_speech()
        return {"ok": True}

    @app.get("/api/tts/queue", dependencies=[api])
    def tts_queue() -> list[dict[str, Any]]:
        tts = s.tts
        return [{"uid": u, "text": t} for u, t in (tts.queue_snapshot if tts else [])]

    @app.post("/api/tts/export", dependencies=[api])
    def tts_export(req: ExportRequest) -> dict[str, Any]:
        tts = engine.require_tts()
        dest = Path(req.dest).expanduser()
        if dest.suffix.lower() != ".wav":
            dest = dest.with_suffix(".wav")
        tts.render_to_file(req.text, dest, engine.tts_settings(req))
        return {"path": str(dest)}

    # -------------------------------------------------------------- soundboard
    def board_changed() -> None:
        s.apply_hotkeys()
        engine.hub.publish({"type": "soundboard"})

    @app.get("/api/soundboard", dependencies=[api])
    def board() -> list[dict[str, Any]]:
        return [_pad_json(p) for p in s.soundboard.pads]

    @app.post("/api/soundboard/file", dependencies=[api])
    def board_add_file(req: PadFileRequest) -> dict[str, Any]:
        src = Path(req.path).expanduser()
        if not src.is_file():
            raise HTTPException(400, f"File not found: {src}")
        try:
            pad = s.soundboard.add_file(src, req.label, req.hotkey, req.mode)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        board_changed()
        return _pad_json(pad)

    @app.post("/api/soundboard/tts", dependencies=[api])
    def board_add_tts(req: PadTtsRequest) -> dict[str, Any]:
        tts = engine.require_tts()
        pad = s.soundboard.add_tts(req.text, tts, req.label, req.hotkey,
                                   profile_id=s.profile_id, settings=engine.tts_settings(req))
        board_changed()
        return _pad_json(pad)

    @app.patch("/api/soundboard/{pad_id}", dependencies=[api])
    def board_update(pad_id: str, body: PadPatch) -> dict[str, Any]:
        vals = body.model_dump(exclude_unset=True, exclude_none=True, exclude={"clear_hotkey"})
        if body.clear_hotkey:
            vals["hotkey"] = None
        try:
            old = s.soundboard.get(pad_id).hotkey
            if vals.get("hotkey"):
                parse_combo(vals["hotkey"])          # ValueError -> 400
            pad = s.soundboard.update(pad_id, **vals)
            if vals.get("hotkey"):
                s.apply_hotkeys()
                if f"pad:{pad_id}" not in s.hotkeys.bindings.values():
                    s.soundboard.update(pad_id, hotkey=old)
                    s.apply_hotkeys()
                    raise ValueError(f"{vals['hotkey']} is already used by another action.")
        except KeyError as exc:
            raise HTTPException(404, "no such pad") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        board_changed()
        return _pad_json(pad)

    @app.delete("/api/soundboard/{pad_id}", dependencies=[api])
    def board_remove(pad_id: str) -> dict[str, Any]:
        s.soundboard.remove(pad_id)
        board_changed()
        return {"ok": True}

    @app.post("/api/soundboard/{pad_id}/trigger", dependencies=[api])
    def board_trigger(pad_id: str) -> dict[str, Any]:
        try:
            s.soundboard.trigger(pad_id)
        except KeyError as exc:
            raise HTTPException(404, "no such pad") from exc
        return {"ok": True}

    @app.post("/api/soundboard/stop", dependencies=[api])
    def board_stop() -> dict[str, Any]:
        s.soundboard.stop_all()
        return {"ok": True}

    @app.post("/api/soundboard/{pad_id}/export", dependencies=[api])
    def board_export(pad_id: str, req: PadExportRequest) -> dict[str, Any]:
        try:
            dest = s.soundboard.export_wav(pad_id, Path(req.dest).expanduser())
        except KeyError as exc:
            raise HTTPException(404, "no such pad") from exc
        return {"path": str(dest)}

    # -------------------------------------------------------------- hotkeys
    @app.get("/api/hotkeys", dependencies=[api])
    def hotkeys() -> dict[str, Any]:
        return {"bindings": s.hotkeys.bindings, "defaults": DEFAULT_HOTKEYS,
                "custom": s.extra_hotkeys, "active": s._hotkeys_on,
                "errors": s.events.errors[-10:]}

    @app.put("/api/hotkeys", dependencies=[api])
    def set_hotkeys(body: HotkeysBody) -> dict[str, Any]:
        try:
            s.set_extra_hotkeys(body.bindings)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"bindings": s.hotkeys.bindings}

    @app.post("/api/actions/{action:path}", dependencies=[api])
    def action(action: str) -> dict[str, Any]:
        try:
            s.handle_action(action)
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True}

    # -------------------------------------------------------------- websocket
    @app.websocket("/ws")
    async def ws(websocket: WebSocket, token_q: str | None = Query(None, alias="token")) -> None:
        if not token_q or not secrets.compare_digest(token_q, token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        q = engine.hub.subscribe()
        try:
            await websocket.send_json({"type": "hello", "version": __version__,
                                       "voice": engine.voice_state,
                                       "jobs": [j.to_json() for j in engine.jobs.list()]})
            while True:
                event = await q.get()
                await websocket.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.hub.unsubscribe(q)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"detail": str(exc) or type(exc).__name__}, status_code=500)

    return app


async def _stats_loop(engine: Engine) -> None:
    """Push meters while audio runs (20 Hz) and a heartbeat otherwise (2 Hz)."""
    idle_div = 0
    reported_errors = 0
    while True:
        await asyncio.sleep(1.0 / STATS_HZ)
        st = engine.session.router.stats
        if st.vc_errors != reported_errors:
            if st.vc_errors > reported_errors and (reported_errors == 0 or st.vc_errors % 20 == 0):
                engine.log_event("error", st.last_error)
            reported_errors = st.vc_errors
        if engine.hub.client_count == 0:
            continue
        running = engine.session.audio_running
        idle_div = (idle_div + 1) % 10
        if running or idle_div == 0 or engine.session.soundboard.playing:
            try:
                engine.hub.publish({"type": "stats", **engine.stats()})
            except Exception:  # noqa: BLE001 - never kill the loop over a meter frame
                log.exception("stats snapshot failed")


# =========================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=os.environ.get("RVAU_TOKEN"),
                    help="shared secret (default: $RVAU_TOKEN, else a random one is printed)")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        ap.error("the engine only listens on this computer (127.0.0.1)")
    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = args.token or secrets.token_urlsafe(24)
    if not args.token:
        print(f"token: {token}", flush=True)

    import uvicorn  # noqa: PLC0415

    engine = Engine()
    app = create_app(engine, token)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level=args.log_level,
                            ws_ping_interval=20, ws_ping_timeout=20)
    server = uvicorn.Server(config)
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    server.run()
    return 0


def run_in_thread(engine: Engine, token: str, port: int) -> tuple[Any, threading.Thread]:
    """Start the API in-process on a background thread (tests, --single-process)."""
    import uvicorn  # noqa: PLC0415

    app = create_app(engine, token)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="warning"))
    app.state.request_shutdown = lambda: setattr(server, "should_exit", True)
    t = threading.Thread(target=server.run, daemon=True, name="rvau-api")
    t.start()
    return server, t


if __name__ == "__main__":
    raise SystemExit(main())
