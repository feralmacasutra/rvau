"""Phase 5 engine API tests (FastAPI TestClient, fakes instead of models/devices)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from rvau.api.jobs import JobManager
from rvau.api.server import Engine, build_fraction, create_app
from rvau.config import AppPaths
from rvau.profiles.schema import BuildState, VoiceProfile

TOKEN = "test-token-123"
H = {"X-RVAU-Token": TOKEN}


@dataclass
class _Settings:
    speed: float = 1.0
    pitch_semitones: int = 0
    stability: float = 0.5
    style_reference: str | None = None
    seed: int = -1
    latency_mode: str = "fast"
    rvc_timbre_pass: bool = False
    rvc_index_rate: float = 0.5


class FakeTts:
    def __init__(self) -> None:
        self.defaults = _Settings()
        self.spoken: list[tuple[str, Any]] = []
        self.queue_snapshot: list[tuple[int, str]] = []

    def speak(self, text: str, settings: Any = None) -> int:
        self.spoken.append((text, settings))
        return len(self.spoken)

    def interrupt(self) -> None:
        self.spoken.append(("<stop>", None))

    def render(self, text: str, settings: Any = None) -> np.ndarray:
        return np.full(4800, 0.1, dtype=np.float32)

    def render_to_file(self, text: str, path: Path, settings: Any = None) -> Path:
        sf.write(path, self.render(text), 48_000)
        return path

    def close(self) -> None: ...


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("RVAU_HOME", str(tmp_path))
    paths = AppPaths.default()
    engine = Engine(paths)
    app = create_app(engine, TOKEN)
    with TestClient(app) as client:
        yield client, engine, paths


def _make_built(paths: AppPaths, pid: str = "alice") -> Path:
    d = paths.voices / pid
    (d / "tts").mkdir(parents=True)
    sf.write(d / "tts" / "preview.wav", np.zeros(4800, dtype=np.float32), 48_000)
    (d / "styles").mkdir()
    sf.write(d / "styles" / "happy.wav", np.zeros(4800, dtype=np.float32), 48_000)
    p = VoiceProfile(id=pid, name="Alice")
    p.zero_shot.state = BuildState.READY
    p.tts.state = BuildState.READY
    p.tts.preview_file = "tts/preview.wav"
    (d / "profile.json").write_text(p.model_dump_json(), encoding="utf-8")
    (d / "consent.json").write_text(json.dumps({"relationship": "self",
                                                "acknowledged_at": "2026-12-14T00:00:00"}))
    (d / "ingest_manifest.json").write_text(json.dumps({"display_name": "Alice"}))
    return d


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        jobs = {j["id"]: j for j in client.get("/api/jobs", headers=H).json()}
        if jobs[job_id]["state"] in ("done", "failed", "cancelled"):
            return jobs[job_id]
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_auth_and_health(env: Any) -> None:
    client, _engine, _paths = env
    assert client.get("/api/health").status_code == 401
    assert client.get("/api/health", headers={"X-RVAU-Token": "nope"}).status_code == 401
    r = client.get("/api/health", headers=H).json()
    assert r["ok"] and r["audio_running"] is False
    assert client.get(f"/api/health?token={TOKEN}").status_code == 200


def test_library_listing_and_files(env: Any) -> None:
    client, _engine, paths = env
    _make_built(paths)
    draft = paths.voices / "bob"
    draft.mkdir()
    (draft / "ingest_manifest.json").write_text(json.dumps(
        {"display_name": "Bob", "total_speech_s": 42.0, "num_clips": 7, "warnings": ["short"]}))
    (paths.voices / "junk").mkdir()
    lib = {p["id"]: p for p in client.get("/api/profiles", headers=H).json()}
    assert set(lib) == {"alice", "bob"}
    assert lib["alice"]["status"] == "built" and lib["alice"]["live_engine"] == "seed-vc"
    assert lib["alice"]["tts_ready"] is False  # no reference clip
    assert lib["alice"]["consent"]["relationship"] == "self"
    assert lib["bob"]["status"] == "ingested" and lib["bob"]["dataset_clips"] == 7

    ok = client.get(f"/api/profiles/alice/file?path=tts/preview.wav&token={TOKEN}")
    assert ok.status_code == 200 and ok.content[:4] == b"RIFF"
    bad = client.get(f"/api/profiles/alice/file?path=../bob/ingest_manifest.json&token={TOKEN}")
    assert bad.status_code == 404
    assert client.get("/api/profiles/nobody", headers=H).status_code == 404

    assert client.delete("/api/profiles/bob", headers=H).status_code == 200
    assert not draft.exists()


def test_import_validation(env: Any, tmp_path: Path) -> None:
    client, _engine, _paths = env
    wav = tmp_path / "me.wav"
    sf.write(wav, np.zeros(480, dtype=np.float32), 48_000)
    base = {"name": "Me", "files": [str(wav)], "consent": "self", "consent_confirmed": True}
    r = client.post("/api/profiles/import", headers=H, json={**base, "consent_confirmed": False})
    assert r.status_code == 422 and "right to use" in r.text
    r = client.post("/api/profiles/import", headers=H,
                    json={**base, "files": [str(tmp_path / "missing.wav")]})
    assert r.status_code == 400 and "not found" in r.json()["detail"]
    r = client.post("/api/profiles/import", headers=H, json={**base, "consent": "authorized"})
    assert r.status_code == 400 and "Name the person" in r.json()["detail"]


def test_import_and_build_job(env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, engine, paths = env
    wav = tmp_path / "me.wav"
    sf.write(wav, np.zeros(480, dtype=np.float32), 48_000)
    calls: dict[str, Any] = {}

    class FakeIngest:
        def __init__(self, paths: Any, settings: Any, options: Any, progress: Any,
                     cancel: Any) -> None:
            self.progress, calls["options"] = progress, options

        def run(self, name: str, files: list[Path], consent: Any,
                profile_id: str | None = None) -> Any:
            calls["consent"] = consent
            self.progress("separate", 0.5, "separating")
            d = paths.voices / "me"
            d.mkdir(parents=True, exist_ok=True)
            (d / "ingest_manifest.json").write_text(json.dumps({"display_name": name}))
            from rvau.pipeline.ingest import IngestResult

            return IngestResult("me", d, 12, 300.0, None, ["zero_shot", "rvc"], [], 0.1)

    class FakeBuilder:
        def __init__(self, paths: Any, settings: Any, progress: Any, cancel: Any) -> None:
            self.progress = progress

        def build(self, pid: str, opts: Any) -> VoiceProfile:
            calls["build_opts"] = opts
            self.progress("rvc:train", 0.5, "epoch 5/10")
            p = VoiceProfile(id=pid, name="Me")
            p.rvc.state = BuildState.READY
            (paths.voices / pid / "profile.json").write_text(p.model_dump_json())
            return p

    monkeypatch.setattr("rvau.pipeline.ingest.IngestPipeline", FakeIngest)
    monkeypatch.setattr("rvau.engine.cloner.ProfileBuilder", FakeBuilder)
    seen: list[dict[str, Any]] = []
    orig = engine.jobs.publish
    engine.jobs.publish = lambda ev: (seen.append(ev), orig(ev))  # type: ignore[assignment]

    r = client.post("/api/profiles/import", headers=H, json={
        "name": "Me", "files": [str(wav)], "consent": "self", "consent_confirmed": True,
        "num_speakers": 2, "train_rvc": "yes", "rvc_epochs": 10})
    assert r.status_code == 200
    job = _wait_job(client, r.json()["id"])
    assert job["state"] == "done", job
    assert job["result"]["live_engine"] == "rvc" and job["result"]["clips"] == 12
    assert calls["consent"].relationship == "self"
    assert calls["options"].num_speakers == 2
    assert calls["build_opts"].train_rvc == "yes" and calls["build_opts"].rvc_epochs == 10
    progress = [e["job"]["progress"] for e in seen if e["job"]["state"] == "running"]
    assert progress == sorted(progress)              # one monotonic bar across both stages

    lib = client.get("/api/profiles", headers=H).json()
    assert lib[0]["id"] == "me" and lib[0]["live_engine"] == "rvc"

    r = client.post("/api/profiles/me/build", headers=H, json={"train_rvc": "no"})
    assert _wait_job(client, r.json()["id"])["state"] == "done"
    assert client.post("/api/profiles/nobody/build", headers=H, json={}).status_code == 404


def test_job_cancel_and_failure() -> None:
    events: list[dict[str, Any]] = []
    jm = JobManager(events.append)

    def slow(job: Any, progress: Any) -> dict[str, Any]:
        for _ in range(200):
            job.cancel.raise_if_cancelled()
            time.sleep(0.005)
        return {}

    def boom(job: Any, progress: Any) -> dict[str, Any]:
        raise RuntimeError("out of VRAM")

    a = jm.submit("x", "slow", slow, profile_id="p")
    b = jm.submit("x", "queued", slow)
    c = jm.submit("x", "boom", boom)
    assert jm.busy_profile("p")
    time.sleep(0.05)
    jm.cancel(b.id)
    jm.cancel(a.id)
    t0 = time.monotonic()
    while c.state not in ("failed", "done") and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    assert a.state == "cancelled" and b.state == "cancelled"
    assert c.state == "failed" and c.error == "out of VRAM"
    assert not jm.busy_profile("p")
    jm.shutdown()


def test_build_fraction_bands() -> None:
    assert build_fraction("references", 0) == 0.0
    assert build_fraction("rvc:train", 0.5) == pytest.approx(0.63)
    assert build_fraction("done", 1) == 1.0
    assert build_fraction("tts", 1) <= build_fraction("rvc", 0)


def test_live_controls_voice_and_tts(env: Any, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    client, engine, paths = env
    d = _make_built(paths)
    s = engine.session
    tts = FakeTts()

    def fake_load(pid: str, engine: str | None = None, with_tts: bool = True) -> None:
        s.tts, s.profile_id, s.engine_name = tts, pid, "seed-vc"
        s.runtime = type("RT", (), {"dir": d, "close": lambda self: None})()

    monkeypatch.setattr(s, "load_profile", fake_load)

    r = client.patch("/api/live/controls", headers=H, json={"pitch": 13})
    assert r.status_code == 422
    r = client.patch("/api/live/controls", headers=H, json={"pitch": 5, "bypass": True})
    assert r.json()["pitch"] == 5 and s.router.controls.bypass is True

    assert client.post("/api/tts/speak", headers=H, json={"text": "hi"}).status_code == 409
    r = client.post("/api/live/voice", headers=H, json={"profile_id": "alice"})
    assert r.json()["state"] == "loaded"
    r = client.post("/api/tts/speak", headers=H, json={
        "text": "hello", "speed": 1.2, "style_reference": "styles/happy.wav"})
    assert r.status_code == 200
    text, st = tts.spoken[-1]
    assert text == "hello" and st.speed == 1.2
    assert st.style_reference == str((d / "styles" / "happy.wav").resolve())
    r = client.post("/api/tts/speak", headers=H, json={"text": "x",
                                                     "style_reference": "../../etc/passwd"})
    assert r.status_code == 400
    assert client.post("/api/tts/speak", headers=H,
                       json={"text": "x", "speed": 3}).status_code == 422
    client.post("/api/tts/stop", headers=H)
    assert tts.spoken[-1][0] == "<stop>"
    out = tmp_path / "line"
    r = client.post("/api/tts/export", headers=H, json={"text": "save me", "dest": str(out)})
    assert Path(r.json()["path"]).suffix == ".wav" and Path(r.json()["path"]).is_file()

    st = client.get("/api/live/stats", headers=H).json()
    assert st["profile_id"] == "alice" and st["engine"] == "seed-vc" and "latency_ms" in st
    assert client.delete("/api/profiles/alice", headers=H).status_code == 409
    r = client.post("/api/live/voice", headers=H, json={"profile_id": None})
    assert r.json()["state"] == "none" and s.tts is None


def test_soundboard_and_hotkeys(env: Any, tmp_path: Path) -> None:
    client, engine, _paths = env
    wav = tmp_path / "horn.wav"
    sf.write(wav, np.full(4800, 0.2, dtype=np.float32), 44_100)
    r = client.post("/api/soundboard/file", headers=H, json={"path": str(wav), "label": "Horn"})
    assert r.status_code == 200
    pad = r.json()
    b = client.get("/api/hotkeys", headers=H).json()["bindings"]
    assert b["F1"] == f"pad:{pad['id']}" and b["F9"] == "tts:stop"

    r = client.patch(f"/api/soundboard/{pad['id']}", headers=H,
                     json={"hotkey": "Ctrl+Num1", "color": "#ff0000", "mode": "toggle"})
    assert r.status_code == 200 and r.json()["mode"] == "toggle"
    assert client.patch(f"/api/soundboard/{pad['id']}", headers=H,
                        json={"hotkey": "Hyper+Q"}).status_code == 400
    assert engine.session.soundboard.get(pad["id"]).hotkey == "Ctrl+Num1"   # rolled back
    assert client.patch(f"/api/soundboard/{pad['id']}", headers=H,
                        json={"color": "red"}).status_code == 422

    assert client.post(f"/api/soundboard/{pad['id']}/trigger", headers=H).status_code == 200
    engine.session.soundboard.mix_into(np.zeros(10, dtype=np.float32))
    assert engine.stats()["playing_pads"] == [pad["id"]]
    assert client.post("/api/soundboard/nope/trigger", headers=H).status_code == 404
    r = client.post(f"/api/soundboard/{pad['id']}/export", headers=H,
                    json={"dest": str(tmp_path / "x" / "h.wav")})
    assert Path(r.json()["path"]).is_file()

    r = client.put("/api/hotkeys", headers=H, json={"bindings": {"F5": "tts:stop"}})
    b = r.json()["bindings"]
    assert b["F5"] == "tts:stop" and "F9" not in b
    assert json.loads(engine.session.hotkeys_file.read_text()) == {"F5": "tts:stop"}
    assert client.put("/api/hotkeys", headers=H,
                      json={"bindings": {"PageUp": "tts:stop"}}).status_code == 400
    assert client.post("/api/actions/vc:live", headers=H).status_code == 200
    assert engine.session.router.controls.live_enabled is False
    assert client.post("/api/actions/bogus", headers=H).status_code == 400

    assert client.delete(f"/api/soundboard/{pad['id']}", headers=H).status_code == 200
    assert client.get("/api/soundboard", headers=H).json() == []


def test_websocket_events(env: Any) -> None:
    client, engine, _paths = env
    with pytest.raises(Exception):  # noqa: B017 - starlette raises on a refused socket
        with client.websocket_connect("/ws?token=wrong") as ws:
            ws.receive_json()
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello" and hello["voice"]["state"] == "none"
        engine.hub.publish({"type": "library"})
        for _ in range(50):
            ev = ws.receive_json()
            if ev["type"] == "library":
                break
        else:
            raise AssertionError("no library event")
        ev = ws.receive_json()          # heartbeat stats frame (2 Hz when idle)
        while ev["type"] != "stats":
            ev = ws.receive_json()
        assert "input_db" in ev and ev["running"] is False


def test_settings_patch(env: Any) -> None:
    client, engine, paths = env
    r = client.patch("/api/settings/audio", headers=H, json={"vc_block_ms": 60})
    assert r.json()["vc_block_ms"] == 60
    saved = json.loads(paths.settings_file.read_text())
    assert saved["audio"]["vc_block_ms"] == 60
    assert client.patch("/api/settings/audio", headers=H,
                        json={"vc_block_ms": 5}).status_code == 422
