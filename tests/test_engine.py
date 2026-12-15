"""Phase 3 tests: profiles, IPC, GPT-SoVITS stream parsing over real HTTP,
the TTS engine (streaming, interrupt, timbre pipeline), RVC planning, the
engine installer (dry run) and the profile builder with stand-in engines."""

from __future__ import annotations

import io
import json
import sys
import textwrap
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from rvau.config import AppPaths, Settings
from rvau.engine import cloner as cloner_mod
from rvau.engine import engines as engines_mod
from rvau.engine.backends import gpt_sovits as gs
from rvau.engine.backends.rvc import newest_weights, parse_epoch, plan_training
from rvau.engine.backends.worker_client import WorkerError, WorkerProcess
from rvau.engine.tts_engine import TtsEngine, TtsVoiceSettings, chunk_text, split_sentences
from rvau.profiles.schema import BuildState, VoiceProfile
from rvau.profiles.store import ProfileStore

REPO = Path(__file__).resolve().parent.parent


def tone(seconds: float, sr: int, f: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


# ------------------------------------------------------------------ profiles
def test_profile_store_roundtrip(tmp_path: Path) -> None:
    store = ProfileStore(AppPaths(tmp_path))
    p = VoiceProfile(id="me-abc123", name="Me")
    p.rvc.state = BuildState.READY
    store.save(p)
    with store.edit("me-abc123") as q:
        q.tts.rvc_timbre_pass = True
    loaded = store.load("me-abc123")
    assert loaded.rvc.state is BuildState.READY and loaded.tts.rvc_timbre_pass
    assert loaded.live_engine == "rvc"
    (tmp_path / "data" / "voices" / "junk").mkdir()
    (tmp_path / "data" / "voices" / "junk" / "profile.json").write_text("{bad")
    assert [x.id for x in store.list()] == ["me-abc123"]
    with pytest.raises(ValueError):
        VoiceProfile(id="../evil", name="x")
    with pytest.raises(ValueError):
        store.dir_for("..")


# ------------------------------------------------------------------ text chunking
def test_sentence_split_keeps_abbreviations_and_decimals() -> None:
    s = split_sentences("Dr. Smith paid 3.50 dollars. Wow! Really? Yes… ok")
    assert s == ["Dr. Smith paid 3.50 dollars.", "Wow!", "Really?", "Yes…", "ok"]
    assert split_sentences("你好。今天怎么样？") == ["你好。", "今天怎么样？"]


def test_first_chunk_is_short() -> None:
    text = ("Alright everyone, welcome back to the stream, today we are going to try "
            "something completely different. Stay tuned.")
    chunks = chunk_text(text)
    assert len(chunks[0].split()) <= 14
    assert chunks[0].startswith("Alright everyone,")
    assert " ".join(chunks).replace("  ", " ") == text
    long = "word " * 120
    assert all(len(c) <= 180 for c in chunk_text(long))


# ------------------------------------------------------------------ WAV stream parser
def _wav_header(sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"")
    return buf.getvalue()


def test_pcm_stream_parser_handles_arbitrary_splits() -> None:
    sig = tone(0.2, 32_000)
    pcm = (sig * 32767).astype("<i2").tobytes()
    stream = _wav_header(32_000) + pcm
    parser = gs.PcmStreamParser()
    out = []
    rng = np.random.default_rng(1)
    pos = 0
    while pos < len(stream):  # random cuts, including mid-header and mid-sample
        n = int(rng.integers(1, 37))
        out.append(parser.feed(stream[pos:pos + n]))
        pos += n
    y = np.concatenate(out)
    assert parser.sample_rate == 32_000 and y.size == sig.size
    assert np.max(np.abs(y - sig)) < 1e-3


def test_tts_request_mapping() -> None:
    r = gs.TtsRequest("hi", "en", "r.wav", "prompt", "en", speed=2.0, stability=1.0)
    j = r.to_json("v2ProPlus")
    assert j["speed_factor"] == 1.5 and j["top_k"] == 5 and abs(j["temperature"] - 0.6) < 1e-9
    assert j["streaming_mode"] == 3 and j["gpt_streaming"] is True
    assert "gpt_streaming" not in gs.TtsRequest("hi", "en", "r", "p", "en").to_json("v2")


class _FakeTtsHandler(BaseHTTPRequestHandler):
    """Mimics api_v2.py streaming: WAV header, then raw PCM16 in pieces."""

    def log_message(self, *a: object) -> None: ...

    def do_GET(self) -> None:  # health probe
        self.send_response(400)
        self.end_headers()

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("text"):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"message":"text is required"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.end_headers()
        sr = 32_000
        self.wfile.write(_wav_header(sr))
        sig = (tone(0.05 * len(body["text"]), sr) * 32767).astype("<i2").tobytes()
        for i in range(0, len(sig), 3001):  # odd sizes split samples
            self.wfile.write(sig[i:i + 3001])
            self.wfile.flush()
            time.sleep(0.002)


@pytest.fixture()
def fake_tts_server() -> object:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeTtsHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()


class _ExternalServer:
    """GptSovitsServer stand-in pointing at the fake HTTP server."""

    model_version = "v2ProPlus"

    def __init__(self, port: int) -> None:
        self.port = port
        self.running = True

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None: ...


def test_client_streams_over_http(fake_tts_server: object) -> None:
    client = gs.GptSovitsClient(_ExternalServer(fake_tts_server.server_address[1]))  # type: ignore[attr-defined,arg-type]
    req = gs.TtsRequest("hello world!", "en", "r.wav", "p", "en")
    blocks = list(client.stream(req))
    assert len(blocks) > 3 and all(sr == 32_000 for sr, _ in blocks)
    total = sum(b.size for _, b in blocks)
    assert total == int(0.05 * 12 * 32_000)
    with pytest.raises(gs.TtsServerError):
        list(client.stream(gs.TtsRequest("", "en", "r", "p", "en")))
    client.close()


# ------------------------------------------------------------------ TTS engine
class _FakeBackend:
    def __init__(self, sr: int = 32_000, delay: float = 0.0) -> None:
        self.sr = sr
        self.delay = delay
        self.calls: list[str] = []

    def stream(self, text: str, settings: TtsVoiceSettings, cancel: threading.Event):
        self.calls.append(text)
        n = int(0.02 * len(text) * self.sr)
        sig = tone(n / self.sr, self.sr)
        for i in range(0, n, 1600):
            if cancel.is_set():
                return
            time.sleep(self.delay)
            yield self.sr, sig[i:i + 1600]


class _FakeTimbre:
    def __init__(self) -> None:
        self.calls = 0

    def convert(self, audio: np.ndarray, sr: int, pitch: int = 0, index_rate: float = 0.5):
        self.calls += 1
        return audio * 0.5, sr


def _run_engine(engine_kwargs: dict, text: str, settings: TtsVoiceSettings | None = None):
    out: list[np.ndarray] = []
    events: list[tuple[str, int, dict]] = []
    done = threading.Event()

    def on_event(kind: str, uid: int, info: dict) -> None:
        events.append((kind, uid, info))
        if kind in ("finished", "error", "interrupted"):
            done.set()

    eng = TtsEngine(sink=out.append, on_event=on_event, **engine_kwargs)
    eng.speak(text, settings)
    assert done.wait(10)
    eng.close()
    return out, events


def test_engine_streams_and_resamples() -> None:
    backend = _FakeBackend()
    text = "One two three four five six seven eight nine ten eleven twelve. Second sentence here."
    out, events = _run_engine({"backend": backend, "bus_sample_rate": 48_000}, text)
    kinds = [k for k, _, _ in events]
    assert kinds[:3] == ["queued", "started", "first_audio"] and kinds[-1] == "finished"
    assert len(backend.calls) >= 3  # short first chunk + rest
    expected = sum(int(0.02 * len(c) * 32_000) for c in backend.calls) * 1.5
    got = sum(b.size for b in out)
    assert abs(got - expected) < 200  # stateful resampler: no samples lost at block edges


def test_engine_timbre_pipeline_and_pitch() -> None:
    timbre = _FakeTimbre()
    out, events = _run_engine({"backend": _FakeBackend(), "timbre": timbre},
                              "Hello there, friend. How are you?",
                              TtsVoiceSettings(rvc_timbre_pass=True))
    assert timbre.calls == 2 and events[-1][0] == "finished"
    assert max(np.max(np.abs(b)) for b in out) <= 0.17  # RVC stand-in halves the 0.3 level (+ resampler ripple)


def test_engine_interrupt_clears_queue_and_flushes() -> None:
    flushed = threading.Event()
    events: list[str] = []
    eng = TtsEngine(_FakeBackend(delay=0.01), sink=lambda b: None,
                    on_event=lambda k, u, i: events.append(k), on_flush=flushed.set)
    eng.speak("This is a long line that will be cut off before it finishes speaking. " * 3)
    eng.speak("queued line")
    time.sleep(0.15)
    eng.interrupt()
    time.sleep(0.2)
    eng.close()
    assert flushed.is_set() and "interrupted" in events and "dropped" in events
    assert "finished" not in events


# ------------------------------------------------------------------ RVC helpers
def test_rvc_plan_and_parsing(tmp_path: Path) -> None:
    small = plan_training(150, 8.0, "cuda")
    big = plan_training(3600, 24.0, "cuda")
    assert small.batch_size == 8 and big.batch_size == 16
    assert 100 <= big.total_epochs < small.total_epochs <= 800
    assert parse_epoch("rvc | epoch=37 | step=1200 | time=12:00:01") == 37
    assert parse_epoch("Starting training...") is None
    for n in ("rvc_10e_300s.pth", "rvc_200e_6000s.pth", "G_2333333.pth"):
        (tmp_path / n).write_bytes(b"x")
    assert newest_weights(tmp_path, "rvc").name == "rvc_200e_6000s.pth"  # type: ignore[union-attr]


def test_engine_installer_filters_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]
                                              ) -> None:
    text = "numpy==2.4.6\ntorch==2.11.0\nonnxruntime-gpu==1.22.0; sys_platform == 'win32'\nfaiss-cpu\n"
    out = engines_mod.filter_requirements(text)
    assert "numpy==2.4.6" in out and "faiss-cpu" in out
    assert "\ntorch==" not in out and "# managed by RVAU: torch==2.11.0" in out
    mgr = engines_mod.EngineManager(AppPaths(tmp_path), dry_run=True)
    mgr.install_seedvc()
    mgr.install_gptsovits()
    log = capsys.readouterr().out
    assert "seed-vc==0.4.3" in log and "extra-req.txt" in log and "pretrained_models.zip" in log
    assert not any(s.installed for s in mgr.status())
    with pytest.raises(engines_mod.EngineError):
        mgr.require("gpt-sovits")


# ------------------------------------------------------------------ worker IPC
def test_worker_process_roundtrip(tmp_path: Path) -> None:
    script = tmp_path / "echo_worker.py"
    script.write_text(textwrap.dedent("""
        import os, sys
        out = os.fdopen(os.dup(1), "wb", buffering=0); os.dup2(2, 1)
        from rvau.engine import ipc
        while True:
            try:
                h, a = ipc.recv(sys.stdin.buffer)
            except ipc.IpcClosed:
                break
            print("noise on stdout must not corrupt frames")
            if h["cmd"] == "double":
                ipc.send(out, {"ok": True}, a * 2)
            elif h["cmd"] == "quit":
                ipc.send(out, {"ok": True}); break
            else:
                ipc.send(out, {"ok": False, "error": "nope"})
    """))
    w = WorkerProcess(Path(sys.executable), script, tmp_path, REPO)
    x = np.linspace(-1, 1, 48_000, dtype=np.float32)
    _, y = w.request({"cmd": "double"}, x)
    assert y is not None and np.allclose(y, x * 2)
    with pytest.raises(WorkerError, match="nope"):
        w.request({"cmd": "bad"})
    w.stop()
    assert not w.running


def test_worker_request_stream_drains(tmp_path: Path) -> None:
    script = tmp_path / "stream_worker.py"
    script.write_text(textwrap.dedent("""
        import os, sys
        import numpy as np
        out = os.fdopen(os.dup(1), "wb", buffering=0); os.dup2(2, 1)
        from rvau.engine import ipc
        while True:
            try:
                h, _ = ipc.recv(sys.stdin.buffer)
            except ipc.IpcClosed:
                break
            if h["cmd"] == "speak":
                for i in range(5):
                    ipc.send(out, {"ok": True, "sr": 24000, "more": True},
                             np.full(10, i, np.float32))
                ipc.send(out, {"ok": True, "done": True})
            else:
                ipc.send(out, {"ok": True, "pong": True})
    """))
    w = WorkerProcess(Path(sys.executable), script, tmp_path, REPO)
    chunks = [a for _, a in w.request_stream({"cmd": "speak"})]
    assert len(chunks) == 5 and chunks[4] is not None and chunks[4][0] == 4
    gen = w.request_stream({"cmd": "speak"})
    next(gen)
    gen.close()  # stop early: the rest must be drained
    resp, _ = w.request({"cmd": "ping"})
    assert resp.get("pong")
    w.stop()


def test_xtts_language_routing() -> None:
    from rvau.engine.backends.xtts import XTTS_LANGS
    assert XTTS_LANGS["fr"] == "fr" and XTTS_LANGS["zh"] == "zh-cn"
    assert "xx" not in XTTS_LANGS


# ------------------------------------------------------------------ profile builder
def _make_ingested_profile(paths: AppPaths, pid: str, seconds_each: list[float]) -> Path:
    pdir = paths.voices / pid
    wavs = pdir / "dataset" / "wavs"
    wavs.mkdir(parents=True)
    (pdir / "reference").mkdir()
    names = []
    for i, s in enumerate(seconds_each):
        n = f"src00_{i:05d}.wav"
        sf.write(wavs / n, tone(s, 48_000, 200 + 10 * i), 48_000, subtype="PCM_16")
        names.append(n)
    sf.write(pdir / "reference" / "reference.wav", tone(12.0, 48_000), 48_000)
    (pdir / "reference" / "reference.json").write_text(json.dumps({
        "best": {"score": 0.8, "slice_files": [names[0], names[1]]},
        "alternates": [{"score": 0.7, "slice_files": [names[2]]},
                       {"score": 0.6, "slice_files": [names[3]]}]}))
    (pdir / "ingest_manifest.json").write_text(json.dumps({
        "display_name": "Test", "total_speech_s": sum(seconds_each),
        "num_clips": len(seconds_each)}))
    (pdir / "consent.json").write_text("{}")
    return pdir


def test_choose_tts_prompt(tmp_path: Path) -> None:
    pdir = _make_ingested_profile(AppPaths(tmp_path), "v1", [4.0, 9.0, 6.0, 5.0])
    ref = json.loads((pdir / "reference" / "reference.json").read_text())
    prompt, dur, styles = cloner_mod.choose_tts_prompt(pdir, ref)
    assert abs(dur - 9.0) < 0.01 and prompt.name == "tts_prompt.wav"
    assert [s.name for s in styles] == ["style_01.wav", "style_02.wav"]


def test_builder_end_to_end_with_stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = AppPaths(tmp_path)
    paths.ensure()
    pid = "voice-1"
    pdir = _make_ingested_profile(paths, pid, [4.0, 9.0, 6.0, 5.0] * 10)  # 240 s

    from rvau.engine import asr

    class FakeTranscriber:
        def transcribe(self, wav: Path, language: str | None = None) -> asr.Transcript:
            return asr.Transcript("hello this is a test", "en", 0.99, "en")

    monkeypatch.setattr(asr, "ReferenceTranscriber", FakeTranscriber)
    installed = {"gpt-sovits", "applio"}

    def require(self: engines_mod.EngineManager, name: str) -> object:
        if name not in installed:
            raise engines_mod.EngineError(f"{name} not installed")
        return None

    monkeypatch.setattr(engines_mod.EngineManager, "require", require)

    class FakeServer:
        def stop(self) -> None: ...

        def log_tail(self, n: int = 20) -> str:
            return ""

    monkeypatch.setattr(cloner_mod.ProfileBuilder, "_tts_runtime",
                        lambda self, prof, d: (FakeServer(), _FakeBackend()))

    from rvau.engine.backends import rvc as rvc_mod

    def fake_train(self, dataset_dir, out_dir, plan, progress, cancel):
        out_dir.mkdir(parents=True, exist_ok=True)
        for e in (plan.total_epochs // 2, plan.total_epochs):
            progress("rvc:train", e / plan.total_epochs, f"epoch {e}")
        (out_dir / "model.pth").write_bytes(b"w")
        (out_dir / "model.index").write_bytes(b"i")
        return out_dir / "model.pth", out_dir / "model.index"

    class FakeConverter:
        def __init__(self, *a: object) -> None: ...

        def convert(self, audio: np.ndarray, sr: int, **kw: object) -> tuple[np.ndarray, int]:
            return audio * 0.9, sr

        def close(self) -> None: ...

    monkeypatch.setattr(rvc_mod.RvcTrainer, "train", fake_train)
    monkeypatch.setattr(rvc_mod, "RvcConverter", FakeConverter)
    monkeypatch.setattr("rvau.system.hardware.detect_accelerator", lambda prefer=None: type(
        "A", (), {"backend": "cuda", "vram_total_gb": 12.0, "can_train_rvc": True,
                  "device_name": "RTX", "use_fp16": True})())

    stages: list[str] = []
    prof = cloner_mod.ProfileBuilder(paths, Settings(),
                                     progress=lambda s, f, m: stages.append(s)).build(pid)
    assert prof.tts.state is BuildState.READY and prof.tts.reference is not None
    assert prof.tts.reference.transcript == "hello this is a test"
    assert prof.zero_shot.state is BuildState.PENDING  # seed-vc "not installed"
    assert prof.rvc.state is BuildState.READY and prof.rvc.model_file == "rvc/model.pth"
    assert prof.live_engine == "rvc"
    assert (pdir / "tts" / "preview.wav").is_file() and (pdir / "rvc" / "preview_hybrid.wav").is_file()
    assert ProfileStore(paths).load(pid).rvc.index_file == "rvc/model.index"
    assert "rvc:train" in stages and stages[-1] == "done"
