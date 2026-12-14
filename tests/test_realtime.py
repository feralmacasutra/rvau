"""Phase 4 tests: ring buffer, SOLA, gate, router mixing, soundboard, hotkeys, session."""

from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from rvau.config import AudioSettings
from rvau.engine.audio_router import AudioRouter, db_to_gain, soft_limit
from rvau.engine.hotkeys import HotkeyManager, parse_combo
from rvau.engine.ringbuffer import RingBuffer
from rvau.engine.sola import LiveConfig, LiveConverter, PassthroughModel, SolaStream
from rvau.engine.soundboard import Soundboard

SR = 48_000


# ------------------------------------------------------------------ ring buffer
def test_ringbuffer_wrap_overflow_underrun_clear_skip() -> None:
    rb = RingBuffer(10)
    assert rb.write(np.arange(7)) == 7
    assert np.array_equal(rb.read(5), np.arange(5))
    assert rb.write(np.arange(7, 15)) == 8          # wraps around the end
    assert rb.fill == 10 and rb.free == 0
    assert rb.write(np.ones(3)) == 0 and rb.overflows == 3
    assert np.array_equal(rb.read_exact(10), np.arange(5, 15))
    assert rb.read_exact(1) is None
    out = rb.read(4)                                # underrun pads with zeros
    assert rb.underruns == 1 and not out.any()

    rb.write(np.arange(6))
    rb.write(np.arange(6, 12), drop_oldest=True)    # keeps the newest 10
    assert np.array_equal(rb.read_exact(10), np.arange(2, 12))

    rb.write(np.arange(8))
    rb.request_skip(3)
    assert np.array_equal(rb.read_exact(2), np.array([3, 4], dtype=np.float32))
    rb.request_clear()
    assert rb.read_exact(1) is None and rb.fill == 0
    assert rb.discard(5) == 0


def test_ringbuffer_threaded_stress_preserves_order() -> None:
    rb = RingBuffer(997)  # prime capacity -> every wrap position exercised
    total = 200_000
    src = np.arange(total, dtype=np.float32) % 4096
    got: list[np.ndarray] = []

    def producer() -> None:
        i = 0
        rng = np.random.default_rng(1)
        while i < total:
            n = int(rng.integers(1, 300))
            w = rb.write(src[i:i + n])
            i += w
            if w == 0:
                time.sleep(0)

    def consumer() -> None:
        n_got = 0
        rng = np.random.default_rng(2)
        while n_got < total:
            want = min(int(rng.integers(1, 300)), total - n_got)
            x = rb.read_exact(want)
            if x is None:
                time.sleep(0)
                continue
            got.append(x)
            n_got += x.size

    threads = [threading.Thread(target=producer), threading.Thread(target=consumer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert np.array_equal(np.concatenate(got), src)


# ------------------------------------------------------------------ SOLA
def _stream(conv: LiveConverter, x: np.ndarray) -> np.ndarray:
    b = conv.block
    return np.concatenate([conv.process(x[i:i + b])[0] for i in range(0, x.size - b + 1, b)])


def test_sola_passthrough_is_exact_delay() -> None:
    cfg = LiveConfig(block_ms=80, extra_ms=100, crossfade_ms=20, search_ms=12, gate_db=-120)
    conv = LiveConverter(PassthroughModel(), cfg)
    x = (np.random.default_rng(0).standard_normal(SR * 2) * 0.1).astype(np.float32)
    y = _stream(conv, x)
    delay = conv.sola.crossfade + conv.sola.search
    assert cfg.algorithmic_latency_ms == pytest.approx(112.0)
    # After the onset fade, output == input delayed by crossfade + search.
    start = conv.block
    np.testing.assert_allclose(y[start:], x[start - delay: y.size - delay], atol=1e-5)
    assert conv.sola.last_offset == 0


class _JitterModel(PassthroughModel):
    """Passthrough whose output window is randomly shifted by up to 'jit' samples,
    like a vocoder whose phase drifts between calls."""

    def __init__(self, jit: int) -> None:
        super().__init__()
        self.jit = jit
        self.rng = np.random.default_rng(5)

    def realloc(self, block: int, extra: int, crossfade: int, search: int) -> None:
        super().realloc(block, extra, crossfade, search)
        self._need_j = self._need + self.jit

    def infer(self, block: np.ndarray) -> np.ndarray:
        super().infer(block)
        j = int(self.rng.integers(0, self.jit + 1))
        end = self._hist.size - j
        return self._hist[end - self._need: end].copy()


def test_sola_aligns_jittered_model_without_clicks() -> None:
    cfg = LiveConfig(block_ms=40, extra_ms=100, crossfade_ms=10, search_ms=10, gate_db=-120)
    conv = LiveConverter(_JitterModel(jit=200), cfg)
    t = np.arange(SR * 2) / SR
    x = (0.5 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 523 * t)).astype(np.float32)
    y = _stream(conv, x)[conv.block:]
    # SOLA should find the matching phase, so no sample-to-sample jumps
    # bigger than the signal's own maximum slope (plus a little).
    max_slope = float(np.max(np.abs(np.diff(x))))
    assert float(np.max(np.abs(np.diff(y)))) < max_slope * 1.5
    # And the level is preserved (no comb-filter cancellation).
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=0.05)


def test_sola_onset_fade_and_tail_drain() -> None:
    s = SolaStream(block=480, crossfade=96, search=48)
    a = np.ones(s.needed, dtype=np.float32)
    out = s.process(a)
    assert out[0] == 0.0 and out[-1] == 1.0 and np.all(np.diff(out[:96]) >= 0)
    tail = s.silence()
    assert tail[0] == pytest.approx(1.0) and tail[95] == pytest.approx(0.0, abs=1e-6)
    assert not tail[96:].any()
    assert not s.silence().any() and not s.sola_buffer.any()


class _CountingModel(PassthroughModel):
    def __init__(self) -> None:
        super().__init__()
        self.resets = 0
        self.calls = 0

    def infer(self, block: np.ndarray) -> np.ndarray:
        self.calls += 1
        return super().infer(block)

    def reset_context(self) -> None:
        self.resets += 1
        super().reset_context()


def test_gate_hold_and_reset() -> None:
    m = _CountingModel()
    cfg = LiveConfig(block_ms=50, gate_db=-40, gate_hold_ms=100)
    conv = LiveConverter(m, cfg)
    b = conv.block
    loud = np.full(b, 0.1, dtype=np.float32)
    quiet = np.zeros(b, dtype=np.float32)
    assert conv.process(quiet)[1].gate_open is False and m.calls == 0
    assert conv.process(loud)[1].gate_open
    assert conv.process(quiet)[1].gate_open          # hold: 100 ms = 2 blocks
    assert conv.process(quiet)[1].gate_open is False
    assert m.resets == 1 and m.calls == 2
    with pytest.raises(ValueError):
        conv.process(np.zeros(b + 1, dtype=np.float32))


def test_block_rounding() -> None:
    assert LiveConfig(block_ms=85).block == 3840      # 80 ms, multiple of 10 ms
    assert LiveConfig(block_ms=3).block == 480


# ------------------------------------------------------------------ router
def _router(board: Soundboard | None = None, block_ms: float = 20) -> AudioRouter:
    r = AudioRouter(AudioSettings(), board)
    conv = LiveConverter(PassthroughModel(), LiveConfig(block_ms=block_ms, gate_db=-120))
    r.set_converter(conv)
    return r


def test_soft_limit_and_gain() -> None:
    x = np.linspace(-3, 3, 1001, dtype=np.float32)
    y = soft_limit(x)
    assert np.max(np.abs(y)) <= 1.0
    small = np.array([0.5, -0.8], dtype=np.float32)
    assert np.array_equal(soft_limit(small), small)
    assert db_to_gain(-100) == 0.0 and db_to_gain(0) == 1.0


def test_router_voice_path_prime_and_latency() -> None:
    r = _router()
    io = r.settings.io_block_frames
    x = (np.random.default_rng(3).standard_normal(SR) * 0.1).astype(np.float32)
    out = []
    for i in range(0, x.size, io):
        r.process_input(x[i:i + io][:, None])
        while r.vc_step():
            pass
        out.append(r.render_output(io))
    y = np.concatenate(out)
    assert np.any(y)
    assert r.stats.output_underruns == 0
    # Output is a delayed copy of the input: find the lag by correlation.
    seg = y[SR // 2:SR // 2 + 4800]
    win = x[SR // 2 - 9600:SR // 2 + 4800]
    k = int(np.argmax(np.correlate(win, seg, "valid")))
    delay_ms = 1000 * (9600 - k) / SR
    np.testing.assert_allclose(seg, win[k:k + 4800], atol=1e-5)
    # crossfade+search (32 ms) + queued voice (block + io) + io block granularity
    assert 32 <= delay_ms <= 100
    lat = r.estimate_latency_ms()
    assert 20 <= lat <= 150
    assert r.snapshot()["voice_buffer_ms"] >= 0


def test_router_bypass_live_and_backlog_trim() -> None:
    r = _router()
    b = r.block
    tone = np.full(b, 0.3, dtype=np.float32)
    r.controls.live_enabled = False
    r.process_input(tone)
    assert r.vc_step() and not r.voice_ring.read(b).any()
    r.controls.live_enabled = True
    r.controls.bypass = True
    r.process_input(tone)
    r.vc_step()
    assert np.allclose(r.voice_ring.read(b), 0.3)
    # Nobody reading the voice ring: it must not grow without bound.
    for _ in range(50):
        r.process_input(tone)
        r.vc_step()
    r.voice_ring._apply_requests()
    assert r.voice_ring.fill <= r._voice_target_fill() + 2 * b
    # Mic backlog trimmed too when the vc thread falls behind.
    for _ in range(20):
        r.process_input(tone)
    r.vc_step()
    r.mic_ring._apply_requests()
    assert r.mic_ring.fill <= 2 * b


def test_router_params_pushed_on_change() -> None:
    seen: list[tuple[int, float, float]] = []

    class M(PassthroughModel):
        def set_params(self, pitch: int, index_rate: float, formant: float) -> None:
            seen.append((pitch, index_rate, formant))

    r = AudioRouter(AudioSettings())
    r.set_converter(LiveConverter(M(), LiveConfig(block_ms=20, gate_db=-120)))
    for p in (0, 0, 5):
        r.controls.pitch = p
        r.process_input(np.zeros(r.block, dtype=np.float32))
        r.vc_step()
    assert seen == [(0, 0.5, 0.0), (5, 0.5, 0.0)]


def test_router_tts_ducking_and_flush() -> None:
    r = _router()
    io = r.settings.io_block_frames
    r._running = True
    # Steady voice level.
    for _ in range(10):
        r.voice_ring.write(np.full(io, 0.5, dtype=np.float32))
    r._voice_primed = True
    r.tts_sink(np.full(io * 40, 0.2, dtype=np.float32))
    duck = []
    for _ in range(20):
        r.voice_ring.write(np.full(io, 0.5, dtype=np.float32))
        r.render_output(io)
        duck.append(r.stats.duck_gain)
    assert r.stats.tts_active and duck[-1] < 0.01        # -60 dB ducking engaged
    assert all(a >= b for a, b in itertools.pairwise(duck))    # monotonic attack
    r.flush_tts()
    for _ in range(120):                                   # 1.2 s > 3x release tau
        r.voice_ring.write(np.full(io, 0.5, dtype=np.float32))
        r.render_output(io)
    assert not r.stats.tts_active and r.stats.duck_gain > 0.9   # released
    r.controls.ducking = False
    r.tts_sink(np.full(io, 0.2, dtype=np.float32))
    r.render_output(io)
    assert r.stats.duck_gain > 0.9
    # Monitor receives the mix.
    assert r.monitor_ring.fill > 0
    r._running = False


def test_tts_sink_gives_up_when_flushed() -> None:
    r = AudioRouter(AudioSettings())
    r._running = True
    r.tts_ring = RingBuffer(1000)
    t = threading.Thread(target=r.tts_sink, args=(np.ones(5000, dtype=np.float32),))
    t.start()
    time.sleep(0.05)
    assert t.is_alive()          # back-pressured, waiting for room
    r.flush_tts()
    t.join(timeout=2)
    assert not t.is_alive()
    r._running = False


# ------------------------------------------------------------------ soundboard
def test_soundboard_modes_mix_and_persistence(tmp_path: Path) -> None:
    sb = Soundboard(tmp_path / "board", SR)
    beep = np.full(1000, 0.25, dtype=np.float32)
    p = sb.add_audio(beep, "Air horn!", hotkey="F5")
    assert p.id.startswith("air-horn-") and p.duration_s == pytest.approx(1000 / SR, abs=1e-3)
    out = np.zeros(480, dtype=np.float32)
    sb.trigger(p.id)
    assert sb.mix_into(out) and np.allclose(out, 0.25, atol=1e-4)
    sb.trigger(p.id)                         # restart -> back to 0, still one voice
    out[:] = 0
    sb.mix_into(out)
    assert sb.playing == [p.id] and np.allclose(out, 0.25, atol=1e-4)
    for _ in range(3):
        out[:] = 0
        sb.mix_into(out)
    assert sb.playing == [] and not sb.mix_into(np.zeros(10, dtype=np.float32))

    sb.update(p.id, mode="oneshot", gain_db=-6.0)
    sb.trigger(p.id)
    sb.trigger(p.id)
    out[:] = 0
    sb.mix_into(out)
    assert len(sb.playing) == 2                       # oneshot layers
    assert np.allclose(out, 2 * 0.25 * db_to_gain(-6), atol=1e-3)
    sb.stop_all()
    assert not sb.mix_into(np.zeros(10, dtype=np.float32))

    sb.update(p.id, mode="toggle")
    sb.trigger(p.id)
    sb.mix_into(np.zeros(10, dtype=np.float32))
    sb.trigger(p.id)
    sb.mix_into(np.zeros(10, dtype=np.float32))
    assert sb.playing == []
    with pytest.raises(ValueError):
        sb.update(p.id, file="x.wav")
    with pytest.raises(KeyError):
        sb.trigger("nope")

    sb2 = Soundboard(tmp_path / "board", SR)
    assert [x.label for x in sb2.pads] == ["Air horn!"] and sb2.get(p.id).mode == "toggle"
    dest = sb2.export_wav(p.id, tmp_path / "out" / "horn.wav")
    a, sr = sf.read(dest)
    assert sr == SR and a.size == 1000
    sb2.remove(p.id)
    assert sb2.pads == [] and not (tmp_path / "board" / p.file).exists()


def test_soundboard_add_file_resamples_and_voice_steal(tmp_path: Path) -> None:
    src = tmp_path / "clip.wav"
    sf.write(src, np.stack([np.full(2205, 0.1), np.full(2205, 0.3)], axis=1), 44_100)
    sb = Soundboard(tmp_path / "b", SR, max_voices=2)
    p = sb.add_file(src, mode="oneshot")
    assert abs(p.duration_s - 0.05) < 2e-3
    for _ in range(3):
        sb.trigger(p.id)
    out = np.zeros(100, dtype=np.float32)
    sb.mix_into(out)
    assert len(sb.playing) == 2
    assert np.allclose(out[50:], 0.4, atol=0.01)        # stereo averaged to 0.2, x2 voices


class _Tts:
    def render(self, text: str, settings: object = None) -> np.ndarray:
        return np.full(4800, 0.1, dtype=np.float32)


def test_soundboard_add_tts(tmp_path: Path) -> None:
    sb = Soundboard(tmp_path / "b", SR)
    p = sb.add_tts("hello there", _Tts(), profile_id="me")
    assert p.text == "hello there" and p.profile_id == "me" and p.duration_s == 0.1


# ------------------------------------------------------------------ hotkeys
def test_parse_combo() -> None:
    assert str(parse_combo("ctrl + f1")) == "Ctrl+F1"
    assert parse_combo("Num3", "Windows").key == "vk:99"
    assert parse_combo("Shift+NumAdd", "Linux").key == f"vk:{0xFFAB}"
    assert parse_combo("Numpad0", "Darwin").key == "vk:82"
    assert parse_combo("Option+x").mods == frozenset({"alt"})
    for bad in ("", "Hyper+F1", "F25", "PageUp"):
        with pytest.raises(ValueError):
            parse_combo(bad)


def _k(name: str | None = None, vk: int | None = None, char: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, vk=vk, char=char)


def test_hotkey_matching_repeat_and_dispatch() -> None:
    fired: list[str] = []
    done = threading.Event()

    def dispatch(a: str) -> None:
        fired.append(a)
        if a == "last":
            done.set()
        if a == "boom":
            raise RuntimeError("bad action")

    hk = HotkeyManager(dispatch)
    hk.bind("F5", "pad:a")
    hk.bind("Ctrl+F5", "pad:b")
    hk.bind("Num1", "boom")
    hk.bind("F12", "last")
    with pytest.raises(ValueError):
        hk.bind("F5", "other")
    assert hk.bindings["Ctrl+F5"] == "pad:b"

    hk._worker = threading.Thread(target=hk._run_dispatch, daemon=True)
    hk._worker.start()
    hk.on_press(_k("f5"))
    hk.on_press(_k("f5"))            # auto-repeat: ignored
    hk.on_release(_k("f5"))
    hk.on_press(_k("ctrl_l"))
    hk.on_press(_k("f5"))
    hk.on_release(_k("f5"))
    hk.on_release(_k("ctrl_l"))
    from rvau.engine.hotkeys import numpad_table

    hk.on_press(_k(vk=numpad_table()["num1"], char="1"))   # numpad, not the "1" key
    hk.on_press(_k(char="1"))                               # unbound
    hk.on_press(_k("f12"))
    assert done.wait(2)
    assert fired == ["pad:a", "pad:b", "boom", "last"]      # dispatcher survived "boom"
    hk.unbind("F5")
    assert "F5" not in hk.bindings
    hk._q.put(None)
    hk._worker.join(2)


# ------------------------------------------------------------------ session
def test_session_actions_and_hotkeys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RVAU_HOME", str(tmp_path))
    from rvau.engine.session import DEFAULT_HOTKEYS, LiveSession

    s = LiveSession()
    pads = [s.soundboard.add_audio(np.zeros(10, dtype=np.float32), f"p{i}") for i in range(3)]
    s.soundboard.update(pads[1].id, hotkey="Ctrl+Num5")
    s.apply_hotkeys({"Alt+F1": "say:hi"})
    b = s.hotkeys.bindings
    for combo, action in DEFAULT_HOTKEYS.items():
        assert b[combo] == action
    assert b["F1"] == f"pad:{pads[0].id}" and b["F2"] == f"pad:{pads[2].id}"
    assert f"pad:{pads[1].id}" in b.values() and "F3" not in b
    assert b["Alt+F1"] == "say:hi"

    c = s.router.controls
    s.handle_action("vc:bypass")
    s.handle_action("vc:live")
    assert c.bypass and not c.live_enabled
    s.handle_action(f"pad:{pads[0].id}")
    s.soundboard.mix_into(np.zeros(4, dtype=np.float32))
    assert s.soundboard.playing == [pads[0].id]
    s.handle_action("board:stop")
    s.soundboard.mix_into(np.zeros(4, dtype=np.float32))
    assert s.soundboard.playing == []

    spoken: list[str] = []
    s.tts = SimpleNamespace(speak=lambda t, **k: spoken.append(t) or 7,
                            interrupt=lambda: spoken.append("<stop>"))
    s.handle_action("say:hello world")
    s.handle_action("tts:stop")
    assert spoken == ["hello world", "<stop>"]
    with pytest.raises(ValueError):
        s.handle_action("nope")
