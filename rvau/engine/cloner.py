"""Unified voice-profile builder and dual-engine loader.

    python -m rvau.engine.cloner build <profile_id> [--rvc auto|yes|no] [--epochs N]
    python -m rvau.engine.cloner list
    python -m rvau.engine.cloner speak <profile_id> "Hello there" --out hello.wav [--hybrid]

``build`` turns a Phase 2 dataset folder into a profile.json that every
engine can use:

1. **References**: the 5–15 s anchor feeds Seed-VC; a 3–10 s prompt (the
   GPT-SoVITS limit) plus up to two style seeds feed TTS.
2. **Transcript**: faster-whisper writes the prompt text + language.
3. **Zero-shot**: the Seed-VC worker loads the reference (validates it).
4. **TTS**: GPT-SoVITS renders a preview line and the first-audio latency is
   recorded.
5. **RVC** (long-form, >= 2 min clean speech, GPU): Applio fine-tunes RVC v2
   (RMVPE + ContentVec) to ``rvc/model.pth`` + ``rvc/model.index``, then a
   hybrid preview (TTS -> RVC timbre pass) is rendered.

Each section's state is saved as it changes, so the UI can show progress
and a failure in one engine never discards the others.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from rvau.config import AppPaths, Settings
from rvau.engine.engines import EngineError, EngineManager
from rvau.pipeline.common import CancelToken, IngestCancelled, ProgressFn, null_progress
from rvau.profiles.schema import BuildState, ReferenceClip, VoiceProfile
from rvau.profiles.store import ProfileStore

log = logging.getLogger("rvau.cloner")

PREVIEW_LINES = {
    "en": "Hey, it's me. This voice is running live through RVAU, so let's see how it sounds.",
    "zh": "你好，这是我通过实时语音系统生成的声音，听起来怎么样？",
    "ja": "こんにちは。これはリアルタイムで生成された私の声です。どう聞こえますか？",
    "ko": "안녕하세요. 이것은 실시간으로 생성된 제 목소리입니다. 어떻게 들리나요?",
    "yue": "你好，呢把係我用實時語音系統整出嚟嘅聲，聽落點呀？",
    "fr": "Salut, c'est moi. Cette voix passe en direct par RVAU, voyons ce que ça donne.",
    "de": "Hallo, ich bin's. Diese Stimme läuft live über RVAU, mal hören, wie sie klingt.",
    "es": "Hola, soy yo. Esta voz pasa en directo por RVAU, a ver cómo suena.",
    "it": "Ciao, sono io. Questa voce passa in diretta da RVAU, sentiamo come suona.",
    "pt": "Olá, sou eu. Esta voz está passando ao vivo pelo RVAU, vamos ver como soa.",
}
TTS_PROMPT_MIN_S = 3.0
TTS_PROMPT_MAX_S = 10.0


class BuildError(RuntimeError):
    pass


@dataclass
class BuildOptions:
    train_rvc: Literal["auto", "yes", "no"] = "auto"
    rvc_epochs: int | None = None
    language: str | None = None          # force whisper language (e.g. "en")
    tts_model_version: str = "v2ProPlus"
    previews: bool = True


# --------------------------------------------------------------------------- references
def choose_tts_prompt(profile_dir: Path, reference_json: dict[str, object]
                      ) -> tuple[Path, float, list[Path]]:
    """Pick a 3–10 s prompt clip (+ up to 2 style seeds) from dataset slices.

    Slices are already isolated, normalised utterances of 3–10 s, so the
    best candidate's longest in-range slice is an ideal GPT-SoVITS prompt.
    """
    wavs = profile_dir / "dataset" / "wavs"

    def slices_of(entry: dict[str, object]) -> list[Path]:
        names = entry.get("slice_files") or []
        assert isinstance(names, list)
        return [wavs / str(n) for n in names if (wavs / str(n)).is_file()]

    def dur(p: Path) -> float:
        return float(sf.info(str(p)).duration)

    ranked: list[dict[str, object]] = []
    best = reference_json.get("best")
    if isinstance(best, dict):
        ranked.append(best)
    alts = reference_json.get("alternates")
    if isinstance(alts, list):
        ranked.extend(a for a in alts if isinstance(a, dict))

    chosen: list[tuple[Path, float]] = []
    for entry in ranked:
        cands = [(p, dur(p)) for p in slices_of(entry)]
        cands = [(p, d) for p, d in cands if TTS_PROMPT_MIN_S <= d <= TTS_PROMPT_MAX_S + 0.05]
        if cands:
            chosen.append(max(cands, key=lambda t: t[1]))
        if len(chosen) >= 3:
            break
    if not chosen:
        # Fall back to the longest in-range slice in the whole dataset.
        all_slices = [(p, dur(p)) for p in sorted(wavs.glob("*.wav"))]
        in_range = [(p, d) for p, d in all_slices if TTS_PROMPT_MIN_S <= d <= TTS_PROMPT_MAX_S]
        if not in_range:
            raise BuildError("No 3–10 s utterance available for the TTS prompt.")
        chosen = [max(in_range, key=lambda t: t[1])]
    ref_dir = profile_dir / "reference"
    prompt = ref_dir / "tts_prompt.wav"
    shutil.copy2(chosen[0][0], prompt)
    styles: list[Path] = []
    for i, (p, _) in enumerate(chosen[1:3], start=1):
        dst = ref_dir / f"style_{i:02d}.wav"
        shutil.copy2(p, dst)
        styles.append(dst)
    return prompt, chosen[0][1], styles


# --------------------------------------------------------------------------- builder
class ProfileBuilder:
    def __init__(self, paths: AppPaths | None = None, settings: Settings | None = None,
                 progress: ProgressFn = null_progress, cancel: CancelToken | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.settings = settings or Settings.load(self.paths)
        self.store = ProfileStore(self.paths)
        self.engines = EngineManager(self.paths)
        self.progress = progress
        self.cancel = cancel or CancelToken()

    def _rel(self, pdir: Path, p: Path) -> str:
        return p.resolve().relative_to(pdir.resolve()).as_posix()

    def _save(self, prof: VoiceProfile) -> None:
        self.store.save(prof)

    def build(self, profile_id: str, opts: BuildOptions | None = None) -> VoiceProfile:
        opts = opts or BuildOptions()
        pdir = self.store.dir_for(profile_id)
        manifest_path = pdir / "ingest_manifest.json"
        if not manifest_path.is_file():
            raise BuildError(f"{profile_id}: no ingest_manifest.json; run the ingest step first.")
        if not (pdir / "consent.json").is_file():
            raise BuildError(f"{profile_id}: consent record missing; re-run ingest.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ref_json = json.loads((pdir / "reference" / "reference.json").read_text(encoding="utf-8"))

        prof = self.store.load(profile_id) if self.store.exists(profile_id) else VoiceProfile(
            id=profile_id, name=str(manifest.get("display_name", profile_id)))
        prof.dataset_seconds = float(manifest.get("total_speech_s", 0.0))
        prof.dataset_clips = int(manifest.get("num_clips", 0))
        prof.tts.model_version = opts.tts_model_version

        # 1) references -------------------------------------------------
        self.progress("references", 0.0, "Selecting reference clips")
        ref_wav = pdir / "reference" / "reference.wav"
        best = ref_json.get("best") or {}
        prof.zero_shot.reference = ReferenceClip(
            file=self._rel(pdir, ref_wav), duration_s=float(sf.info(str(ref_wav)).duration),
            score=best.get("score"))
        prompt, prompt_s, styles = choose_tts_prompt(pdir, ref_json)
        prof.tts.reference = ReferenceClip(file=self._rel(pdir, prompt), duration_s=prompt_s)
        prof.tts.aux_references = [self._rel(pdir, s) for s in styles]
        self._save(prof)

        # 2) transcript -------------------------------------------------
        self.cancel.raise_if_cancelled()
        self.progress("transcribe", 0.0, "Transcribing the TTS prompt")
        # A rebuild starts the TTS section fresh: an earlier failure (e.g. a
        # transcription error that is fixed now) must not block it.
        prof.tts.state = BuildState.PENDING
        prof.tts.error = None
        try:
            from rvau.engine.asr import ReferenceTranscriber

            from rvau.engine.backends.xtts import XTTS_LANGS

            tr = ReferenceTranscriber().transcribe(prompt, language=opts.language)
            prof.tts.reference.transcript = tr.text
            ref_json["transcript"] = tr.text
            (pdir / "reference" / "reference.json").write_text(json.dumps(ref_json, indent=2),
                                                                encoding="utf-8")
            # GPT-SoVITS for its languages (lowest latency); XTTS v2 for the rest
            # (French, German, Spanish, Italian, Portuguese, ...).
            if tr.gpt_sovits_lang is not None:
                prof.tts.engine = "gpt-sovits"
                prof.tts.reference.language = tr.gpt_sovits_lang
            elif tr.language in XTTS_LANGS:
                prof.tts.engine = "xtts"
                prof.tts.reference.language = XTTS_LANGS[tr.language]
            else:
                prof.tts.reference.language = None
                prof.tts.state = BuildState.FAILED
                prof.tts.error = (f"Detected language '{tr.language}' has no TTS engine yet "
                                  f"(supported: {', '.join(sorted(XTTS_LANGS))}, yue). "
                                  "Live voice changing still works.")
        except Exception as exc:
            prof.tts.state = BuildState.FAILED
            prof.tts.error = f"Transcription failed: {exc}"
        self._save(prof)
        self.progress("transcribe", 1.0, f"Prompt: “{(prof.tts.reference.transcript or '')[:60]}”")

        # 3) zero-shot (Seed-VC) -----------------------------------------
        self.cancel.raise_if_cancelled()
        self._build_zero_shot(prof, pdir)

        # 4) TTS (GPT-SoVITS) --------------------------------------------
        self.cancel.raise_if_cancelled()
        if prof.tts.state is not BuildState.FAILED:
            self._build_tts(prof, pdir, opts)

        # 5) RVC fine-tune ------------------------------------------------
        self.cancel.raise_if_cancelled()
        self._build_rvc(prof, pdir, opts)

        self.progress("done", 1.0, f"Profile ready: live engine = {prof.live_engine}, "
                                   f"TTS = {'ready' if prof.tts_ready else prof.tts.state.value}")
        return prof

    # ------------------------------------------------------------------ steps
    def _build_zero_shot(self, prof: VoiceProfile, pdir: Path) -> None:
        self.progress("zero_shot", 0.0, "Preparing zero-shot conversion (Seed-VC)")
        try:
            from rvau.engine.backends.seed_vc import SeedVcBackend

            backend = SeedVcBackend(self.paths)
        except EngineError as exc:
            prof.zero_shot.state = BuildState.PENDING
            prof.zero_shot.error = str(exc)
            self._save(prof)
            return
        prof.zero_shot.state = BuildState.RUNNING
        self._save(prof)
        try:
            assert prof.zero_shot.reference is not None
            backend.set_reference(pdir / prof.zero_shot.reference.file)
            prof.zero_shot.state = BuildState.READY
            prof.zero_shot.error = None
        except Exception as exc:
            prof.zero_shot.state = BuildState.FAILED
            prof.zero_shot.error = str(exc)
        finally:
            backend.close()
            self._save(prof)
        self.progress("zero_shot", 1.0, f"Zero-shot: {prof.zero_shot.state.value}")

    def _xtts_refs(self, prof: VoiceProfile, pdir: Path) -> list[Path]:
        """XTTS clones best from the longest clean audio: the zero-shot anchor
        (5-15 s) plus the TTS prompt."""
        refs: list[Path] = []
        if prof.zero_shot.reference is not None:
            refs.append(pdir / prof.zero_shot.reference.file)
        if prof.tts.reference is not None:
            refs.append(pdir / prof.tts.reference.file)
        return refs

    def _tts_runtime(self, prof: VoiceProfile, pdir: Path) -> tuple[object, object]:
        if prof.tts.engine == "xtts":
            from rvau.engine.backends.xtts import XttsTts

            assert prof.tts.reference is not None and prof.tts.reference.language is not None
            return None, XttsTts(self._xtts_refs(prof, pdir), prof.tts.reference.language,
                                 self.paths)
        from rvau.engine.backends.gpt_sovits import GptSovitsClient, GptSovitsServer
        from rvau.engine.tts_engine import GptSovitsTts

        server = GptSovitsServer(self.paths, model_version=prof.tts.model_version)
        server.start()
        client = GptSovitsClient(server)
        ref = prof.tts.reference
        assert ref is not None and ref.transcript is not None and ref.language is not None
        backend = GptSovitsTts(client, pdir / ref.file, ref.transcript, ref.language,
                               aux_refs=[str(pdir / a) for a in prof.tts.aux_references])
        return server, backend

    def _build_tts(self, prof: VoiceProfile, pdir: Path, opts: BuildOptions) -> None:
        name = "XTTS" if prof.tts.engine == "xtts" else "GPT-SoVITS"
        self.progress("tts", 0.0, f"Starting {name} (first start can take 5-15 minutes)")
        try:
            self.engines.require("xtts" if prof.tts.engine == "xtts" else "gpt-sovits")
        except EngineError as exc:
            prof.tts.state = BuildState.PENDING
            prof.tts.error = str(exc)
            self._save(prof)
            return
        prof.tts.state = BuildState.RUNNING
        self._save(prof)
        server = None
        try:
            server, backend = self._tts_runtime(prof, pdir)
            if opts.previews:
                from rvau.engine.tts_engine import TtsEngine

                lang = (prof.tts.reference.language if prof.tts.reference else None) or "en"
                text = PREVIEW_LINES.get(lang, PREVIEW_LINES["en"])
                first: dict[str, float] = {}
                engine = TtsEngine(backend, sink=lambda b: None,  # type: ignore[arg-type]
                                   bus_sample_rate=self.settings.audio.bus_sample_rate)
                t0 = time.perf_counter()
                audio = engine.render(text)
                first["total_s"] = time.perf_counter() - t0
                engine.close()
                out = pdir / "tts" / "preview.wav"
                out.parent.mkdir(parents=True, exist_ok=True)
                sf.write(out, audio, self.settings.audio.bus_sample_rate, subtype="PCM_16")
                prof.tts.preview_file = self._rel(pdir, out)
                prof.notes.append(f"TTS preview rendered in {first['total_s']:.1f}s for "
                                  f"{audio.size / self.settings.audio.bus_sample_rate:.1f}s of audio.")
            prof.tts.state = BuildState.READY
            prof.tts.error = None
        except Exception as exc:
            prof.tts.state = BuildState.FAILED
            prof.tts.error = str(exc)
            if server is not None:
                prof.tts.error += "\n" + server.log_tail(10)  # type: ignore[attr-defined]
        finally:
            if server is not None:
                server.stop()  # type: ignore[attr-defined]
            self._save(prof)
        self.progress("tts", 1.0, f"TTS: {prof.tts.state.value}")

    def _build_rvc(self, prof: VoiceProfile, pdir: Path, opts: BuildOptions) -> None:
        from rvau.engine.backends.rvc import RvcTrainer, plan_training
        from rvau.system.hardware import detect_accelerator

        acc = detect_accelerator()
        min_s = self.settings.ingest.rvc_min_total_speech_s
        enough = prof.dataset_seconds >= min_s
        if opts.train_rvc == "no" or (opts.train_rvc == "auto" and not (enough and acc.can_train_rvc)):
            if opts.train_rvc == "auto" and prof.rvc.state is BuildState.MISSING:
                why = (f"needs >= {min_s:.0f}s of clean speech (have {prof.dataset_seconds:.0f}s)"
                       if not enough else f"needs a GPU with >= 6 GB VRAM ({acc.device_name})")
                prof.notes.append(f"RVC fine-tuning skipped: {why}.")
                self._save(prof)
            return
        try:
            self.engines.require("applio")
        except EngineError as exc:
            prof.rvc.state = BuildState.PENDING
            prof.rvc.error = str(exc)
            self._save(prof)
            return

        plan = plan_training(prof.dataset_seconds, acc.vram_total_gb, acc.backend)
        if opts.rvc_epochs:
            plan = dataclasses.replace(plan, total_epochs=opts.rvc_epochs,
                                       save_every=max(5, opts.rvc_epochs // 10))
        prof.rvc.state = BuildState.RUNNING
        prof.rvc.total_epochs = plan.total_epochs
        prof.rvc.batch_size = plan.batch_size
        prof.rvc.sample_rate = plan.sample_rate
        prof.rvc.dataset_seconds = prof.dataset_seconds
        self._save(prof)

        def rvc_progress(stage: str, frac: float, msg: str) -> None:
            if stage == "rvc:train":
                prof.rvc.epochs_trained = int(round(frac * plan.total_epochs))
            self.progress(stage, frac, msg)

        trainer = RvcTrainer(self.paths)
        try:
            pth, index = trainer.train(pdir / "dataset" / "wavs", pdir / "rvc", plan,
                                       rvc_progress, self.cancel)
            prof.rvc.model_file = self._rel(pdir, pth)
            prof.rvc.index_file = self._rel(pdir, index) if index else None
            prof.rvc.epochs_trained = plan.total_epochs
            prof.rvc.state = BuildState.READY
            prof.rvc.error = None
        except IngestCancelled:
            prof.rvc.state = BuildState.CANCELLED
            self._save(prof)
            raise
        except Exception as exc:
            prof.rvc.state = BuildState.FAILED
            prof.rvc.error = str(exc)[-2000:]
        self._save(prof)
        if prof.rvc.state is BuildState.READY and opts.previews and prof.tts.preview_file:
            self._hybrid_preview(prof, pdir)

    def _hybrid_preview(self, prof: VoiceProfile, pdir: Path) -> None:
        from rvau.engine.backends.rvc import RvcConverter

        self.progress("rvc:preview", 0.0, "Rendering hybrid TTS → RVC preview")
        try:
            assert prof.rvc.model_file and prof.tts.preview_file
            conv = RvcConverter(pdir / prof.rvc.model_file,
                                pdir / prof.rvc.index_file if prof.rvc.index_file else None,
                                self.paths)
            audio, sr = sf.read(pdir / prof.tts.preview_file, dtype="float32")
            y, out_sr = conv.convert(np.asarray(audio), int(sr))
            conv.close()
            out = pdir / "rvc" / "preview_hybrid.wav"
            sf.write(out, y, out_sr, subtype="PCM_16")
            prof.rvc.preview_file = self._rel(pdir, out)
        except Exception as exc:
            prof.notes.append(f"Hybrid preview failed: {exc}")
        self._save(prof)


# --------------------------------------------------------------------------- loader
class VoiceRuntime:
    """Dual-engine loader: everything a live session needs for one profile.

    One GPT-SoVITS server is shared by all profiles (switching voice only
    changes the reference sent with each request); RVC weights load
    in-process. The live voice changer (Phase 4) picks ``profile.live_engine``.
    """

    _server_lock = threading.Lock()
    _server: object | None = None

    def __init__(self, profile_id: str, paths: AppPaths | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.store = ProfileStore(self.paths)
        self.profile = self.store.load(profile_id)
        self.dir = self.store.dir_for(profile_id)
        self.tts_backend: object | None = None
        self.rvc: object | None = None

    @classmethod
    def shared_server(cls, paths: AppPaths, model_version: str) -> object:
        from rvau.engine.backends.gpt_sovits import GptSovitsServer

        with cls._server_lock:
            srv = cls._server
            if not isinstance(srv, GptSovitsServer) or srv.model_version != model_version:
                if isinstance(srv, GptSovitsServer):
                    srv.stop()
                srv = GptSovitsServer(paths, model_version=model_version)
                cls._server = srv
            if not srv.running:
                srv.start()
            return srv

    def open(self, with_tts: bool = True, with_rvc: bool = True) -> VoiceRuntime:
        p = self.profile
        if with_rvc and p.rvc.state is BuildState.READY and p.rvc.model_file:
            from rvau.engine.backends.rvc import RvcConverter

            self.rvc = RvcConverter(self.dir / p.rvc.model_file,
                                    self.dir / p.rvc.index_file if p.rvc.index_file else None,
                                    self.paths)
        if with_tts and p.tts_ready and p.tts.engine == "xtts":
            from rvau.engine.backends.xtts import XttsTts

            ref = p.tts.reference
            assert ref is not None and ref.language is not None
            refs = [self.dir / x.file for x in (p.zero_shot.reference, ref) if x is not None]
            self.tts_backend = XttsTts(refs, ref.language, self.paths)
        elif with_tts and p.tts_ready:
            from rvau.engine.backends.gpt_sovits import GptSovitsClient
            from rvau.engine.tts_engine import GptSovitsTts

            srv = self.shared_server(self.paths, p.tts.model_version)
            ref = p.tts.reference
            assert ref is not None and ref.transcript is not None and ref.language is not None
            self.tts_backend = GptSovitsTts(
                GptSovitsClient(srv), self.dir / ref.file, ref.transcript,  # type: ignore[arg-type]
                ref.language, aux_refs=[str(self.dir / a) for a in p.tts.aux_references])
        return self

    def make_tts_engine(self, sink: object, bus_sample_rate: int = 48_000, **kw: object) -> object:
        from rvau.engine.tts_engine import TtsEngine, TtsVoiceSettings

        if self.tts_backend is None:
            raise BuildError(f"Profile '{self.profile.name}' has no ready TTS voice.")
        eng = TtsEngine(self.tts_backend, sink, bus_sample_rate,  # type: ignore[arg-type]
                        timbre=self.rvc, **kw)  # type: ignore[arg-type]
        eng.defaults = TtsVoiceSettings(rvc_timbre_pass=self.profile.tts.rvc_timbre_pass
                                        and self.rvc is not None)
        return eng

    def close(self) -> None:
        if self.rvc is not None:
            self.rvc.close()  # type: ignore[attr-defined]

    @classmethod
    def shutdown_shared(cls) -> None:
        """Stop the shared GPT-SoVITS server (app exit)."""
        with cls._server_lock:
            if cls._server is not None:
                cls._server.stop()  # type: ignore[attr-defined]
                cls._server = None
        from rvau.engine.backends import xtts

        xtts.shutdown_shared()


# --------------------------------------------------------------------------- CLI
def _progress_printer() -> ProgressFn:
    def report(stage: str, frac: float, message: str) -> None:
        sys.stdout.write(f"\r[{stage:<14}] {frac:6.1%}  {message[:80]:<80}")
        sys.stdout.flush()
        if frac >= 1.0:
            sys.stdout.write("\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-cloner", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build/refresh a profile from its ingested dataset")
    b.add_argument("profile_id")
    b.add_argument("--rvc", choices=("auto", "yes", "no"), default="auto")
    b.add_argument("--epochs", type=int)
    b.add_argument("--lang", help="force transcript language (whisper code, e.g. en)")
    b.add_argument("--no-preview", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("speak", help="stream a line of TTS to a WAV file (CLI test)")
    s.add_argument("profile_id")
    s.add_argument("text")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--hybrid", action="store_true", help="apply the RVC timbre pass")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--pitch", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "list":
        for p in ProfileStore().list():
            print(f"{p.id:<28} {p.name:<20} live={p.live_engine:<7} tts={p.tts.state.value:<9} "
                  f"rvc={p.rvc.state.value:<9} {p.dataset_seconds / 60:5.1f} min")
        return 0

    if args.cmd == "build":
        cancel = CancelToken()
        builder = ProfileBuilder(progress=_progress_printer(), cancel=cancel)
        try:
            prof = builder.build(args.profile_id, BuildOptions(
                train_rvc=args.rvc, rvc_epochs=args.epochs, language=args.lang,
                previews=not args.no_preview))
        except KeyboardInterrupt:
            cancel.cancel()
            print("\nCancelled. Re-run build to continue; finished sections are kept.")
            return 130
        except BuildError as exc:
            print(f"Error: {exc}")
            return 1
        print(f"\n{prof.name} ({prof.id})")
        for name, sec in (("zero-shot", prof.zero_shot), ("tts", prof.tts), ("rvc", prof.rvc)):
            err = f" — {sec.error.splitlines()[0]}" if sec.error else ""
            print(f"  {name:<10} {sec.state.value}{err}")
        for n in prof.notes[-3:]:
            print(f"  note: {n}")
        return 0

    # speak
    rt = VoiceRuntime(args.profile_id).open(with_rvc=args.hybrid)
    chunks: list[np.ndarray] = []
    events: dict[str, object] = {}
    done = threading.Event()

    def on_event(kind: str, uid: int, info: dict[str, object]) -> None:
        if kind == "first_audio":
            events["latency_ms"] = info["latency_ms"]
        if kind in ("finished", "error", "interrupted"):
            events["end"] = kind
            events.update(info)
            done.set()

    from rvau.engine.tts_engine import TtsVoiceSettings

    eng = rt.make_tts_engine(chunks.append, on_event=on_event)
    eng.speak(args.text, TtsVoiceSettings(speed=args.speed, pitch_semitones=args.pitch,  # type: ignore[attr-defined]
                                          rvc_timbre_pass=args.hybrid))
    done.wait()
    eng.close()  # type: ignore[attr-defined]
    rt.close()
    VoiceRuntime.shutdown_shared()
    if events.get("end") != "finished":
        print(f"TTS {events.get('end')}: {events.get('error', '')}")
        return 1
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    sf.write(args.out, audio, 48_000, subtype="PCM_16")
    print(f"first audio after {events.get('latency_ms')} ms; wrote {audio.size / 48_000:.1f}s "
          f"to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
