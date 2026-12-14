"""RVAU ingest pipeline: media files -> clean, sliced, normalised voice dataset.

    python -m rvau.pipeline.ingest --name "My Voice" --consent self clip1.mp4 podcast.mp3

Per source file:
    probe -> FFmpeg extract (48 kHz mono float) -> vocal isolation -> de-reverb
    [-> denoise] -> 16 kHz analysis copy -> Silero VAD -> pyannote target speaker
    -> overlap removal -> 3–10 s slicing at pauses -> LUFS + true-peak normalise
Then across all sources: score 5–15 s candidates and write the reference clip.

Output (data/voices/<profile_id>/):
    consent.json                 who/why this voice may be used
    raw/src00.wav                extracted audio
    work/src00.vocals.wav ...    separation passes (kept for resume)
    work/src00.analysis.json     cached VAD + diarisation spans
    dataset/wavs/src00_00000.wav normalised training utterances (48 kHz PCM16)
    dataset/metadata.csv         per-utterance stats
    reference/reference.wav      zero-shot TTS / Seed-VC anchor
    reference/reference.json     its scores + runner-up candidates
    ingest_manifest.json         summary, settings, recommendation for Phase 3

Every stage is resumable: re-running with the same profile id skips work
whose outputs exist and whose source fingerprint has not changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import secrets
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rvau.config import AppPaths, IngestSettings, Settings
from rvau.pipeline.common import (
    CancelToken,
    IngestCancelled,
    IngestError,
    ProgressFn,
    Span,
    null_progress,
)
from rvau.pipeline.consent import ConsentRecord, SourceRecord
from rvau.pipeline.diarize import SpeakerDiarizer, write_16k_copy
from rvau.pipeline.extract import MediaInfo, extract_audio, file_fingerprint, probe
from rvau.pipeline.loudness import normalize
from rvau.pipeline.scoring import (
    Candidate,
    ScoredClip,
    basic_features,
    build_candidates,
    rank_candidates,
)
from rvau.pipeline.separate import SeparationConfig, VocalSeparator
from rvau.pipeline.slicer import SliceConfig, clean_speech_spans, plan_slices
from rvau.pipeline.vad import VAD_SR, SileroVad, VadConfig, read_mono_resampled

log = logging.getLogger("rvau.ingest")

MIN_CLIP_SNR_DB = 12.0
MANIFEST_VERSION = 1

# Fraction of each source's share of the progress bar per stage.
_STAGE_WEIGHTS: dict[str, tuple[float, float]] = {
    "extract": (0.00, 0.05),
    "separate:vocals": (0.05, 0.30),
    "separate:dereverb": (0.35, 0.20),
    "separate:denoise": (0.55, 0.05),
    "vad": (0.60, 0.05),
    "diarize": (0.65, 0.20),
    "slice": (0.85, 0.15),
}
_REFERENCE_SHARE = 0.08


@dataclass
class IngestOptions:
    separation: SeparationConfig = field(default_factory=SeparationConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    diarize: bool = True
    num_speakers: int | None = None
    enrollment_path: Path | None = None
    reference_pitch_analysis: bool = True


@dataclass
class IngestResult:
    profile_id: str
    profile_dir: Path
    num_clips: int
    total_speech_s: float
    reference_path: Path | None
    recommended_backends: list[str]
    warnings: list[str]
    elapsed_s: float


@dataclass
class _Slice:
    source_id: str
    stem_path: Path
    span: Span
    filename: str
    duration_s: float
    lufs_in: float
    gain_db: float
    snr_db: float


def make_profile_id(display_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", display_name.lower()).strip("-")[:32] or "voice"
    return f"{slug}-{secrets.token_hex(3)}"


class IngestPipeline:
    def __init__(self, paths: AppPaths | None = None, settings: Settings | None = None,
                 options: IngestOptions | None = None, progress: ProgressFn = null_progress,
                 cancel: CancelToken | None = None) -> None:
        self.paths = paths or AppPaths.default()
        self.settings = settings or Settings.load(self.paths)
        self.cfg: IngestSettings = self.settings.ingest
        self.options = options or IngestOptions()
        self.options.separation.sample_rate = self.cfg.dataset_sample_rate
        self._user_progress = progress
        self.cancel = cancel or CancelToken()
        self.warnings: list[str] = []
        self._src_index = 0
        self._src_count = 1
        self.slice_cfg = SliceConfig(min_s=self.cfg.min_utterance_s, max_s=self.cfg.max_utterance_s)
        self._vad: SileroVad | None = None
        self._diarizer: SpeakerDiarizer | None = None

    # ------------------------------------------------------------------ progress
    def _progress(self, stage: str, frac: float, message: str) -> None:
        base, width = _STAGE_WEIGHTS.get(stage.split(" ")[0], (0.0, 0.0))
        per_src = (1.0 - _REFERENCE_SHARE) / self._src_count
        if stage == "reference":
            overall = (1.0 - _REFERENCE_SHARE) + _REFERENCE_SHARE * frac
        else:
            overall = per_src * (self._src_index + base + width * min(max(frac, 0.0), 1.0))
        prefix = f"[{self._src_index + 1}/{self._src_count}] " if stage != "reference" else ""
        self._user_progress(stage, min(overall, 1.0), prefix + message)

    # ------------------------------------------------------------------ main entry
    def run(self, display_name: str, media: list[Path], consent: ConsentRecord,
            profile_id: str | None = None) -> IngestResult:
        t0 = time.monotonic()
        if not media:
            raise IngestError("No input files given.")
        infos = [probe(Path(p).expanduser().resolve()) for p in media]  # fail fast on bad files
        profile_id = profile_id or make_profile_id(display_name)
        pdir = self.paths.voices / profile_id
        for sub in ("raw", "work", "dataset/wavs", "reference"):
            (pdir / sub).mkdir(parents=True, exist_ok=True)

        consent.sources = [
            SourceRecord(i.path.name, file_fingerprint(i.path), i.path.stat().st_size, i.duration_s)
            for i in infos
        ]
        consent.save(pdir / "consent.json")

        self._src_count = len(infos)
        all_slices: list[_Slice] = []
        enrollment = self._load_enrollment(pdir)
        for idx, info in enumerate(infos):
            self._src_index = idx
            self.cancel.raise_if_cancelled()
            all_slices.extend(self._process_source(idx, info, pdir, consent.sources[idx].fingerprint,
                                                   enrollment))

        if not all_slices:
            raise IngestError("No clean speech of the target speaker was found in the input. "
                              "Try --no-diarize, a different file, or a quieter recording.")

        self._write_metadata(pdir, all_slices)
        ref_path, ref = self._select_reference(pdir, all_slices)

        total_speech = sum(s.duration_s for s in all_slices)
        backends = ["zero_shot"]
        if total_speech >= self.cfg.rvc_min_total_speech_s:
            backends.append("rvc")
        else:
            self.warnings.append(
                f"{total_speech:.0f}s of clean speech: enough for zero-shot conversion and TTS. "
                f"RVC fine-tuning needs >= {self.cfg.rvc_min_total_speech_s:.0f}s "
                "(10+ minutes gives the best results).")
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "profile_id": profile_id,
            "display_name": display_name,
            "created_at": consent.acknowledged_at,
            "sample_rate": self.cfg.dataset_sample_rate,
            "num_clips": len(all_slices),
            "total_speech_s": round(total_speech, 2),
            "sources": [{"id": f"src{i:02d}", "file": inf.path.name,
                         "duration_s": round(inf.duration_s, 2),
                         "clips": sum(1 for s in all_slices if s.source_id == f"src{i:02d}")}
                        for i, inf in enumerate(infos)],
            "reference": ref.to_json() if ref else None,
            "recommended_backends": backends,
            "options": _jsonable(asdict(self.options)),
            "ingest_settings": asdict(self.cfg),
            "warnings": self.warnings,
        }
        tmp = pdir / "ingest_manifest.tmp"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(pdir / "ingest_manifest.json")
        self._user_progress("done", 1.0, f"{len(all_slices)} clips, {total_speech / 60:.1f} min")
        return IngestResult(profile_id, pdir, len(all_slices), total_speech, ref_path, backends,
                            self.warnings, time.monotonic() - t0)

    # ------------------------------------------------------------------ per source
    def _process_source(self, idx: int, info: MediaInfo, pdir: Path, fingerprint: str,
                        enrollment: np.ndarray | None) -> list[_Slice]:
        sid = f"src{idx:02d}"
        work = pdir / "work"
        state_path = work / f"{sid}.analysis.json"
        state: dict[str, Any] = {}
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("fingerprint") != fingerprint:
                log.info("%s changed since last run; reprocessing", info.path.name)
                for stale in [*work.glob(f"{sid}.*"), pdir / "raw" / f"{sid}.wav",
                              *(pdir / "dataset" / "wavs").glob(f"{sid}_*.wav")]:
                    stale.unlink(missing_ok=True)
                state = {}

        raw = pdir / "raw" / f"{sid}.wav"
        if not raw.exists():
            extract_audio(info, raw, self.cfg.dataset_sample_rate, self._progress, self.cancel)
        else:
            self._progress("extract", 1.0, f"Reusing extracted audio for {info.path.name}")

        # Separator names outputs after the input stem, so name passes by sid.
        separator = VocalSeparator(self.paths.models, self.options.separation)
        clean = separator.process(raw, work, self._progress, self.cancel)

        analysis = work / f"{sid}.16k.wav"
        if not analysis.exists():
            write_16k_copy(clean, analysis)

        if "vad" not in state:
            vad = self._get_vad()
            state["vad"] = [[s.start, s.end] for s in vad.detect_file(analysis, self._progress,
                                                                       self.cancel)]
            state["fingerprint"] = fingerprint
            _save_json(state_path, state)
        else:
            self._progress("vad", 1.0, "Reusing speech detection")
        vad_spans = [Span(a, b) for a, b in state["vad"]]

        target: list[Span] | None = None
        overlaps: list[Span] = []
        if self.options.diarize:
            if "diarization" not in state:
                diar = self._get_diarizer()
                if not diar.available:
                    msg = ("Speaker diarisation skipped (no Hugging Face token): all speech is "
                           "treated as the target voice. Set HF_TOKEN to filter other speakers.")
                    if msg not in self.warnings:
                        self.warnings.append(msg)
                    state["diarization"] = None
                else:
                    res = diar.run(analysis, enrollment, self._progress, self.cancel)
                    state["diarization"] = {
                        "target": res.target_label,
                        "target_spans": [[s.start, s.end] for s in res.target_spans],
                        "overlap_spans": [[s.start, s.end] for s in res.overlap_spans],
                        "speaker_seconds": res.speaker_seconds,
                        "skipped_reason": res.skipped_reason,
                    }
                    if res.target_label and res.target_share < 0.6:
                        self.warnings.append(
                            f"{info.path.name}: target speaker is only "
                            f"{res.target_share:.0%} of the speech. If the wrong person was "
                            "picked, re-run with --enroll <short clip of the wanted voice>.")
                _save_json(state_path, state)
            else:
                self._progress("diarize", 1.0, "Reusing speaker analysis")
            d = state["diarization"]
            if d and d.get("target"):
                target = [Span(a, b) for a, b in d["target_spans"]]
                overlaps = [Span(a, b) for a, b in d["overlap_spans"]]

        spans = clean_speech_spans(vad_spans, target, overlaps, self.slice_cfg)
        planned = plan_slices(clean, spans, self.slice_cfg)
        return self._write_slices(sid, clean, planned, pdir)

    def _write_slices(self, sid: str, stem: Path, planned: list[Span], pdir: Path) -> list[_Slice]:
        out_dir = pdir / "dataset" / "wavs"
        for old in out_dir.glob(f"{sid}_*.wav"):  # slicing is deterministic; rewrite cleanly
            old.unlink()
        written: list[_Slice] = []
        dropped_noisy = 0
        with sf.SoundFile(str(stem)) as f:
            sr = f.samplerate
            for k, sp in enumerate(planned):
                if k % 25 == 0:
                    self.cancel.raise_if_cancelled()
                    self._progress("slice", k / max(1, len(planned)), "Writing utterances")
                a, b = sp.to_frames(sr)
                f.seek(a)
                audio = f.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
                feats = basic_features(audio, sr)
                if feats.snr_db < MIN_CLIP_SNR_DB:
                    dropped_noisy += 1
                    continue
                y, rep = normalize(audio, sr, self.cfg.target_lufs, self.cfg.true_peak_dbfs)
                if sr != self.cfg.dataset_sample_rate:
                    import soxr

                    y = soxr.resample(y, sr, self.cfg.dataset_sample_rate, quality="VHQ")
                name = f"{sid}_{len(written):05d}.wav"
                sf.write(str(out_dir / name), y, self.cfg.dataset_sample_rate, subtype="PCM_16")
                written.append(_Slice(sid, stem, sp, name, sp.duration, rep.input_lufs,
                                      rep.gain_db, feats.snr_db))
        if dropped_noisy:
            self.warnings.append(f"{sid}: dropped {dropped_noisy} noisy utterances "
                                 f"(SNR < {MIN_CLIP_SNR_DB:.0f} dB).")
        self._progress("slice", 1.0, f"{len(written)} utterances")
        return written

    # ------------------------------------------------------------------ reference
    def _select_reference(self, pdir: Path, slices: list[_Slice]
                          ) -> tuple[Path | None, ScoredClip | None]:
        self._progress("reference", 0.0, "Scoring reference candidates")
        cands: list[Candidate] = build_candidates(
            [(s.source_id, s.stem_path, s.span, s.filename) for s in slices],
            min_s=self.cfg.reference_min_s, max_s=self.cfg.reference_max_s)
        if not cands:
            # Fall back to the longest single clip, even if under 5 s.
            longest = max(slices, key=lambda s: s.duration_s)
            cands = [Candidate(longest.source_id, longest.stem_path, longest.span,
                               (longest.filename,))]
            self.warnings.append(f"No continuous {self.cfg.reference_min_s:.0f}s+ utterance; "
                                 f"using a {longest.duration_s:.1f}s reference (TTS quality "
                                 "improves with a longer clean clip).")
        ranked = rank_candidates(cands, with_pitch=self.options.reference_pitch_analysis)
        best = ranked[0]
        self._progress("reference", 0.8, f"Best reference: {best.span.duration:.1f}s, "
                                         f"score {best.score:.2f}")
        stem_by_source = {s.source_id: s.stem_path for s in slices}
        with sf.SoundFile(str(stem_by_source[best.source])) as f:
            sr = f.samplerate
            a, b = best.span.to_frames(sr)
            f.seek(a)
            audio = f.read(b - a, dtype="float32", always_2d=True).mean(axis=1)
        y, _ = normalize(audio, sr, self.cfg.target_lufs, self.cfg.true_peak_dbfs)
        # 10 ms fades so the prompt never starts/ends on a click.
        fade = int(0.01 * sr)
        if y.size > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            y[:fade] *= ramp
            y[-fade:] *= ramp[::-1]
        ref_path = pdir / "reference" / "reference.wav"
        sf.write(str(ref_path), y, sr, subtype="PCM_16")
        _save_json(pdir / "reference" / "reference.json", {
            "file": ref_path.name,
            "transcript": None,  # filled by ASR in Phase 3 (GPT-SoVITS needs prompt text)
            "best": best.to_json(),
            "alternates": [c.to_json() for c in ranked[1:6]],
        })
        if best.score < 0.5:
            self.warnings.append(f"Best reference clip scored only {best.score:.2f}/1; "
                                 "a cleaner recording would improve TTS similarity.")
        self._progress("reference", 1.0, "Reference clip saved")
        return ref_path, best

    # ------------------------------------------------------------------ helpers
    def _load_enrollment(self, pdir: Path) -> np.ndarray | None:
        p = self.options.enrollment_path
        if p is None:
            return None
        info = probe(Path(p).expanduser().resolve())
        wav = pdir / "work" / "enrollment.wav"
        extract_audio(info, wav, VAD_SR, stage="extract")
        return read_mono_resampled(wav, 0.0, min(info.duration_s, 30.0), VAD_SR)

    def _get_vad(self) -> SileroVad:
        if self._vad is None:
            self._vad = SileroVad(self.options.vad)
        return self._vad

    def _get_diarizer(self) -> SpeakerDiarizer:
        if self._diarizer is None:
            from rvau.system.hardware import detect_accelerator

            acc = detect_accelerator()
            n = self.options.num_speakers
            self._diarizer = SpeakerDiarizer(
                device=acc.torch_device if acc.backend != "cpu" else None,
                min_speakers=n, max_speakers=n)
        return self._diarizer

    def _write_metadata(self, pdir: Path, slices: list[_Slice]) -> None:
        with (pdir / "dataset" / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "source", "start_s", "end_s", "duration_s", "input_lufs",
                        "gain_db", "snr_db"])
            for s in slices:
                w.writerow([s.filename, s.source_id, f"{s.span.start:.3f}", f"{s.span.end:.3f}",
                            f"{s.duration_s:.3f}", f"{s.lufs_in:.2f}", f"{s.gain_db:.2f}",
                            f"{s.snr_db:.1f}"])


def _save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ---------------------------------------------------------------------- CLI
def _cli_progress() -> ProgressFn:
    last = {"t": 0.0, "msg": ""}

    def report(stage: str, frac: float, message: str) -> None:
        now = time.monotonic()
        if message == last["msg"] and now - last["t"] < 1.0 and frac < 1.0:
            return
        last["t"], last["msg"] = now, message
        bar = "#" * int(frac * 30)
        sys.stdout.write(f"\r[{bar:<30}] {frac:6.1%}  {message[:70]:<70}")
        sys.stdout.flush()
        if stage == "done":
            sys.stdout.write("\n")

    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rvau-ingest", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="audio/video files of ONE voice")
    ap.add_argument("--name", required=True, help="display name of the voice profile")
    ap.add_argument("--consent", required=True, choices=("self", "authorized"),
                    help="'self' = my own voice; 'authorized' = I have the owner's permission")
    ap.add_argument("--voice-owner", help="name of the person (required with --consent authorized)")
    ap.add_argument("--profile-id", help="resume/extend an existing profile")
    ap.add_argument("--vocal-model", default="bs_roformer",
                    choices=("bs_roformer", "mdx_voc_ft", "demucs_ft", "none"))
    ap.add_argument("--dereverb-model", default="mel_roformer",
                    choices=("mel_roformer", "uvr_deecho", "none"))
    ap.add_argument("--denoise", choices=("mel_roformer", "uvr_denoise"),
                    help="extra denoise pass for hissy/phone recordings")
    ap.add_argument("--no-diarize", action="store_true", help="skip speaker filtering")
    ap.add_argument("--speakers", type=int, help="exact number of speakers, if known")
    ap.add_argument("--enroll", type=Path, help="short clip of the wanted voice (multi-speaker input)")
    ap.add_argument("--fast-reference", action="store_true", help="skip pitch analysis")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    try:
        consent = ConsentRecord.acknowledge(args.consent, args.voice_owner)
    except ValueError as exc:
        ap.error(str(exc))
    print(f'Consent recorded: "{consent.statement}"')

    options = IngestOptions(
        separation=SeparationConfig(
            vocal_model=None if args.vocal_model == "none" else args.vocal_model,
            dereverb_model=None if args.dereverb_model == "none" else args.dereverb_model,
            denoise_model=args.denoise),
        diarize=not args.no_diarize, num_speakers=args.speakers, enrollment_path=args.enroll,
        reference_pitch_analysis=not args.fast_reference)
    cancel = CancelToken()
    pipeline = IngestPipeline(options=options, progress=_cli_progress(), cancel=cancel)
    try:
        res = pipeline.run(args.name, args.files, consent, profile_id=args.profile_id)
    except KeyboardInterrupt:
        cancel.cancel()
        print("\nCancelled. Re-run with --profile-id to resume.")
        return 130
    except IngestCancelled:
        print("\nCancelled.")
        return 130
    except IngestError as exc:
        print(f"\nError: {exc}")
        return 1
    print(f"\nProfile '{res.profile_id}' ready in {res.elapsed_s / 60:.1f} min")
    print(f"  {res.num_clips} clips · {res.total_speech_s / 60:.1f} min clean speech")
    print(f"  reference: {res.reference_path}")
    print(f"  next: build with {' + '.join(res.recommended_backends)} (Phase 3)")
    for w in res.warnings:
        print(f"  ! {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
