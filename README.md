# RVAU: Real-Time Voice & Audio Mimicry Utility

Local-first desktop app: import media → build a 1:1 voice profile → use it live as a
mic voice changer (Mode A) or as streaming TTS + soundboard (Mode B), routed into a
virtual microphone.

**Consent:** only build profiles from your own voice or voices you have explicit
permission to use. The importer (Phase 2) records a consent acknowledgement in each
profile's `consent.json`, and the UI shows it on the profile card.

Primary target: **Windows 10/11 + NVIDIA RTX (CUDA, fp16)**. macOS (MPS) and Linux
(CUDA/CPU) are supported secondary targets.

## Install on Windows (one click)

Direct download: [dist/RVAU-Setup.exe](dist/RVAU-Setup.exe). See [CHANGELOG.md](CHANGELOG.md) for what changed.

Download **RVAU-Setup.exe** and double-click it. No admin rights and no
command line are needed. It installs into `%LOCALAPPDATA%\RVAU` and adds
Start menu and desktop shortcuts.

It downloads these while it runs, and shows progress in its window:

| Part | Size | Time |
|---|---|---|
| Python 3.12 (through the bundled `uv`) | ~30 MB | 1 min |
| PyTorch with CUDA and the other packages | ~3-4 GB | 10-30 min |
| FFmpeg shared build, put in the app folder | ~80 MB | 1 min |
| Voice engines and models (optional, ticked by default) | several GB | 20-60 min |
| VB-Cable virtual mic (optional) | 1 MB | asks for admin, then restart |

* If a download fails, run the installer again; finished parts are reused.
* You can skip the engines or VB-Cable in the installer and add them later
  with the buttons on the **System** page in the app.
* Uninstall from Windows Settings > Apps. It asks whether to keep your voices.
* To build the installer yourself: `installer/build_installer.sh` (needs `makensis`).

## Quick start (Windows, manual)

Easiest: double-click **`setup_windows.cmd`** in the unzipped folder. It installs
Python 3.12 and the FFmpeg *shared* build automatically if they are missing (run
`setup_windows.cmd -InstallPrereqs` to also install Git). Running it again is safe.
Don't paste the `.ps1` file's contents into a console; run it as a file:

```powershell
# first time on a fresh PC: installs Python 3.12, Git, FFmpeg (shared) via winget
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -InstallPrereqs
# afterwards / if prerequisites already exist
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
# re-check any time, including a live driver-latency probe
.\.venv\Scripts\python -m rvau.system.doctor --latency-test
```

Also install **VB-Audio Virtual Cable** (https://vb-audio.com/Cable/, run as admin,
reboot) and set both CABLE devices to 48000 Hz in *Sound settings → More sound settings*.
In Discord/OBS/games choose **CABLE Output** as the microphone.

macOS / Linux: `bash scripts/setup_unix.sh`. Linux virtual mic:
`.venv/bin/python -m rvau.system.doctor --create-linux-mic`.

## Building a voice dataset (Phase 2)

```powershell
.\.venv\Scripts\python -m rvau.pipeline.ingest --name "My Voice" --consent self `
    D:\clips\stream.mkv D:\clips\memo.m4a
# someone else's voice, with their permission, from a multi-speaker podcast:
.\.venv\Scripts\python -m rvau.pipeline.ingest --name "Alex" --consent authorized `
    --voice-owner "Alex Doe" --enroll D:\clips\alex_5s.wav D:\podcast\ep12.mp3
```

Useful flags: `--vocal-model mdx_voc_ft` (faster), `--vocal-model none` (already clean
speech), `--denoise mel_roformer` (hissy/phone audio), `--no-diarize`, `--speakers 2`,
`--profile-id <id>` (resume or add files). Separation models download to `models/` on
first use (several hundred MB). Speaker filtering needs `HF_TOKEN` (see the doctor).

## Voice engines and profiles (Phase 3)

One-time engine install (downloads several GB of models):

```powershell
.\.venv\Scripts\python -m rvau.engine.engines install all
```

GPT-SoVITS compiles two packages on Windows, so it needs the C++ build tools and CMake first:
`winget install Kitware.CMake` and
`winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`.

Then turn an ingested dataset into a profile and try TTS:

```powershell
.\.venv\Scripts\python -m rvau.engine.cloner build my-voice-1a2b3c
.\.venv\Scripts\python -m rvau.engine.cloner speak my-voice-1a2b3c "Hello chat!" --out hello.wav
.\.venv\Scripts\python -m rvau.engine.cloner speak my-voice-1a2b3c "Hello chat!" --out hybrid.wav --hybrid
```

`build` trains RVC automatically when there are 2+ minutes of clean speech and a 6 GB+ GPU
(`--rvc no` skips it, `--epochs N` overrides). Previews land in `tts/preview.wav` and
`rvc/preview_hybrid.wav` inside the profile folder.

| Engine | Used for | Where it runs |
|---|---|---|
| Applio RVC v2 (RMVPE + ContentVec) | long-form live conversion, TTS timbre pass | RVAU venv, in-process |
| Seed-VC (real-time DiT) | zero-shot live conversion | own venv, worker process |
| GPT-SoVITS v2ProPlus | streaming TTS (en, zh, ja, ko, yue) | own venv, local HTTP server |
| Coqui XTTS v2 | streaming TTS for fr, de, es, it, pt, pl, tr, ru, nl, cs, ar, hu, hi (non-commercial licence) | own venv, IPC worker |

## Architecture

```
            ┌──────────────── PySide6 desktop UI (Phase 5) ────────────────┐
            │ Voice Library · Live Mic Rack · Type-to-Speak · Soundboard   │
            └──────────────┬──────────────── WebSocket / REST ─────────────┘
                           │  (FastAPI on 127.0.0.1, separate process: UI never
                           │   shares a GIL with the audio or inference threads)
   ┌───────────────────────▼────────────────────────────────────────────────┐
   │ Engine process                                                         │
   │  ingest workers (Phase 2) ─► profile trainer (Phase 3, own process)    │
   │  TTS worker ─► lock-free ring buffer ─┐                                 │
   │  VC inference thread ◄─ mic ring ─────┤   PortAudio callback (Phase 4)  │
   │  soundboard voices ───────────────────┴─► mixer + ducking ─► CABLE In   │
   │                                                          └─► headphones │
   └────────────────────────────────────────────────────────────────────────┘
```

## Directory tree

Files marked ✅ exist now (all five phases).

```
rvau/                                   repo root
├── README.md                          ✅
├── pyproject.toml                     ✅ ruff / mypy --strict / pytest config
├── requirements.txt                   ✅ core deps (all phases)
├── requirements-cuda.txt              ✅ torch/torchaudio 2.11, cu128 index
├── requirements-cpu.txt               ✅ CPU + Apple MPS
├── requirements-dev.txt               ✅ pytest, mypy, ruff
├── setup_windows.cmd                  ✅ double-click setup for Windows
├── setup_env.py                       ✅ stdlib-only installer: GPU detect → torch → ORT → deps → doctor
├── main.py                            ✅ launches engine process + UI (--engine-only, --console)
├── RVAU.cmd                           ✅ double-click to start the app on Windows
├── scripts/
│   ├── setup_windows.ps1              ✅ winget prereqs + py launcher bootstrap
│   └── setup_unix.sh                  ✅
├── rvau/
│   ├── __init__.py                    ✅
│   ├── config.py                      ✅ paths, audio/ingest tunables, atomic settings.json
│   ├── system/                        ✅ Phase 1
│   │   ├── hardware.py                ✅ CUDA/MPS/CPU + fp16 policy, nvidia-smi probe
│   │   ├── ffmpeg.py                  ✅ CLI + codecs + shared-lib (torchcodec) check
│   │   ├── audio_devices.py           ✅ device list, VB-Cable/BlackHole/PipeWire, latency probe
│   │   └── doctor.py                  ✅ `python -m rvau.system.doctor`
│   ├── pipeline/                      ✅ Phase 2
│   │   ├── ingest.py                  ✅ orchestrator + CLI: media → clean dataset folder (resumable)
│   │   ├── extract.py                 ✅ ffprobe stream pick + FFmpeg decode to mono 48 kHz float
│   │   ├── separate.py                ✅ UVR5 zoo: BS-RoFormer / MDX-Net / Demucs, de-reverb, denoise
│   │   ├── vad.py                     ✅ Silero VAD (ONNX) in 10-min windows
│   │   ├── diarize.py                 ✅ pyannote target speaker, overlap removal, enrollment match
│   │   ├── slicer.py                  ✅ 3–10 s slicing at the quietest pause
│   │   ├── loudness.py                ✅ BS.1770 LUFS + look-ahead true-peak limiter
│   │   ├── scoring.py                 ✅ 5–15 s reference scoring (SNR, bandwidth, pitch, flow)
│   │   ├── consent.py                 ✅ consent record per profile
│   │   └── common.py                  ✅ spans, progress, cancellation
│   ├── profiles/                      ✅ Phase 3
│   │   ├── schema.py                  ✅ VoiceProfile (pydantic): zero_shot · rvc · tts sections
│   │   └── store.py                   ✅ thread-safe library CRUD, atomic writes
│   ├── engine/                        ✅ Phases 3–4
│   │   ├── cloner.py                  ✅ profile builder + VoiceRuntime (dual-engine loader) + CLI
│   │   ├── tts_engine.py              ✅ clause chunker, streaming queue, interrupt, RVC timbre pass
│   │   ├── engines.py                 ✅ installs/pins Applio, Seed-VC, GPT-SoVITS, XTTS
│   │   ├── asr.py                     ✅ faster-whisper prompt transcript
│   │   ├── ipc.py                     ✅ framed binary IPC for worker processes
│   │   ├── backends/
│   │   │   ├── rvc.py                 ✅ Applio RVC v2 training (subprocess) + conversion
│   │   │   ├── seed_vc.py             ✅ zero-shot conversion client
│   │   │   ├── gpt_sovits.py          ✅ api_v2 server lifecycle + streaming WAV client
│   │   │   └── worker_client.py       ✅ worker process manager
│   │   ├── workers/seedvc_worker.py   ✅ runs inside the Seed-VC venv
│   │   ├── audio_router.py            ✅ mic → VC → mixer → cable + monitor, ducking, limiter
│   │   ├── sola.py                    ✅ SOLA crossfade, noise gate, LiveConverter
│   │   ├── live_models.py             ✅ RVC (Applio realtime) + Seed-VC streaming models
│   │   ├── ringbuffer.py              ✅ lock-free SPSC float32 ring buffer
│   │   ├── soundboard.py              ✅ pads, TTS pre-render, .wav export
│   │   ├── hotkeys.py                 ✅ pynput global hotkeys (F1–F24, numpad)
│   │   └── session.py                 ✅ LiveSession + console harness
│   ├── api/                           ✅ Phase 5
│   │   ├── server.py                  ✅ FastAPI REST + /ws event stream, token auth, 127.0.0.1 only
│   │   ├── jobs.py                    ✅ one-at-a-time GPU job queue (import, build/train)
│   │   ├── events.py                  ✅ thread-safe WebSocket fan-out
│   │   └── models.py                  ✅ request validation (consent, ranges)
│   └── ui/                            ✅ Phase 5
│       ├── app.py, theme.qss          ✅ main window, dark theme, engine lifecycle
│       ├── client.py, state.py        ✅ engine process, async REST, WebSocket, shared state
│       ├── library_view.py            ✅ import (with consent), build/train, previews, jobs
│       ├── mic_rack.py                ✅ devices, voice, dials, mixer, meters, latency graph
│       ├── tts_deck.py                ✅ type-to-speak, voice settings, queue, history, export
│       ├── soundboard_grid.py         ✅ pads, hotkeys, drag-and-drop, edit/export
│       ├── system_view.py             ✅ health check, HF token, timing, hotkey editor
│       └── widgets/                   ✅ meters, latency badge/graph, dials, hotkey capture
├── tests/
│   ├── test_system_checks.py          ✅ Phase 1 probes
│   ├── test_pipeline.py               ✅ DSP units + end-to-end ingest through real FFmpeg
│   ├── test_engine.py                 ✅ profiles, IPC, HTTP streaming, TTS engine, builder
│   ├── test_realtime.py               ✅ ring buffer, SOLA, gate, router mix, soundboard, hotkeys
│   ├── test_api.py                    ✅ engine API: auth, library, jobs, live, TTS, soundboard, WS
│   └── test_ui.py                     ✅ Qt window against a real engine (offscreen)
├── models/        shared pretrained weights (RMVPE, ContentVec, UVR models) [git-ignored]
├── third_party/   Applio + GPT-SoVITS checkouts, Seed-VC venv, engines.lock.json [git-ignored]
├── data/
│   ├── voices/<profile_id>/   raw/ dataset/ reference/ rvc/ tts/ profile.json consent.json
│   ├── soundboard/
│   └── settings.json
└── logs/
```

## Using the app (Phase 5)

Double-click **`RVAU.cmd`** (or run `.venv\Scripts\python main.py`). The window starts
the engine in the background; the status bar turns green when it is connected.

1. **Voice Library → Import voice…** Drop in recordings, name the voice, say whose voice
   it is and tick the consent box. Import and build run in the background with a progress
   bar (RVC training can take 20–90 minutes; you can keep using the app).
2. **Live:** pick your mic, the virtual cable (auto-detected) and headphones, choose the
   voice, press **Load voice**, then **Start**. Pitch, index rate, formant and noise gate
   are dials (double-click resets one); the latency badge is green under 150 ms.
3. **Type to Speak:** type and press Ctrl+Enter. Speed, pitch, stability, style and seed
   are on the right. *Save as WAV* and *Add to soundboard* render the same text.
4. **Soundboard:** add or drop sound files, or render phrases in the loaded voice.
   Right-click a pad to set its hotkey, mode, volume or colour, or to export it.
5. **System:** health check, Hugging Face token (for speaker separation), voice changer
   timing, and global hotkeys.

Engine logs are in `logs\engine.log`. Developers can run the engine alone with
`python main.py --engine-only --port 8765 --token <secret>` and attach a UI with
`python main.py --attach 8765 --token <secret>`.

## Going live from the console (Phase 4)

Install a virtual cable first (VB-Cable on Windows), then in the RVAU folder:

```
.venv\Scripts\python -m rvau.engine.session --list-devices
.venv\Scripts\python -m rvau.engine.session --profile <id> --cable auto --monitor "Headphones"
```

`--input "USB Mic"` picks a microphone by part of its name (default: system mic).
`--engine rvc|seed-vc` forces an engine; otherwise RVC is used when the profile has
a trained model, else Seed-VC zero-shot. In Discord/OBS, choose **CABLE Output** as the mic.

Type a sentence and press Enter to speak it in the cloned voice. Slash commands:
`/pitch N`, `/index X`, `/formant N`, `/gate DB`, `/bypass`, `/live`, `/duck on|off`,
`/speed X`, `/pads`, `/pad ID`, `/addpad TEXT`, `/addfile PATH`, `/stats`, `/quit`.

Hotkeys work while the window is in the background: F1–F8 play pads, F9 stops speech,
F10 toggles bypass, F11 toggles the voice on/off, F12 stops all pads.

Latency (mic in to cable out): RVC about 120–150 ms on an RTX card (80 ms block +
32 ms SOLA + inference + WASAPI buffers). Seed-VC zero-shot is heavier, about
250–350 ms, so train an RVC model for live use. `/stats` shows the live figure.

## Environment decisions

| Item | Choice | Why |
|---|---|---|
| Python | 3.12 (3.11–3.13 OK) | current torch/numpy/librosa need ≥3.11; upstream voice repos lag 3.14 |
| PyTorch | 2.11 + cu128 | newest release with a matching torchaudio (2.11) and torchcodec (0.11); cu128 covers RTX 20–50 series |
| Precision | fp16 on compute ≥7.0, fp32 on GTX 16xx/Pascal | GTX 16xx returns NaNs in RVC/HuBERT under fp16 |
| ONNX Runtime | onnxruntime-gpu on CUDA, onnxruntime on CPU | UVR/MDX separation models are ONNX |
| Vocal isolation | audio-separator (UVR5 model zoo) | MDX-Net, Demucs v4 and UVR De-Echo/De-Reverb from one API |
| FFmpeg | shared build on Windows | torchcodec (used by pyannote 4) loads FFmpeg DLLs at runtime |
| UI | PySide6 + FastAPI/WebSocket engine process | native dark UI, and DSP/inference stay off the UI process |
| Host API | WASAPI shared @ 48 kHz | lowest stable latency without ASIO; matches VB-Cable/Discord rate |

## Doctor exit codes

`0` ready · `1` blocking problem · `2` ready with warnings. `--json` emits the same
results for the UI's system panel.
