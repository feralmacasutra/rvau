# Changelog

## 0.5.10
- XTTS: pin transformers 5.23 in its venv. transformers 5.24+ changed generate()'s cache handling,
  so XTTS failed with "'NoneType' object has no attribute 'get_seq_length'". Verified with the
  XTTS worker's load + streaming speak path on transformers 5.23 (fails on 5.24-5.27).

## 0.5.9
- XTTS: install `six` (coqui-tts imports it without declaring it; builds failed with
  "No module named 'six'"). The XTTS install step now imports the model code, so a missing
  dependency fails the install instead of the voice build.
- Voice Library shows which TTS engine a voice uses (XTTS or GPT-SoVITS).

## 0.5.8
- French TTS (and German, Spanish, Italian, Portuguese, Polish, Turkish, Russian, Dutch, Czech,
  Arabic, Hungarian, Hindi) via Coqui XTTS v2 in its own venv as a streaming worker. Profiles whose
  recordings aren't en/zh/ja/ko/yue now build TTS with XTTS instead of failing. "Install voice
  engines" adds it (~2 GB model). XTTS v2 weights are under the Coqui Public Model License
  (non-commercial use only).

## 0.5.7
- Live: a voice-conversion error no longer falls back to the dry mic without warning. The voice
  channel stays silent, the error shows in the status bar and meters, and conversion retries.
- Seed-VC live worker re-initialises its stream after a restart.
- GPT-SoVITS: first start may take up to 15 minutes; output goes to `logs/gpt-sovits.log`.

## 0.5.6
- Audio devices: host APIs ranked WASAPI > MME > DirectSound > WDM-KS, falling back to the next one
  if a device fails to open. Fixes "WdmSyncIoctl ... GLE=0x490".
- WASAPI streams resample automatically for devices that aren't set to 48 kHz.
- A "virtual mic" set to normal speakers switches back to the detected VB-Cable.

## 0.5.5
- GPT-SoVITS venv: torchcodec pinned to 0.11 (matches torch 2.11).
- FFmpeg: always uses the app's own FFmpeg 8.1 shared build; skips FFmpeg versions newer than
  torchcodec supports.

## 0.5.4
- Setup no longer installs CPU onnxruntime over onnxruntime-gpu (fixed WinError 5); pip steps retry once.

## 0.5.3
- A rebuild retries a TTS step that failed before; a failed import removes its half-written folder.
- Seed-VC: transformers pinned below 5.

## 0.5.2
- librosa pinned to 0.x and audioread added (audio-separator needs it).

## 0.5.1
- Transcription decodes audio itself, avoiding the PyAV `metadata_errors` crash.
- Seed-VC installs on Windows without a C++ compiler (webrtcvad-wheels).
- System page installs log to `logs/install-<task>.log`; "install all" keeps going past a failed engine.
- Installer closes a running RVAU and reuses the existing environment.

## 0.5.0
- One-click Windows installer (`dist/RVAU-Setup.exe`): Python 3.12 via uv, CUDA PyTorch, app-local FFmpeg,
  optional voice engines and VB-Cable, shortcuts, uninstaller.
- Voice engines download without git; GPT-SoVITS on Windows needs no build tools.
- System page buttons: Install voice engines / FFmpeg / VB-Cable.
- Phases 1-5: environment, ingestion, voice profiles + TTS, real-time router/soundboard/hotkeys, desktop UI.
