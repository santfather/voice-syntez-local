# VOICE_SYNTEZ: local studio for voicing Russian dialogues

[![CI](https://github.com/santfather/voice-syntez-local/actions/workflows/ci.yml/badge.svg)](https://github.com/santfather/voice-syntez-local/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![License: MIT](https://img.shields.io/badge/code%20license-MIT-green)

**English** · [Русский](README.ru.md)

VOICE_SYNTEZ turns a script written as `Speaker: line` into a single, mixed audio track. Each
speaker gets a voice cloned from a short reference recording, and every line goes through a
Russian text pipeline (numbers, the letter «ё», stress marks, a custom pronunciation dictionary)
before it reaches the model. Everything runs offline on a Mac: the internet is only needed to
install dependencies and download model weights.

> Screenshots and an audio sample are coming soon.

## What it does

| Tab | Purpose |
|---|---|
| **Voices** | Voice library: clone from reference audio, recording-quality checks (clipping, bandwidth, gender), compare one voice across engines, emotion and intonation profiles |
| **Dialogue** | Parse the script by speaker, assign voices, keep several takes per line, automatic quality checks, timeline, full render, project export and import |
| **Plain text** | Voice a whole `.txt`/`.md` file with one voice, with suggestions for the pronunciation dictionary |
| **Self-recording** | Record the dialogue yourself from the browser microphone: roles, takes, light processing, assembled into one MP3 |
| **Dictionary** | Pronunciation rules (stress and «ё») that override automatic choices, with a "what the model will hear" preview |
| **Models** | Download, delete and unload model weights, clear caches |

The engine is chosen **per voice**, so one dialogue can mix five engines:
[F5-TTS](https://github.com/SWivid/F5-TTS) (Russian fine-tune, default),
XTTS v2 and its Russian fine-tune, Qwen3-TTS 1.7B and Kokoro-ru. If an engine's weights are
missing, it falls back to F5 instead of failing the render.

## Tech stack

- **Backend:** Python 3.11, FastAPI, Uvicorn, SQLite with versioned migrations
- **ML:** PyTorch (Apple MPS with CPU fallback), F5-TTS, Coqui XTTS v2, Qwen3-TTS, Kokoro,
  Whisper (transcription), RUAccent (stress), local LLM through Ollama (intonation analysis)
- **Audio:** librosa, pyloudnorm (LUFS normalisation), pydub/ffmpeg, soundfile
- **Frontend:** vanilla JavaScript ES modules, no build step
- **Quality:** pytest (1500+ tests that run without model weights), ruff, GitHub Actions

## Architecture

```mermaid
flowchart LR
    UI["Browser dashboard<br/>(vanilla JS)"] -->|REST| API["FastAPI backend"]
    API --> TP["Text pipeline<br/>numbers · ё · dictionary · stress"]
    API --> Q["Job queue<br/>(one at a time)"]
    API --> DB[("SQLite<br/>projects · lines · takes")]
    Q --> AP["Audio pipeline<br/>chunking · QA · takes"]
    AP --> SUP["Engine supervisor<br/>restarts · DEGRADED · memory guard"]
    SUP --> W1["F5-TTS worker"]
    SUP --> W2["XTTS worker"]
    SUP --> W3["Qwen3 / Kokoro workers"]
    AP --> MIX["Mixing & export<br/>LUFS · MP3 · SRT/VTT · stems"]
    API -.->|optional| LLM["Ollama LLM<br/>intonation hints"]
```

More detail on layers, workers and the database schema is in
[`docs/architecture.md`](docs/architecture.md).

## Engineering highlights

- **Crash isolation.** Every TTS engine runs in its own worker process, started with `Popen`
  rather than `fork` (forking after Metal/MPS init is a known crash source on macOS). A native
  crash (SIGABRT, SIGSEGV, out-of-memory kill) only takes down the worker: the supervisor
  records the signal and reason, starts a replacement, and after repeated crashes moves the
  engine to a `DEGRADED` state with a cool-down instead of restarting in a loop.
- **Hung inference is killed, not waited on.** Each synthesis chunk has a timeout; since a
  native call cannot be interrupted from outside, the worker process is terminated and
  replaced so the queue never stalls behind it.
- **Memory budget.** Engines are loaded lazily and stay warm, but a memory guard checks the
  projected footprint before loading a model, tracks worker RSS and system pressure, and
  unloads idle engines, so a 16 GB laptop can run several large models.
- **Recoverable state.** Audio files are written atomically (`.part` file, validation, then
  `os.replace`). On startup, anything left "rendering" is marked as interrupted with a reason,
  and finished lines are kept, so a crash in line four never loses lines one to three.
- **Russian text pipeline.** Numbers, units, abbreviations and Latin words are expanded into
  Russian words, «ё» is restored from a dictionary plus a homograph model, stress is placed by
  RUAccent, and user dictionary rules always win. A preview shows exactly what the model will
  receive.
- **LLM with guard rails.** An optional local LLM (Ollama) suggests intonation and flags
  ambiguous words, but it can only return annotations against the source text: it never
  rewrites text or places stress. Its quality is measured on a gold corpus with a benchmark
  harness in `tools/`.
- **Tests without weights.** The test suite swaps real models for a stub engine and synthetic
  audio, so all of it runs on a plain Linux CI runner. Tests that need real weights are gated
  behind environment variables.

## Requirements

- macOS on Apple Silicon (M1 or later) with at least 16 GB of RAM. Loaded engines stay in
  memory: F5-TTS uses about 1.4 GB, base XTTS about 1.9 GB, the Russian XTTS fine-tune about
  5.2 GB, Qwen3-TTS about 4.9 GB and Kokoro-ru about 0.7 GB.
- Python 3.11 (`brew install python@3.11`)
- ffmpeg (`brew install ffmpeg`), needed for MP3 and m4a/mp3 references

The test suite also runs on Linux without a GPU.

## Quick start

```bash
bash VOICE_SYNTEZ.command
```

The launcher finds Python 3.11+, creates `venv` if needed, installs dependencies, starts the
backend on the first free port from 8000 and opens the browser. You can also double-click
`VOICE_SYNTEZ.command` in Finder. Manual setup:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./run.sh                                   # http://127.0.0.1:8000
./venv/bin/python tools/doctor.py          # check Python, packages, ffmpeg, weights, port
```

F5-TTS weights download on first start; other engines are downloaded from the **Models** tab.
See [`docs/install.md`](docs/install.md) for manual downloads and optional packages.

## Tests

```bash
./venv/bin/python -m pytest      # no model weights needed: stub engine and synthetic audio
ruff check .
```

See [`docs/testing.md`](docs/testing.md) for test groups and real-model runs.

## Project layout

```text
backend/     FastAPI app: engines and workers, synthesis pipeline, database, queue, resources
frontend/    dashboard without a build step: index.html + ES modules + style.css
tools/       doctor, benchmarks, corpus generators, diagnostics, smoke test
tests/       pytest suite (stub engine, no models loaded)
benchmarks/  gold corpus for the LLM analyser and the prosody-transfer corpus
docs/        user guide, API reference, architecture, operations (in Russian)
reports/     engineering reports: full audit, crash audit, performance
ui-design/   static design reference (Next.js mock-up), not used at runtime
```

## Documentation

Detailed documentation is in Russian and lives in [`docs/`](docs/README.md): installation,
a tab-by-tab guide, the synthesis and text pipelines, the API reference, architecture,
operations and known issues.

## License

The source code is released under the [MIT License](LICENSE).

Model weights are not part of this repository and keep their own licenses. F5-TTS weights
(including the Russian fine-tune `Misha24-10/F5-TTS_RUSSIAN`) are **CC-BY-NC-4.0**. XTTS v2
weights and the `Ftfyhh/xttsv2_banana` fine-tune fall under the **Coqui Public Model License**,
which is non-commercial. Qwen3-TTS is Apache-2.0 and Kokoro-ru weights are OpenRAIL. Because
some of the supported models are non-commercial, using the full application commercially
requires separate permission from those rights holders.
