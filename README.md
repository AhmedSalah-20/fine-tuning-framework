# Ooredoo AI Framework

A reusable LoRA/QLoRA fine-tuning and data-pipeline platform for building a Tunisian Darija
voice assistant — speech-to-text, a chat LLM, and text-to-speech, each fine-tuned from open
base models and served through one web interface.

Built as a FastAPI + Jinja2 + vanilla-JS app — no frontend framework, no build step. Two
roles: **Administrateur** (everything — user management plus every MLOps Engineer capability)
and **MLOps Engineer** (everything below except user management).

---

## Quick Start (TL;DR)

> Full detail for each step is below — this is the minimum to get the app running.

```powershell
# 1. Clone and enter the project
git clone <repo-url>
cd ooredoo-ai-framework

# 2. Create and activate the main virtual environment
python -m venv venv
.\\venv\\Scripts\\Activate.ps1

# 3. Install PyTorch (GPU build — MUST come before requirements.txt)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 4. Install all other dependencies
pip install -r requirements.txt

# 5. Copy and configure the environment file
copy .env.example .env
# Edit .env and add your HF_TOKEN at minimum

# 6. Start the app
python backend/app.py
# → Open http://localhost:8000/dashboard in your browser
```

## What this actually does

- **Data & Model Setup** — turns a raw dataset (Hugging Face, local CSV/JSONL/Parquet, or a local
  audio folder) into a clean, versioned Gold dataset for one of three modalities: STT, LLM, or
  TTS. TTS supports two different model architectures, selected per pipeline run.
- **LoRA & Quantization** — configure and launch a fine-tuning run against a Gold dataset:
  LoRA rank/alpha/dropout, optional 4-bit quantization, environment presets (local vs. Kaggle
  scale).
- **Grid Search & Optuna** — sweep hyperparameters automatically instead of one run at a time,
  for all three modalities.
- **Benchmarking** — compare completed runs side by side on real metrics (loss, WER, adapter
  size, training time), and deploy the winner with one click.
- **Inference Test** — try a specific completed run's own adapter directly, right after
  training finishes, before deciding whether it's worth deploying — deliberately separate from
  the Voice Chatbot's currently-deployed model, which this never touches.
- **Voice Chatbot** — a real, working demo of the trained pipeline end to end: speak or type →
  Whisper transcribes → the fine-tuned LLM replies → the fine-tuned TTS model speaks the reply
  back, in the browser.
- **Executive Overview** — a live dashboard: real GPU/RAM/disk usage, real per-modality dataset
  stats, a live view of the actual repository structure.

## Two supported TTS architectures

This project deliberately supports two different TTS models rather than committing to one,
and lets Benchmarking's own comparison tooling decide which one performs better on real
results:

- **Chatterbox** (MIT license, native Arabic support) — trained and validated on Kaggle
  (real listening tests, not just loss numbers). Runs as a **separate microservice**
  (`tts_service/`) in its own Python environment — see *Two environments*, below.
- **SpeechT5** (permissive license, standard `transformers` training loop) — trained and
  validated locally, single launch through a 10-trial Optuna sweep, independently reproduced
  twice.

---

## Two environments — read this before installing anything

This project needs **two separate Python virtual environments**, because Chatterbox's
package needs a newer PyTorch than everything else in the project uses. Installing the wrong
thing in the wrong environment is the single most common way to break this setup — see
*Troubleshooting* in the practical guide if that happens.

| | Main venv (`venv`) | TTS venv (`venv-chatterbox`) |
|---|---|---|
| Runs | `backend/app.py` (the whole web app) | `tts_service/app.py` (TTS synthesis only) |
| PyTorch | `2.5.1` | `2.6.0` |
| Requirements file | `requirements.txt` | `tts_service/requirements.txt` |
| Required to use the app at all? | Yes | No — only needed for TTS playback in the Voice Chatbot; everything else (training, Benchmarking, STT, LLM chat) works without it |

---

## Installation

### Prerequisites

Before starting, make sure you have:

- **Python 3.11.9** (the version this project was built and tested on — other 3.11.x should
  work, other major versions are untested)
- **CUDA 12.1** compatible GPU drivers (for GPU training — CPU-only is possible but slow)
- **ffmpeg** installed as a system binary and on `PATH` — needed for audio decoding of
  browser mic recordings (WebM/Opus format). Verify with `ffmpeg -version` in any terminal.
  Install from [ffmpeg.org](https://ffmpeg.org) or a package manager if missing.
- **Git** (to clone the repo)

### Step 1 — Environment file

```powershell
copy .env.example .env
```

Open `.env` and fill in at minimum:

```env
HF_TOKEN=hf_your_token_here   # from https://huggingface.co/settings/tokens
```

The `HF_TOKEN` is needed to download datasets from the Hugging Face Hub without hitting
rate limits. All other `.env` fields are optional — see `.env.example` for details.

### Step 2 — Main venv (required)

```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
```

Your terminal prompt must show `(venv)` before continuing. Install PyTorch **first**,
from its own index — not from `requirements.txt`, which deliberately doesn't pin it
(see that file's own header for why):

```powershell
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Verify GPU is available after installing:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# Should print: 2.5.1+cu121 True
```

### Step 3 — TTS venv (optional — only if you want spoken replies)

```powershell
python -m venv venv-chatterbox
.\\venv-chatterbox\\Scripts\\Activate.ps1
pip install -r tts_service/requirements.txt
```

> **Note:** If `pip install` fails with a `ResolutionImpossible` error related to `fastapi`
> and `gradio`, install in two passes:
> ```powershell
> pip install chatterbox-tts==0.1.7 --extra-index-url https://download.pytorch.org/whl/cu121
> pip install -r tts_service/requirements.txt --no-deps
> ```

### Step 4 — Point the app at your trained adapters

Edit `configs/inference_config.yaml` — one `adapter_path` per modality (STT, LLM, TTS),
plus a reference audio clip for TTS voice conditioning. This is the **only** file that needs
editing to go from "untrained base models" to "your fine-tuned ones" — no source code changes
needed. See the [Practical Guide](PRACTICAL_GUIDE.md) for the exact fields and an annotated
example.

---

## Running it

```powershell
# Terminal 1 — the main app (required)
.\\venv\\Scripts\\Activate.ps1
python backend/app.py
# → http://localhost:8000/dashboard

# Terminal 2 — TTS voice output (optional)
.\\venv-chatterbox\\Scripts\\Activate.ps1
python tts_service/app.py
# → serves the main app's /api/tts/synthesize calls on port 8001
```

Both need to already be running before you open the Voice Chatbot tab if you want spoken
replies — the main app works fine on its own for everything else.

> **Tip:** Use the `add_stop_button.ps1` helper to add a stop/restart control to each
> terminal window — useful when iterating quickly during training.

---

## Running it with Docker

Alternative to the two-venv setup above — same two-process split, expressed as containers
instead of local virtual environments:

```bash
docker compose up --build
```

Needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed on the host for GPU access — without it, remove the `deploy.resources.reservations`
blocks in `docker-compose.yml` and both services fall back to CPU. `docker compose up --build
app` runs just the main app, skipping TTS playback (same "TTS is optional" story as the venv
setup). See `Dockerfile` / `tts_service/Dockerfile` / `docker-compose.yml`'s own comments for
the real reasoning behind each install step — several are working around real, previously-hit
dependency conflicts (`chatterbox-tts`'s own `torch`/`transformers` version requirements),
not arbitrary choices.

---

## Key configuration files

| File | What it controls |
|---|---|
| `.env` | HF token, optional TTS service URL, optional SMTP email config |
| `configs/inference_config.yaml` | Which trained adapter the Voice Chatbot uses for each modality — **edit this after training to go live** |
| `configs/llm_config.yaml` | LLM training defaults (model, LoRA params, dataset slices) |
| `configs/stt_config.yaml` | STT (Whisper) training defaults |
| `configs/tts_config.yaml` | TTS training defaults (shared across both architectures at the YAML level) |

---

## End-to-end workflow (first time)

For a complete first-time walkthrough — building a dataset, launching a training run,
comparing results, and deploying — see the **[Practical Guide](PRACTICAL_GUIDE.md)**.

In brief:

```
1. Data & Model Setup tab  →  build a Gold dataset  →  note the run_id
2. LoRA & Quantization tab  →  paste run_id, configure LoRA, launch training
3. Inference Test tab  →  try the run's output directly (won't affect live chatbot)
4. Benchmarking tab  →  compare runs, deploy the winner to inference_config.yaml
5. Voice Chatbot tab  →  test the full end-to-end pipeline with speech I/O
```

---

## CI

`.github/workflows/ci.yml` runs on every push/PR to `main`: a CPU-only import + authenticated-
request smoke test (catches the app failing to start or a route silently breaking — the exact
class of bug a real dependency bump caused on 2026-08-22, see `CLAUDE.md`), plus a build check
for both Docker images. No GPU on GitHub-hosted runners, so it can't run real training — that
stays a manual, local/Kaggle step.

---

## Hardware notes

This project is built around a real constraint, not a hypothetical one: **local development
happens on a weak GPU** (a 3GB card, in the environment this was actually built and tested
on). Every local-facing config defaults to small models and small data slices for exactly this
reason — full-scale training (larger models, full datasets, multi-epoch runs) is meant to run
on Kaggle instead, using the same code and the same configs, just scaled up.

If your own machine has substantially more VRAM, you can safely raise the defaults — the
platform doesn't hard-code the weak-GPU assumption anywhere, it's just the sensible starting
point given what this was actually developed against.

The intended workflow is **local first, Kaggle after**: prove the pipeline works cheaply and
quickly on a small scale locally, then scale up with confidence.

---

## Project structure

```
ooredoo-ai-framework/
├── backend/
│   └── app.py                  # the main FastAPI app — routes, auth, everything
├── tts_service/
│   ├── app.py                  # standalone Chatterbox TTS microservice
│   └── requirements.txt        # separate venv-chatterbox dependencies
├── frontend/
│   ├── templates/               # Jinja2 templates (one per tab)
│   └── static/                  # script.js, style.css, generated_audio/
├── src/
│   ├── base/                    # shared infra: config, training orchestration,
│   │                            #   persistence, benchmarking, deployment
│   ├── pipelines/                # STTPipeline / LLMPipeline / TTSPipeline
│   ├── trainers/                 # one trainer per model type + TTS architecture
│   └── inference/                 # STTEngine / LLMEngine / TTSClient (Chatterbox,
│                                  #   HTTP to tts_service) / SpeechT5Engine (in-
│                                  #   process) — routed per-call by tts_router.py's
│                                  #   TTSEngineRegistry based on the deployed
│                                  #   adapter's own recorded architecture
├── configs/                     # one YAML per modality, plus inference_config.yaml
├── outputs/                     # Gold datasets, trained adapters, run results
│                                # (not committed — see .gitignore)
├── .env.example                 # template for your .env file — copy and fill in
├── requirements.txt             # main venv
└── CLAUDE.md                    # full engineering log — see below
```

---

## Current status

Every core workflow — Data & Model Setup, LoRA & Quantization, Grid Search, Optuna, Benchmarking,
Voice Chatbot, Executive Overview — is built and confirmed working locally for all three
modalities, with real results, not just working code paths. Full detail, including every real
bug found and fixed along the way, lives in **`CLAUDE.md`** — a genuinely complete engineering
log, not a summary. Two Kaggle-side training runs (a scaled-up STT model, an LLM
hyperparameter sweep) were in progress as of the last local session; check `CLAUDE.md`'s own
`§0.2` for their current status rather than assuming either finished.

---

## Documentation

- **This file** — what the project is, how to install and run it.
- **[`PRACTICAL_GUIDE.md`](PRACTICAL_GUIDE.md)** — how to actually use it: building
  a dataset, launching training, reading Benchmarking results, using the Voice Chatbot.
- **`CLAUDE.md`** — the full engineering log: every architecture decision, every real bug and
  its fix, current status of every component. The authoritative source for "is X actually
  done" — if this README and `CLAUDE.md` ever disagree, trust `CLAUDE.md`.
