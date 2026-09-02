# Practical Guide

How to actually use the Ooredoo AI Framework, tab by tab. For architecture and engineering
history, see `CLAUDE.md` instead — this file is about *doing things*, not *why they work*.

Assumes the app is already installed and running — see the main `README.md` if not.

---

## Quick Reference Cheat Sheet

Common tasks at a glance — full details for each step are in the sections below.

| Task | Where | Key input needed |
|---|---|---|
| Build a Gold dataset | **Data & Model Setup** tab | Source type + path/repo id |
| Start a single training run | **LoRA & Quantization** tab | `run_id` from step above |
| Sweep hyperparameters automatically | **LoRA & Quantization** tab → Grid Search or Optuna | `run_id` + axes/values or trial count |
| Try a run's output before deploying | **Inference Test** tab | Select run from list |
| Compare runs & pick the best | **Benchmarking** tab | Select 2+ runs |
| Deploy a run to the live chatbot | **Benchmarking** tab → Deploy button | Winning run selected |
| Talk to the trained assistant | **Voice Chatbot** tab | `tts_service` running (for audio replies) |
| Check GPU/RAM/disk health | **Executive Overview** tab | — |
| Change which adapter is live | Edit `configs/inference_config.yaml` | New adapter path |

### run_id format

Every dataset build and training run generates a unique `run_id` — e.g. `tts_20260819_211604_c56afd`.
The format is `{type}_{YYYYMMDD}_{HHMMSS}_{6-char-hash}`. Dataset ids and training run ids are
different objects but share the same parent folder on disk (`outputs/gold/{type}/` and
`outputs/adapters/{type}/` respectively). The UI always shows which kind is which.

---

## Roles

Two roles, chosen at login:

- **Administrateur** — everything: user management, plus every MLOps Engineer capability below.
- **MLOps Engineer** — everything below except user management: Data & Model Setup, LoRA &
  Quantization, Active Training, Inference Test, Benchmarking, Voice Chatbot, Executive
  Overview. This guide covers those tabs — an Administrateur account sees the identical
  workflow for all of them, plus its own separate User Management panel.


## Configuration Reference

The framework has two layers of configuration — training config (what the model trains on)
and inference config (what the live chatbot uses). These are deliberately separate so you can
train many runs without touching the live deployment.

### Training configs (`configs/*.yaml`)

Each modality has its own config file with sensible local defaults:

| File | Controls | Key fields to know |
|---|---|---|
| `configs/llm_config.yaml` | LLM training | `model_id`, `lora_r`, `lora_alpha`, `max_samples`, `num_train_epochs` |
| `configs/stt_config.yaml` | Whisper STT training | `model_id`, `lora_r`, `max_samples`, `language` |
| `configs/tts_config.yaml` | TTS training (both architectures) | `architecture`, `num_train_epochs`, `max_samples` |

You generally don't need to edit these directly — the LoRA & Quantization tab's UI controls
override the relevant fields per run. Editing the files is only useful for changing defaults
that aren't exposed in the UI (e.g. `language` for STT).

### Inference config (`configs/inference_config.yaml`)

This is the **single most important file to update after training** — it tells the live Voice
Chatbot which adapter to load for each modality.

```yaml
stt:
  adapter_path: "path/to/your/stt/adapter"   # folder saved by a real STT training run

llm:
  model_id: "Qwen/Qwen2.5-0.5B-Instruct"     # base model — must match what the adapter was trained against
  adapter_path: "path/to/your/llm/adapter"
  use_4bit: false                             # set true only if model doesn't fit in VRAM otherwise

tts:
  adapter_path: "path/to/your/tts/adapter"   # Chatterbox or SpeechT5 adapter
  reference_audio_path: "path/to/voice.wav"  # reference clip for Chatterbox voice cloning
  speecht5_device: "cpu"                     # use "cuda" only if you have confirmed VRAM headroom
  speecht5_max_length: 1024
```

The Benchmarking tab's **Deploy** button writes this file automatically — you only need to
edit it by hand if you want to point at an adapter that isn't in the framework's own
`outputs/` folder (e.g. a Kaggle-downloaded adapter).

---

## 1. Build a Gold dataset — Data & Model Setup tab

Every training run needs a Gold dataset first. This tab turns a raw source into one.

1. **Pipeline Type** — LLM, STT, or TTS.
2. **If TTS: pick an Architecture** — Chatterbox or SpeechT5. This matters more than it looks:
   the two produce *differently-shaped* Gold datasets (different columns entirely), and a
   dataset built for one will fail immediately if you try to train the other architecture
   against it. If you're not sure which one you need, check what you're about to train in the
   LoRA & Quantization tab first.
3. **Dataset Source** — `huggingface` (a Hub repo id), or `jsonl`/`csv`/`parquet`/`audio_folder`
   for a local file/folder.
4. **Path** — the Hub repo id, or the local file/folder path.
5. **Advanced Configuration** (optional, sensible defaults exist) — train/val split size, a
   `max_samples` debug limit (useful for a fast local smoke test instead of processing a full
   dataset), audio/text column names for STT and TTS, min/max audio duration, and a few text
   cleanup toggles (deduplicate, drop empty columns, fix mojibake encoding).
6. **Run** — this actually processes the data (load → clean → build targets), not just
   validates the form. Real ML libraries loading real files — for a large dataset this can take
   a while, that's expected.

When it finishes, it prints a **run_id** (e.g., `tts_20260819_211604_c56afd`) and shows a real
preview. **Copy this id** — you'll need it in the next step. This id refers to the *dataset*,
not a training run; the two are different things that happen to share the same parent folder
on disk (`outputs/gold/{type}/`).

## 2. Launch training — LoRA & Quantization tab

1. **Model Type** — must match what you built in step 1.
2. **Dataset run_id** — the id from step 1.
3. **LoRA settings** — rank (`r`), `alpha`, `dropout`. Higher rank = more trainable parameters
   = more capacity, but not always better results — worth actually comparing (see Grid
   Search/Optuna below) rather than guessing.
4. **4-bit quantization** (`use_4bit`) — only turn this on if your model genuinely doesn't fit
   in memory otherwise. It trades real output quality for memory savings; don't enable it by
   default "just in case."
5. **Environment** — Local or Kaggle. Local defaults to small models and small data slices on
   purpose — see *Local vs. Kaggle*, below.
6. **Launch Training** — starts immediately, live progress (loss, eval metrics) streams into
   the page as it runs.

**Grid Search** and **Optuna**, same tab: instead of one configuration, sweep several
automatically.
- **Grid Search** — pick 2 axes (e.g., `lora_r` and `learning_rate`) and a small set of values
  for each; every combination gets trained, one at a time, in sequence.
- **Optuna** — set a number of trials; each trial samples hyperparameters intelligently based
  on how previous trials performed, rather than exhausting every combination blindly. Usually
  a better use of a limited number of runs than Grid Search once you have more than 2 axes
  worth exploring.

Both write real, individually-comparable results — head to Benchmarking next to actually look
at them.

## 3. Test a specific run — Inference Test tab

Try a run's real output right after training finishes, before deciding whether it's worth
deploying — deliberately separate from Benchmarking's Deploy button (step 4, below), which
changes the shared model every other tab (Voice Chatbot included) actually uses. Testing a run
here never touches that shared deployment.

1. **Modalité** — LLM, STT, or TTS.
2. **Run à tester** — pick any completed, eligible run from the list — same eligibility rule
   Benchmarking uses (a real training run with a real saved adapter on disk).
3. **Input** — a message for LLM, a mic recording for STT, or text for TTS — then **Run Test**.
4. **Result** — the real model output (text, transcript, or playable audio), plus a
   *resolved* line showing exactly which base model and adapter path actually got used. This
   matters more than it looks: a run's adapter may have been trained against a different base
   model than whatever `inference_config.yaml` currently defaults to (e.g. a Kaggle-scale 7B
   LLM adapter vs. the small local stand-in) — this line is how you confirm the right one
   loaded, not a guess.

⚠️ Each test loads a fresh copy of the model, runs it once, and releases it — it never touches
the Voice Chatbot's already-loaded, currently-deployed model, and it's forced to run on CPU
specifically so it can't compete for GPU memory with whatever's already running. Expect it to
be slower than the Voice Chatbot's own replies for exactly that reason.

⚠️ Testing is refused (a clear message, not a silent failure) while a real training run or
sweep is active for that same modality — same GPU, same conflict Active Training already
guards against.

## 4. Compare results and deploy — Benchmarking tab

1. **Modalité** — pick LLM, STT, or TTS.
2. **Afficher** — "Runs comparables" (only ones with real, executed training steps) or
   "Tous (rejets inclus)" (everything, including runs that failed or never actually trained —
   shown with the real reason why, not just hidden).
3. **Select 2+ runs** to compare side by side — real metrics, real hyperparameters, not just
   labels.
4. **Deploy** the best one — this writes its adapter path into
   `configs/inference_config.yaml`, making it the one actually used for live inference (Voice
   Chatbot, or any other consumer of that modality).

⚠️ **One real thing to know before deploying a TTS run specifically**: `inference_config.yaml`
has *one* `tts.adapter_path` slot, shared regardless of which TTS architecture the run used —
the actual engine used for a given request is resolved fresh, per call, from that adapter's own
`architecture.json`, via `tts_router.py`'s registry. The two architectures behave differently
on a mismatch, though:
- **SpeechT5** picks up a new deploy on the very next synthesize call, in-process, no restart
  needed — confirmed via direct testing.
- **Chatterbox**, via the separate `tts_service` process, loads its model once at startup and
  refuses to load an adapter whose `architecture.json` doesn't say `"chatterbox"` — a real,
  loud `RuntimeError` at startup, not a silent fallback (confirmed via direct testing). But if
  `tts_service` was already running *before* a new Chatterbox deploy, it has no live-refresh
  mechanism the way SpeechT5 does — the running process keeps serving whatever it loaded at its
  own startup until you restart it (this half is read from source, not independently re-tested
  this session).

If TTS output suddenly sounds off or `tts_service` won't start after a deploy, check
`inference_config.yaml`'s `tts.adapter_path` first, and confirm it actually points at an
adapter trained for the architecture you expect — and restart `tts_service` if you just
deployed a new Chatterbox run.

## 5. Try it — Voice Chatbot tab

The actual demo: speak (mic button) or type, and get a real reply, spoken back.

- **Active Model panel** — shows which adapter is currently deployed for each modality (from
  step 3, above).
- **Generation Config** — temperature, top-p, max new tokens for the LLM's reply.
- Recording → transcribed text appears in the input box for you to review/edit before sending
  — nothing gets sent to the LLM without that review step.
- TTS playback needs `tts_service` running separately (see the main README) — if it's not,
  you'll see a clear warning icon on the message instead of a silent failure.

⏱️ **Chatterbox TTS on a weak local GPU is slow** — real, measured cost is several minutes per
reply on CPU (Chatterbox doesn't fit this project's target local GPU even for inference, so it
runs on CPU locally). Expected, not a bug — a spinner shows while it works.

## 6. Check the platform's own health — Executive Overview tab

Real, live numbers, not a mockup: current VRAM/RAM/disk usage, the most recently built Gold
dataset per modality (row counts, split, build date), and a live view of the actual repository
structure. Useful as a first check if something's behaving unexpectedly — e.g., confirming a
new dataset actually got built before assuming a training launch is using stale data.

---

## Kaggle workflow

For full-scale training (large models, full datasets, multi-epoch runs) that won't fit on a
local GPU, the recommended path is Kaggle. The same code and configs run unchanged — only the
numbers change.

### Setting up on Kaggle

1. Upload the repo as a Kaggle Dataset or fork the project notebook.
2. Set your `HF_TOKEN` as a Kaggle Secret (Settings → Secrets → Add) — never paste it
   directly into a notebook cell that will be committed.
3. In the notebook, activate the matching venv or install dependencies inline:
   ```python
   !pip install -r requirements.txt -q
   # PyTorch is pre-installed on Kaggle GPU sessions — don't reinstall it
   ```
4. Run `src/trainers/chatterbox_sweep.py` for TTS sweeps (has its own `--mode` argument:
   `single`, `grid`, or `optuna`), or call the backend training routes directly via
   `requests` for STT/LLM.

### Downloading results back to local

After a Kaggle training run finishes:

1. In the Kaggle Output panel, download the adapter folder (the `outputs/adapters/{type}/`
   subfolder the run saved into).
2. Copy it somewhere stable on your local machine.
3. Update `configs/inference_config.yaml`'s `adapter_path` for that modality to point at
   the downloaded folder.
4. Restart the relevant process (`backend/app.py` for STT/LLM, `tts_service/app.py` for
   Chatterbox) — no code changes needed, the new adapter loads on next startup.

> **Memory note:** A Kaggle-trained 7B LLM adapter may not fit on a weak local GPU even
> with `use_4bit: true`. This is expected — use Inference Test (which forces CPU) to verify
> the adapter works at all before concluding the local machine is too small.

---

## Local vs. Kaggle

This platform is built around one real constraint: **local development happens on a weak
GPU.** Every local default reflects that on purpose — small base models (e.g., a small Whisper
variant instead of the largest one, a small LLM instead of a 7B-parameter one), and small data
slices (a `max_samples` debug limit instead of a full dataset).

**When to use which:**
- **Local** — proving a pipeline works at all, comparing hyperparameters quickly (a Grid
  Search or Optuna sweep that takes minutes locally instead of hours on a shared resource),
  iterating on a bug.
- **Kaggle** — the real, full-scale result: the largest base model this project targets, the
  full dataset, enough epochs to actually matter. Same code, same configs — just larger
  numbers, on a real GPU.

The intended workflow is **local first, Kaggle after**: get a pipeline and its hyperparameters
right cheaply and quickly on a small scale, then scale up with confidence once the local run
has already proven the approach works.

---

## Troubleshooting

**Server crashes on startup with a `torchvision`/CUDA-related error.**
Almost always: `torch` and `torchvision` have drifted out of sync in the active venv (one got
upgraded without the other). Fix, in the **main** venv specifically:
```powershell
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

**A trainer crashes with an `ImportError` mentioning `chatterbox`/`torch>=2.6.0`.**
`backend/app.py` is very likely running in the wrong venv — confirm your terminal prompt shows
`(venv)`, not `(venv-chatterbox)`, before starting it. `venv-chatterbox` is only for
`tts_service/app.py`.

**Training crashes immediately with a `KeyError` on a column name** (e.g., `'input_ids'`).
The dataset selected doesn't match the architecture being trained — most likely a SpeechT5
dataset used for Chatterbox training, or vice versa (see step 1's warning, above). Rebuild the
Gold dataset with the correct architecture selected.

**"Could not reach the TTS service" when trying to hear a reply.**
`tts_service/app.py` isn't running. It's a separate process, in `venv-chatterbox`, that has to
be started on its own — see the main README's *Running it* section.

**TTS suddenly sounds wrong / untrained after deploying a run from Benchmarking.**
See the warning under *Compare results and deploy*, above. For SpeechT5 this would only happen
from a real architecture mismatch in `inference_config.yaml`'s shared `tts.adapter_path`. For
Chatterbox, the more likely cause is simpler: `tts_service` doesn't auto-refresh on a new
deploy — restart it (see *Running it* in the main README).

**`tts_service` won't start / crashes immediately after a TTS deploy.**
Check its startup log for a `RuntimeError: Refusing to load ... its own recorded architecture
is 'speecht5', not 'chatterbox'`. That means `inference_config.yaml`'s `tts.adapter_path` is
currently pointing at a SpeechT5 adapter — `tts_service` only ever serves Chatterbox adapters,
and refuses (loudly, on purpose) rather than silently loading the wrong architecture. Deploy a
Chatterbox run instead, or point `tts.adapter_path` at a real Chatterbox adapter.

**A frontend change doesn't seem to take effect, even after a hard browser refresh.**
Confirm the file was actually *saved* in your editor — not just that it looks correct on
screen. This has been a real, repeated issue on this project specifically: an edit can appear
correct in the editor without having actually persisted to disk. To confirm one way or the
other, open the browser's DevTools Console (F12) and type the name of the function you just
added or edited, with no parentheses, and press Enter — it will print the function's real,
currently-running content, which tells you definitively whether your edit actually landed.

**Inference Test says "Un entraînement est en cours..." / "Un Grid Search est en cours..." and refuses to run.**
Not a bug — a real training run or sweep is currently using the GPU for that same modality.
Same conflict Active Training already guards against; wait for it to finish (or stop it) before
testing.

**A `GET /favicon.ico 404` line in the server log.**
Not an error, not related to anything in this project — browsers request this automatically
on every page load, whether or not a site has one configured. Safe to ignore.

**`ModuleNotFoundError: No module named 'dotenv'` on startup.**
`python-dotenv` is not installed in the active venv. Fix:
```powershell
pip install python-dotenv==1.0.1
```
Then confirm your prompt shows `(venv)` — not `(venv-chatterbox)` — before restarting.

**The app starts but the dashboard shows no GPU stats / shows all zeros.**
Most likely `torch.cuda.is_available()` is returning `False` — meaning the running venv has
a CPU-only PyTorch build, or CUDA drivers are not visible. Verify:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# Must print: 2.5.1+cu121 True
```
If it prints `False`, reinstall PyTorch with the CUDA index URL (see README Installation).

**Training runs appear in the list but show no metrics / show as "rejected".**
A run shows as rejected when it had zero actual training steps — either it crashed before
any checkpoint was saved, or `max_samples` was set so low that the dataset had fewer rows
than one batch. Check the Active Training log for the real error. Rebuilding the Gold dataset
with a slightly higher `max_samples` (e.g. 50 instead of 10) usually fixes it.

**`OutOfMemoryError` during training on a local GPU.**
Three things to try, in order:
1. Enable `use_4bit: true` in the LoRA & Quantization tab.
2. Reduce `per_device_train_batch_size` to 1 in the relevant `configs/*.yaml`.
3. Reduce `max_samples` to process a smaller dataset slice.
If all three still OOM, the model genuinely doesn't fit locally — use Kaggle instead.

**The Voice Chatbot sends the message but the reply never comes back (spinner forever).**
Most likely the LLM engine is loading for the first time (downloading model weights can take
several minutes on first use — cached on subsequent runs). Check the terminal running
`backend/app.py` for download progress. If the terminal shows no activity at all, check
`inference_config.yaml`'s `llm.adapter_path` exists on disk.

**Audio recorded from the mic transcribes as empty or garbage.**
Two common causes:
1. `ffmpeg` is not installed or not on `PATH` — the browser's WebM/Opus mic recording
   can't be decoded without it. Verify with `ffmpeg -version`.
2. The STT adapter was trained on a language that doesn't match the spoken input. Check
   `configs/stt_config.yaml`'s `language` field.

**How to fully reset the app state (all runs, datasets, deployed adapters).**
Delete the `outputs/` folder and reset `configs/inference_config.yaml` to the example values.
This removes all Gold datasets and trained adapters — the base models themselves are cached
in `~/.cache/huggingface/hub/` and are not affected. Use the `cleanup.ps1` script for a
guided, selective cleanup instead of deleting everything at once.
