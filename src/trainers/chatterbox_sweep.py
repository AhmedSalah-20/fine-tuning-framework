# src/trainers/chatterbox_sweep.py
#
# Standalone Chatterbox hyperparameter sweep — Grid Search AND Optuna, both
# in this one file. Deliberately bypasses GridSearchRunner/OptunaRunner/
# TrainingRunner entirely and talks to ChatterboxTrainer directly, because
# Chatterbox structurally can't go through those classes today: they run
# in-process inside backend/app.py's own venv (torch==2.5.1), and
# chatterbox-tts needs torch>=2.6.0 (venv-chatterbox). This mirrors exactly
# how the one real, successful Chatterbox training run already happened
# (CLAUDE.md §7.7/§7.10 — a standalone script, not the web app).
#
# RUN THIS FROM venv-chatterbox, NOT the main project venv:
#   (venv-chatterbox) python src/trainers/chatterbox_sweep.py --mode single \
#       --dataset-run-id tts_20260804_175849_80bfd4
#   (venv-chatterbox) python src/trainers/chatterbox_sweep.py --mode grid \
#       --dataset-run-id tts_20260804_175849_80bfd4
#   (venv-chatterbox) python src/trainers/chatterbox_sweep.py --mode optuna \
#       --dataset-run-id tts_20260804_175849_80bfd4 --trials 10
#
# UNTESTED ON REAL HARDWARE AS OF WRITING. The local GTX 1050 (3GB) already
# OOM'd on pure Chatterbox INFERENCE (CLAUDE.md changelog, zero-shot
# baseline) - training needs strictly more memory than inference, so this
# almost certainly can't run a real pass on this machine, even inside
# venv-chatterbox. Written and reviewed against the real chatterbox_trainer.py
# / benchmark_service.py source (not guessed) - the sweep ORCHESTRATION logic
# (grid/Optuna loop, config merging, output-writing) was verified locally
# against a mock trainer standing in for the real one; the actual T3
# forward/backward pass was not and can't be here. Whatever the first real
# Kaggle run finds should get folded back into this file, the same way every
# other trainer's first real run in this project has surfaced real bugs.
#
# What this writes, and why it matters: outputs/gold/tts/{run_id}/
# training_result.json + lora_config.json + metrics_history.jsonl, and
# outputs/adapters/tts/{run_id}/ for the adapter itself - the EXACT
# conventional paths benchmark_service.py already scans (confirmed directly
# against its real source, not assumed). Copy the whole outputs/ tree back
# from Kaggle and Benchmarking picks every run up automatically, same as any
# run launched through the web UI.

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import threading
import time
import uuid
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional

# FIXED (2026-08-19, confirmed via a real ModuleNotFoundError): running
# `python src/trainers/chatterbox_sweep.py` only auto-adds src/trainers/ to
# sys.path - NOT the project root - so `from src.trainers.chatterbox_trainer
# import ...` below failed even when invoked correctly from the project root
# with the right dataset. backend/app.py already handles this the same way
# (explicit sys.path.insert(0, ...) before its own `from src...` imports) -
# this script needed the identical fix, just never had it. Computed from
# __file__, not CWD, so this works regardless of which directory the command
# is actually run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --- Config ------------------------------------------------------------
# Matches the real config shape chatterbox_trainer.py's own header
# documents - see that file for the authoritative list. Deliberately kept
# here as a plain dict, not loaded from tts_config.yaml, so this script has
# zero dependency on the main project's config-loading machinery (which
# lives in the OTHER venv).
BASE_CONFIG: Dict[str, Any] = {
    "dataset": {
        # Which Gold text column trains T3. REVERTED (2026-08-23) after a
        # closer real listening test: "tgt_text" (WITH diacritics) does
        # lower eval_loss, but sounds like formal/MSA Arabic, not Tunisian
        # Darija — TunArTTS's diacritics follow standard Arabic
        # vowelization, not actual Darija phonology, so training on them
        # pulls pronunciation toward the wrong target entirely. Back to
        # "tgt_text_without_diacritization" — see
        # chatterbox_trainer.py::_prepare_batch()'s own docstring.
        "text_column": "tgt_text_without_diacritization",
    },
    "peft": {
        "use_lora": True,
        "use_4bit": False,  # unverified for T3 - leave off (file's own header)
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    "training": {
        "learning_rate": 1.0e-5,
        "num_train_epochs": 1,  # kept small for a first real sweep - raise
                                 # once a single cell's real Kaggle timing is known
        "per_device_train_batch_size": 1,  # HARD requirement - _prepare_batch()
                                            # only handles batch_size=1, do not change
        "gradient_accumulation_steps": 8,
        "eval_steps": 20,
        "logging_steps": 5,
        "max_grad_norm": 0.5,
        "max_speech_tokens": 750,
    },
}

MODEL_TYPE = "tts"
GOLD_ROOT = Path("outputs") / "gold"
ADAPTER_ROOT = Path("outputs") / "adapters"


# --- Standalone callback -------------------------------------------------
# ChatterboxTrainer.train() hard-requires self.callbacks[0] to exist and
# calls .push(event, data) / reads .stop_event directly - confirmed from its
# real source: train()'s first lines raise RuntimeError if callbacks is
# empty. This is the same shape TrainingProgressCallback already has, minus
# the SSE/queue machinery this script doesn't need - it prints progress to
# the console and remembers the last log/eval/train_end frame so the sweep
# runner can turn them into a real training_result.json afterward.
class _StandaloneCallback:
    def __init__(self, run_id: str):
        self.run_id = run_id
        self.stop_event = threading.Event()  # never set - no async stop in a
                                               # sequential standalone script
        self.last_log: Optional[Dict[str, Any]] = None
        self.last_eval: Optional[Dict[str, Any]] = None
        self.train_end: Optional[Dict[str, Any]] = None
        self.params: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []  # raw event log -> metrics_history.jsonl
        self._seq = 0

    def push(self, event: str, data: Dict[str, Any]) -> Dict[str, Any]:
        self._seq += 1
        self.history.append({"seq": self._seq, "event": event, "ts": time.time(), "data": data})

        if event == "params":
            self.params = data
        elif event == "log":
            self.last_log = data
            loss = data.get("loss")
            loss_str = f"{loss:.4f}" if isinstance(loss, (int, float)) else "n/a"
            print(f"  [{self.run_id}] step {data.get('step')}/{data.get('max_steps')} loss={loss_str}", flush=True)
        elif event == "eval":
            self.last_eval = data
            print(f"  [{self.run_id}] eval_loss={data.get('eval_loss')}", flush=True)
        elif event == "train_end":
            self.train_end = data
        elif event == "warning":
            print(f"  [WARN] [{self.run_id}] {data.get('message')}", flush=True)

        return data


# --- GPU release between sequential runs ---------------------------------
# Real lesson from this project's own SpeechT5 Grid Search/Optuna work
# (CLAUDE.md OI-42): sequential in-process training launches can leak GPU
# memory in ways plain del/gc.collect()/empty_cache() alone don't catch.
# That SPECIFIC root cause (accelerate's AcceleratorState/PartialState being
# real process-wide singletons) doesn't apply here - ChatterboxTrainer's
# hand-rolled loop never touches accelerate or transformers.Trainer at all -
# but the general pattern (a big model object staying referenced somewhere
# across "independent" sequential launches in one process) is worth guarding
# against proactively rather than rediscovering it the hard way on a real,
# quota-limited Kaggle session. Chatterbox is also a much bigger model than
# SpeechT5 (community figures: ~16-18GB minimum even with LoRA) - the same
# leak shape would hit the wall faster here, not slower.
def _release_gpu(trainer) -> None:
    trainer.t3 = None
    trainer._chatterbox_model = None
    trainer._optimizer = None
    trainer._t3_cond = None
    trainer.model = None
    del trainer
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


# --- Writing conventional output ------------------------------------------
def _write_benchmark_outputs(
    run_id: str,
    config: Dict[str, Any],
    callback: _StandaloneCallback,
    status: str,
    duration_s: float,
    error_message: Optional[str] = None,
) -> None:
    """
    Writes training_result.json + lora_config.json + metrics_history.jsonl
    to EXACTLY the paths benchmark_service.py scans - confirmed directly
    against its real source (RESULT_FILE/SNAPSHOT_FILE/HISTORY_FILE under
    outputs/gold/{model_type}/{run_id}/), not assumed. adapter_dir is
    informational only in the result file - benchmark_service.py's own
    adapter_dir() recomputes the real path by convention rather than
    trusting this field (its own comment explains why: Windows
    backslash-vs-Linux path handling) - so what matters is that
    save_model() actually wrote to outputs/adapters/{model_type}/{run_id}/,
    which run_one_trial() below handles.
    """
    out_dir = GOLD_ROOT / MODEL_TYPE / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    final_train = callback.train_end or callback.last_log or {}
    final_eval = callback.last_eval or {}

    result = {
        "status": status,
        "duration_s": round(duration_s, 2),
        "final_train": {
            "step": final_train.get("step"),
            "max_steps": final_train.get("max_steps"),
            "epoch": final_train.get("epoch"),
            "raw": {"train_runtime": round(duration_s, 2)},
        },
        "final_eval": {
            "eval_loss": final_eval.get("eval_loss"),
        },
        "adapter_dir": str(ADAPTER_ROOT / MODEL_TYPE / run_id),
        "params": callback.params or {},
    }
    if error_message:
        result["error_message"] = error_message

    with open(out_dir / "training_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # ASSUMPTION (matching this project's own convention for marking things
    # not confirmed against real code, see chatterbox_trainer.py's own file
    # header): extract_hyperparams() in benchmark_service.py wasn't fully
    # readable when this was written - only that it tolerantly probes
    # several candidate paths via a _first() helper, precisely because
    # ConfigManager.save_snapshot()'s real shape wasn't pinned down as a
    # stable contract. Writing the raw config dict under top-level peft:/
    # training: keys (the same shape every OTHER trainer's config already
    # has) is the safest bet, not a confirmed match - if hyperparameter
    # columns don't populate in Benchmarking for these runs, this is the
    # first place to check.
    snapshot = {
        "peft": config.get("peft", {}),
        "training": config.get("training", {}),
        "model_type": MODEL_TYPE,
        "architecture": "chatterbox",
    }
    with open(out_dir / "lora_config.json", "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    with open(out_dir / "metrics_history.jsonl", "w", encoding="utf-8") as f:
        for frame in callback.history:
            f.write(json.dumps(frame) + "\n")


# --- Core: one trial / cell ------------------------------------------------
def run_one_trial(
    run_id: str,
    config: Dict[str, Any],
    train_dataset,
    eval_dataset,
    seed: int = 42,
) -> Optional[float]:
    """
    Runs ONE full load_model() -> train() -> save_model() cycle, writes the
    conventional benchmark output, and returns the final eval_loss (or None
    on failure) so the caller can compare trials/cells.

    Unlike TrainingRunner._run(), ChatterboxTrainer.train() does NOT catch
    its own exceptions (confirmed - no try/except inside it). This function
    is what gives this script GridSearchRunner/OptunaRunner's own resilience
    property instead: one bad cell/trial gets recorded as status="error"
    and the sweep continues, rather than the whole script dying on step 1.
    """
    import torch
    from src.trainers.chatterbox_trainer import ChatterboxTrainer  # only importable
                                                                      # inside venv-chatterbox

    torch.manual_seed(seed)  # no transformers.Trainer here to do this
                              # automatically (unlike the SpeechT5 seed bug
                              # this project already found and fixed - see
                              # optuna_runner.py's own fix). Added anyway,
                              # proactively, for the same reproducibility
                              # reason - not because this specific bug was
                              # confirmed here too.

    print(f"\n{'=' * 70}\n[RUN] {run_id} - {config['peft']}\n{'=' * 70}", flush=True)

    trainer = ChatterboxTrainer(config)
    callback = _StandaloneCallback(run_id)
    trainer.callbacks = [callback]

    start = time.time()
    status = "completed"
    error_message = None
    # OI-27: real path computed up front (not just at the end) so
    # train()'s own periodic checkpointing lands at the SAME conventional
    # location the final save_model() call below writes to — a crash
    # mid-training still leaves a real, Benchmarking-discoverable adapter
    # here, not nothing.
    adapter_path = ADAPTER_ROOT / MODEL_TYPE / run_id
    adapter_path.mkdir(parents=True, exist_ok=True)
    try:
        trainer.load_model()
        trainer.train(train_dataset, eval_dataset, checkpoint_dir=str(adapter_path))
        trainer.save_model(str(adapter_path))
    except Exception as exc:  # noqa: BLE001 - mirrors TrainingRunner's own
                                 # top-level catch-and-record-error pattern
        status = "error"
        error_message = f"{type(exc).__name__}: {exc}"
        print(f"[CRASH] {run_id} - {error_message}", flush=True)
    duration_s = time.time() - start

    _write_benchmark_outputs(run_id, config, callback, status, duration_s, error_message)
    _release_gpu(trainer)

    eval_loss = (callback.last_eval or {}).get("eval_loss")
    return eval_loss if status == "completed" else None


def _mint_run_id(prefix: str, index: int) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"tts_{prefix}_t{index:02d}_{ts}_{uuid.uuid4().hex[:6]}"


def _merge_overrides(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    config = copy.deepcopy(base)
    for dotted_key, value in overrides.items():
        section, key = dotted_key.split(".", 1)
        config.setdefault(section, {})[key] = value
    return config


# --- Grid Search -----------------------------------------------------------
def run_grid_search(train_dataset, eval_dataset) -> List[Dict[str, Any]]:
    """
    Small, deliberate grid - NOT the SpeechT5-style 3x3. Community VRAM
    figures for Chatterbox (~16-18GB minimum, chatterbox_trainer.py's own
    header) leave much less headroom per Kaggle T4 (16GB) than SpeechT5 had
    on the same card, so this starts small and cheap to iterate on, matching
    this project's stated philosophy for Chatterbox's LoRA scope generally
    (start small, expand if it underfits) rather than assuming SpeechT5's
    grid size transfers directly.
    """
    grid_axes = {
        "peft.lora_r": [8, 16],
        "training.learning_rate": [5e-6, 1e-5],
    }
    keys = list(grid_axes.keys())
    combos = list(product(*[grid_axes[k] for k in keys]))

    results = []
    for i, combo in enumerate(combos):
        overrides = dict(zip(keys, combo))
        config = _merge_overrides(BASE_CONFIG, overrides)
        run_id = _mint_run_id("grid", i)
        eval_loss = run_one_trial(run_id, config, train_dataset, eval_dataset, seed=42 + i)
        results.append({"run_id": run_id, "overrides": overrides, "eval_loss": eval_loss})

    succeeded = [r for r in results if r["eval_loss"] is not None]
    succeeded.sort(key=lambda r: r["eval_loss"])
    print(f"\n{'=' * 70}\nGrid Search complete - {len(results)} cells "
          f"({len(succeeded)} succeeded)\n{'=' * 70}")
    for r in succeeded:
        print(f"  eval_loss={r['eval_loss']:.4f}  {r['overrides']}  ({r['run_id']})")
    return results


# --- Optuna ------------------------------------------------------------
def run_optuna_sweep(train_dataset, eval_dataset, n_trials: int = 10):
    """
    Mirrors optuna_runner.py's own shape (same search-space style, same
    TPESampler) but calls ChatterboxTrainer directly instead of going
    through TrainingRunner - see this file's header for why that class
    can't reach Chatterbox at all today.
    """
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "optuna isn't installed in venv-chatterbox. pip install optuna==3.6.1 "
            "(same version this project already pins for the main venv's sweeps)."
        ) from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=f"chatterbox_local_sweep_{uuid.uuid4().hex[:8]}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(),
    )

    def objective(trial) -> float:
        overrides = {
            "peft.lora_r": trial.suggest_categorical("lora_r", [8, 16, 32]),
            "peft.lora_alpha": trial.suggest_categorical("lora_alpha", [16, 32, 64]),
            "peft.lora_dropout": trial.suggest_float("lora_dropout", 0.0, 0.1),
            "training.learning_rate": trial.suggest_float("learning_rate", 1e-6, 5e-5, log=True),
        }
        config = _merge_overrides(BASE_CONFIG, overrides)
        run_id = _mint_run_id("optuna", trial.number)
        # Deliberately NOT the same fix shape as SpeechT5's seed bug - that
        # fix specifically compensated for transformers.Trainer's own
        # automatic set_seed(42) always overriding a per-trial seed. There's
        # no such automatic reset here (confirmed: no Trainer object
        # involved at all in ChatterboxTrainer's hand-rolled loop), so
        # PyTorch's global RNG state already advances naturally between
        # sequential trials in this process without any help. Seeded below
        # anyway, purely for reproducibility, not to fix a confirmed bug.
        eval_loss = run_one_trial(run_id, config, train_dataset, eval_dataset, seed=42 + trial.number)
        if eval_loss is None:
            raise optuna.TrialPruned()  # a crashed trial shouldn't corrupt
                                          # Optuna's own model of the search
                                          # space with a fabricated score
        return eval_loss

    study.optimize(objective, n_trials=n_trials)

    print(f"\n{'=' * 70}\nOptuna sweep complete - best trial #{study.best_trial.number}: "
          f"{study.best_params} - eval_loss={study.best_value:.4f}\n{'=' * 70}")
    return study


# --- Single run -----------------------------------------------------------
def run_single(
    train_dataset,
    eval_dataset,
    config: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
) -> Optional[float]:
    """
    The single-launch equivalent of the web app's "Launch Training" button.
    config/run_id are optional overrides — CLI use (a person running this
    directly) leaves them None and gets BASE_CONFIG + an auto-minted id.
    training_runner.py's subprocess bridge passes BOTH explicitly: the
    REAL config TrainingRunner already resolved (so Grid Search/Optuna
    overrides actually reach real training instead of being silently
    ignored in favour of this file's own defaults), and the SAME run_id
    the web UI already knows about (so results land where Benchmarking
    and the UI both expect them, not under a second, disconnected id this
    script would otherwise mint on its own).
    """
    config = config if config is not None else BASE_CONFIG
    run_id = run_id or _mint_run_id("single", 0)
    eval_loss = run_one_trial(run_id, config, train_dataset, eval_dataset, seed=42)
    if eval_loss is not None:
        print(f"\n{'=' * 70}\nSingle run complete - eval_loss={eval_loss:.4f} ({run_id})\n{'=' * 70}")
    return eval_loss


# --- Entry point ---------------------------------------------------------
def _load_gold_datasets(dataset_run_id: str):
    """Same load_from_disk() pattern training_runner.py already uses
    (confirmed directly against its real source) - outputs/gold/tts/
    {dataset_run_id}/train and .../val. dataset_run_id is the Gold
    DATASET's own run_id, NOT a training run_id - CLAUDE.md §5 is explicit
    that those two are deliberately different values sharing the same
    outputs/gold/tts/ parent directory."""
    from datasets import load_from_disk
    base = GOLD_ROOT / MODEL_TYPE / dataset_run_id
    train_path, val_path = base / "train", base / "val"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Gold train dataset not found: {train_path}. Run the TTS Data "
            f"Pipeline for this dataset first (or point --dataset-run-id at "
            f"an existing one under outputs/gold/tts/)."
        )
    train_ds = load_from_disk(str(train_path))
    eval_ds = load_from_disk(str(val_path)) if val_path.exists() else None
    return train_ds, eval_ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "grid", "optuna"], required=True)
    parser.add_argument(
        "--dataset-run-id", required=True,
        help="The TTS Gold dataset's run_id (outputs/gold/tts/{this}/train,val) "
             "- from the Data Pipeline tab, NOT a training run_id.",
    )
    parser.add_argument("--trials", type=int, default=10, help="Optuna only.")
    parser.add_argument(
        "--config-file", default=None,
        help="Path to a JSON file with a full {peft:.., training:..} config - "
             "overrides BASE_CONFIG. --mode single only. Used by training_runner.py's "
             "subprocess bridge to pass through the web UI's real config "
             "(including any Grid Search/Optuna overrides) instead of this "
             "script's own defaults.",
    )
    parser.add_argument(
        "--run-id", default=None,
        help="Use this exact run_id instead of auto-minting one. --mode single "
             "only. Used by the subprocess bridge so results land under the "
             "SAME id the web UI already knows about.",
    )
    args = parser.parse_args()

    train_ds, eval_ds = _load_gold_datasets(args.dataset_run_id)
    print(f"Loaded {len(train_ds)} train / {len(eval_ds) if eval_ds else 0} val rows "
          f"from {args.dataset_run_id}")

    if args.mode == "single":
        override_config = None
        if args.config_file:
            with open(args.config_file, encoding="utf-8") as f:
                override_config = json.load(f)
        run_single(train_ds, eval_ds, config=override_config, run_id=args.run_id)
    elif args.mode == "grid":
        run_grid_search(train_ds, eval_ds)
    else:
        run_optuna_sweep(train_ds, eval_ds, n_trials=args.trials)