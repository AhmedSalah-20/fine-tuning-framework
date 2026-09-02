"""
src/base/optuna_runner.py
Optuna integration for the Ooredoo AI Framework (Phase 6, 2026-08-08).

Design principle: a SIBLING of GridSearchRunner, not a replacement.
GridSearchRunner stays untouched — it runs a fixed, manually-specified
Cartesian grid. This module lets Optuna's sampler propose hyperparameters
intelligently across a budget of N trials, reporting back the primary
metric after each.

Uses the exact same per-cell pattern GridSearchRunner._run() already uses:
  - same TrainingRunner contract
  - same source_gold_dir / sweep_id grouping
  - same benchmark_service integration (all runs appear in Benchmarking
    automatically, since they follow the standard run_id convention)

⚠️ optuna is NOT in requirements.txt yet — add:
    optuna==3.6.1
Then: pip install optuna==3.6.1

Usage (from app.py or a standalone script):

    from src.base.optuna_runner import OptunaRunner

    runner = OptunaRunner(
        model_type="llm",
        dataset_run_id="llm_20260804_014110_baec4d",
        base_config=llm_config,
        n_trials=20,
        metric="eval_loss",      # or "eval_wer" for STT, None for TTS
        direction="minimize",
    )
    runner.start()               # non-blocking, daemon thread (same as GridSearchRunner)
"""

from __future__ import annotations

import threading
import time
import uuid
from copy import deepcopy
from typing import Any, Callable, Dict, Optional

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from src.base.training_runner import TrainingRunner, set_active_runner, get_active_runner


# Same limits as GridSearchRunner — keeps this sibling honest about
# what's reasonable for this project's hardware.
MAX_TRIALS = 60


class OptunaRunner:
    """
    Runs N Optuna-guided training trials, one at a time (same single-active-
    runner constraint GridSearchRunner respects — OI-12 applies here too).

    Each trial:
      1. Optuna proposes a set of hyperparameters within the defined search space
      2. A full TrainingRunner cell runs with those hyperparameters
      3. The resulting primary metric is reported back to Optuna
      4. Optuna uses the result to propose smarter values for the next trial

    The study and all trials are stored in a local SQLite DB by default,
    so you can inspect/resume/visualise them with:
        optuna-dashboard sqlite:///optuna_studies.db
    """

    def __init__(
        self,
        model_type: str,
        dataset_run_id: str,
        base_config: Dict[str, Any],
        n_trials: int = 10,
        metric: Optional[str] = "eval_loss",
        direction: str = "minimize",
        search_space: Optional[Dict[str, Any]] = None,
        study_name: Optional[str] = None,
        storage: str = "sqlite:///optuna_studies.db",
        on_trial_end: Optional[Callable] = None,
        custom_name: Optional[str] = None,  # NEW: custom training run name
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError(
                "optuna is not installed. pip install optuna==3.6.1"
            )
        if n_trials > MAX_TRIALS:
            raise ValueError(f"n_trials={n_trials} exceeds MAX_TRIALS={MAX_TRIALS}.")

        # FIXED (OI-37, 2026-08-23): a raw field name like "wer" used to be
        # silently accepted here, then silently fail every single trial one
        # by one (the whole sweep marked "failed" only after the fact) --
        # _run_one_trial()'s own _METRIC_KEY_MAP.get(self.metric, self.metric)
        # falls back to using an unrecognized value AS-IS, which never
        # matches any real saved key. Fail loud here instead, before a
        # single trial (and its real GPU time) is spent on a doomed sweep.
        if metric is not None and metric not in self._METRIC_KEY_MAP:
            raise ValueError(
                f"Unknown metric {metric!r} — expected one of "
                f"{list(self._METRIC_KEY_MAP.keys())}. A raw field name like "
                f"'wer' isn't valid; use the eval_-prefixed name (e.g. "
                f"'eval_wer'), which maps internally to the real saved key."
            )

        self.model_type = model_type
        self.dataset_run_id = dataset_run_id
        self.base_config = deepcopy(base_config)
        self.n_trials = n_trials
        self.metric = metric
        self.direction = direction
        self.on_trial_end = on_trial_end
        self.custom_name = custom_name  # NEW: store for trial ID generation
        # No mlflow_callback parameter needed here — every TrainingRunner
        # this class creates (in _run_one_trial() below) now auto-attaches
        # MLflow itself, wrapping self.push directly (see training_runner.py).
        # Optuna trials get MLflow logging automatically, same as any other
        # training run — nothing extra to wire up at this level.

        # Search space — sensible defaults matching this project's real usage.
        # Override by passing search_space= to the constructor.
        self.search_space = search_space or _default_search_space()

        # NEW: Support custom name in sweep_id
        if custom_name and custom_name.strip():
            self.sweep_id = f"{custom_name.strip()}_optuna_{uuid.uuid4().hex[:8]}"
        else:
            self.sweep_id = f"optuna_{model_type}_{uuid.uuid4().hex[:8]}"
        self.study_name = study_name or self.sweep_id

        # Optuna study — persisted to SQLite so it survives a server restart.
        self.study = optuna.create_study(
            study_name=self.study_name,
            direction=self.direction,
            storage=storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(),   # smarter than random, same cost
        )

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.results: list = []
        self.crashed: bool = False
        self.last_trial_error: Optional[str] = None

    def start(self) -> None:
        """Non-blocking start — same contract as GridSearchRunner.start()."""
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name=f"optuna-{self.sweep_id}",
        )
        self._thread.start()

    def stop(self) -> None:
        """Request stop after the current trial completes."""
        self._stop_event.set()

    def _run(self) -> None:
        """Runs N trials sequentially, blocking per trial the way
        GridSearchRunner._run() blocks per cell.

        CHANGED (2026-08-10): each trial is now wrapped in try/except.
        Before this, an exception inside _run_one_trial() (like the real
        race-condition crash this session hit) propagated straight out of
        this method, killing the whole background thread on trial 1 — and
        worse, the status endpoint only checked "is the thread alive",
        so a crashed thread and a genuinely finished sweep looked
        identical from the outside. self.crashed / self.error_message
        below let the status endpoint (and the UI) tell the two apart
        honestly instead of reporting a crash as "complete".

        CHANGED (2026-08-11): forces HF Hub offline mode for the whole
        sweep. Real, observed problem from a live 10-trial run: 2 of the
        first 5 trials took ~2 hours each instead of the expected ~19
        minutes, directly correlated in the logs with repeated
        'ReadTimeoutError...huggingface.co' messages — transformers
        checking for a newer model version over the network on every
        from_pretrained() call, even though the model was already fully
        cached (confirmed: trial 0 loaded and trained fast before this fix
        existed). An Optuna sweep reuses the same base model_id across
        every trial by design — there's no legitimate reason for trial 2
        onward to ever touch the network once trial 1 has proven the model
        is cached. Restored to whatever it was before, in finally, so this
        doesn't leak into anything outside this sweep."""
        import os
        _prior_hub_offline = os.environ.get("HF_HUB_OFFLINE")
        _prior_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        print("[OptunaRunner] HF Hub offline mode forced for this sweep — "
              "no trial should touch the network from here on.", flush=True)

        try:
            self._run_trials()
        finally:
            if _prior_hub_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = _prior_hub_offline
            if _prior_tf_offline is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = _prior_tf_offline

    def _run_trials(self) -> None:
        """The actual trial loop — split out from _run() so the offline-mode
        try/finally above doesn't need to wrap dozens of lines awkwardly."""
        print(f"[OptunaRunner] Starting study '{self.study_name}', "
              f"{self.n_trials} trials, metric={self.metric}", flush=True)

        for trial_num in range(self.n_trials):
            if self._stop_event.is_set():
                print(f"[OptunaRunner] Stopped before trial {trial_num}.", flush=True)
                break

            trial = self.study.ask()
            config = self._build_config(trial)
            run_id = self._mint_run_id(trial_num)

            print(f"[OptunaRunner] Trial {trial_num + 1}/{self.n_trials} "
                  f"— run_id={run_id}, params={trial.params}", flush=True)

            try:
                metric_value = self._run_one_trial(run_id, config, trial_num)
            except Exception as e:  # noqa: BLE001
                # A crash in ONE trial no longer kills the whole sweep —
                # Optuna is told it failed, and the loop moves on to the
                # next trial instead of the thread dying silently.
                metric_value = None
                self.last_trial_error = f"Trial {trial_num} ({run_id}): {type(e).__name__}: {e}"
                print(f"[OptunaRunner] ❌ {self.last_trial_error}", flush=True)

            if metric_value is None:
                self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                print(f"[OptunaRunner] Trial {trial_num} failed (no metric).",
                      flush=True)
            else:
                self.study.tell(trial, metric_value)
                self.results.append({
                    "trial": trial_num,
                    "run_id": run_id,
                    "params": trial.params,
                    self.metric: metric_value,
                })
                print(f"[OptunaRunner] Trial {trial_num} done — "
                      f"{self.metric}={metric_value:.4f}", flush=True)

            if self.on_trial_end:
                self.on_trial_end(trial_num, run_id, trial.params, metric_value)

        if not self.results:
            # Every single trial failed — a real, honest failure state,
            # not "complete" just because the loop ran to the end.
            self.crashed = True
            print(f"\n[OptunaRunner] Study ended with ZERO successful trials. "
                  f"Last error: {self.last_trial_error}", flush=True)
        else:
            best = self.study.best_trial
            print(f"\n[OptunaRunner] Study complete. "
                  f"Best trial #{best.number}: {best.params} "
                  f"— {self.metric}={best.value:.4f}", flush=True)

    def _build_config(self, trial: "optuna.Trial") -> Dict[str, Any]:
        """Apply Optuna's suggested values on top of the base config."""
        config = deepcopy(self.base_config)

        for param_name, spec in self.search_space.items():
            value = _suggest(trial, param_name, spec)
            # Navigate into nested config dict using dot-notation keys
            # e.g. "peft.lora_r" -> config["peft"]["lora_r"]
            parts = param_name.split(".")
            target = config
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value

        # FIXED (2026-08-18, confirmed via a real 10-trial SpeechT5 sweep):
        # nothing here ever varied the training seed between trials, so
        # every trial fell back to speecht5_trainer.py's own (also just
        # fixed, see that file) default of 42 — meaning identical data
        # order, identical dropout masks, and identical LoRA A-matrix init
        # on every single trial, regardless of what this method just
        # sampled above. Real evidence: 8+ of 10 trials in one real sweep
        # reported bit-identical eval_loss to the full 16 digits shown,
        # despite learning_rate spanning ~150x. Deliberately NOT added to
        # search_space/_suggest() above — a seed isn't a hyperparameter
        # Optuna should be optimizing for lowest loss (that's a path to
        # quietly overfitting to one lucky draw), it just needs to vary so
        # trials are actually independent, comparable evaluations. Tied to
        # trial.number specifically (not random) so a given trial index is
        # reproducible across separate sweep runs if this ever needs to be
        # debugged again.
        config.setdefault("training", {})["seed"] = 42 + trial.number

        return config

    # Maps this class's own metric= values (used in the UI dropdown) to the
    # REAL keys benchmark_service.derive_metrics() actually returns —
    # confirmed by reading that function directly, not guessed. Notably:
    # LLM/TTS eval_loss is exposed as "best_eval_loss" (a universal field,
    # not LLM-specific); STT WER as "best_eval_wer"; CER only has a
    # "final_eval_cer" — no "best" version is tracked for it at all.
    _METRIC_KEY_MAP = {
        "eval_loss": "best_eval_loss",
        "eval_wer": "best_eval_wer",
        "eval_cer": "final_eval_cer",
    }

    def _run_one_trial(
        self, run_id: str, config: Dict[str, Any], trial_num: int
    ) -> Optional[float]:
        """
        Run one training trial and return the primary metric value.

        CHANGED (2026-08-10): the original version attached a custom
        callback to runner.trainer immediately after runner.start() — a
        real race condition, confirmed by a live crash: start() launches a
        background thread and returns immediately, but that thread hasn't
        necessarily created self.trainer yet, so the attach could hit
        self.trainer is None. Fixed by not attaching anything at all —
        TrainingRunner._run() already attaches its own standard
        TrainingProgressCallback internally (which is what writes
        training_result.json / metrics_history.jsonl), and this now just
        reads that saved result back afterward via
        benchmark_service.load_run(), the exact same mechanism
        Benchmarking's own UI already uses. No custom callback, no race.
        """
        from pathlib import Path
        from src.base.training_runner import GOLD_ROOT, TrainingRunner, set_active_runner
        from src.base import benchmark_service

        source_gold_dir = GOLD_ROOT / self.model_type / self.dataset_run_id
        if not source_gold_dir.is_dir():
            print(f"[OptunaRunner] Gold dir not found: {source_gold_dir}", flush=True)
            return None

        runner = TrainingRunner(
            model_type=self.model_type,
            run_id=run_id,
            config=config,
            source_gold_dir=str(source_gold_dir),
            sweep_id=self.sweep_id,
        )
        set_active_runner(self.model_type, runner)
        runner.start()

        while runner.status not in ("completed", "stopped", "error"):
            time.sleep(1.0)
            if self._stop_event.is_set():
                runner.stop()
                break

        if runner.status != "completed":
            msg = f"Trial {trial_num} ({run_id}) ended with status={runner.status}"
            print(f"[OptunaRunner] {msg}", flush=True)
            # CHANGED (2026-08-10): TrainingRunner._run() catches its own
            # training exceptions internally (that's what prints "❌ TRAINING
            # CRASHED" and sets status="error") rather than propagating them —
            # so the try/except around _run_one_trial()'s caller never fires
            # for this failure class, and last_trial_error stayed None even
            # on a real, confirmed crash. Setting it directly here instead.
            self.last_trial_error = msg
            return None

        real_key = self._METRIC_KEY_MAP.get(self.metric, self.metric)
        try:
            detail = benchmark_service.load_run(self.model_type, run_id)
            value = (detail.get("metrics") or {}).get(real_key)
            if value is None:
                print(f"[OptunaRunner] Trial {trial_num}: metric "
                      f"{real_key!r} not found in saved result "
                      f"(available: {list((detail.get('metrics') or {}).keys())}).",
                      flush=True)
                return None
            return float(value)
        except Exception as e:  # noqa: BLE001
            print(f"[OptunaRunner] Trial {trial_num}: could not read "
                  f"saved metrics for {run_id}: {e}", flush=True)
            return None

    def _mint_run_id(self, trial_num: int) -> str:
        """Same run_id convention as training_runner.py uses for cells."""
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        hex6 = uuid.uuid4().hex[:6]
        
        if self.custom_name and self.custom_name.strip():
            return f"{self.custom_name.strip()}_trial{trial_num:02d}_optuna_{ts}_{hex6}"
        else:
            return f"{self.model_type}_optuna_t{trial_num:02d}_{ts}_{hex6}"

    @property
    def best_params(self) -> Optional[Dict[str, Any]]:
        """Convenience accessor — the best hyperparameters found so far."""
        try:
            return self.study.best_params
        except Exception:
            return None

    @property
    def best_value(self) -> Optional[float]:
        """The best metric value found so far."""
        try:
            return self.study.best_value
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_search_space() -> Dict[str, Any]:
    """
    Sensible search space for this project's real usage — the same axes
    GridSearchRunner already exposes in the UI (lora_r, learning_rate),
    plus lora_alpha and lora_dropout which the fixed grid doesn't cover.
    Override by passing search_space= to OptunaRunner.
    """
    return {
        "peft.lora_r": {"type": "categorical", "choices": [8, 16, 32]},
        "peft.lora_alpha": {"type": "categorical", "choices": [16, 32, 64]},
        "peft.lora_dropout": {"type": "float", "low": 0.0, "high": 0.1},
        "training.learning_rate": {"type": "float", "low": 1e-5, "high": 5e-4, "log": True},
    }


def _suggest(trial: "optuna.Trial", name: str, spec: Dict[str, Any]) -> Any:
    """Convert a search-space spec dict to an Optuna suggest_* call."""
    t = spec["type"]
    if t == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    elif t == "int":
        return trial.suggest_int(name, spec["low"], spec["high"],
                                  step=spec.get("step", 1))
    elif t == "float":
        return trial.suggest_float(name, spec["low"], spec["high"],
                                    log=spec.get("log", False),
                                    step=spec.get("step"))
    else:
        raise ValueError(f"Unknown search space type: {t!r}")