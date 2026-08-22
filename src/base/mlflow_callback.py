"""
src/base/mlflow_callback.py
MLflow integration for the Ooredoo AI Framework (Phase 6, 2026-08-08).

Design principle: plugs into the existing push() contract that
TrainingProgressCallback already uses — receives the same event stream,
logs to MLflow as a side-effect. Zero changes to any trainer, zero
changes to TrainingRunner internals.

Usage — add to TrainingRunner._run() alongside the existing callback:

    from src.base.mlflow_callback import MLflowLoggingCallback
    mlflow_cb = MLflowLoggingCallback(run_id, model_type, config)
    runner._attach_callback(mlflow_cb)   # existing mechanism

Or, for Optuna integration specifically, pass directly to the trainer:
    trainer.callbacks = [progress_callback, mlflow_cb]

mlflow==2.22.5 is in requirements.txt (bumped from 2.13.2 on 2026-08-22 —
GitHub Dependabot flagged 8 critical CVEs against 2.13.2, all in mlflow's
server components this project never runs; see requirements.txt's own
comment for the full reasoning and why 3.x was tried and rejected).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


# Default tracking URI — reads from environment first, so the team can
# point this at a real MLflow server without touching code.
DEFAULT_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "mlruns"   # local folder, same convention mlflow ui expects by default
)


class MLflowLoggingCallback:
    """
    Mirrors TrainingProgressCallback's push() interface so it can sit
    alongside it and receive the same event stream.

    Logs:
      - Hyperparameters (from config snapshot at run start)
      - Training loss, eval loss/WER/CER at each step
      - Final metrics and adapter path as MLflow artifacts
    """

    def __init__(
        self,
        run_id: str,
        model_type: str,
        config: Dict[str, Any],
        experiment_name: Optional[str] = None,
        tracking_uri: str = DEFAULT_TRACKING_URI,
    ):
        self.run_id = run_id
        self.model_type = model_type
        self.config = config
        self.experiment_name = experiment_name or f"ooredoo-{model_type}"
        self.tracking_uri = tracking_uri
        self._mlflow_run = None
        self.stop_event = None  # set by TrainingRunner if needed — not used here

        if not MLFLOW_AVAILABLE:
            print("⚠️ mlflow not installed — MLflowLoggingCallback is a no-op. "
                  "pip install mlflow==2.13.2", flush=True)

    def _start(self) -> None:
        if not MLFLOW_AVAILABLE or self._mlflow_run is not None:
            return
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        self._mlflow_run = mlflow.start_run(run_name=self.run_id)

        # Log hyperparameters from the real config snapshot — same keys
        # benchmark_service.py already reads from lora_config.json,
        # keeping both consistent.
        params = {}
        peft = self.config.get("peft", {})
        training = self.config.get("training", {})
        model = self.config.get("model", {})

        params["model_id"] = model.get("model_id", "unknown")
        params["lora_r"] = peft.get("lora_r")
        params["lora_alpha"] = peft.get("lora_alpha")
        params["lora_dropout"] = peft.get("lora_dropout")
        params["use_4bit"] = peft.get("use_4bit")
        params["learning_rate"] = training.get("learning_rate")
        params["per_device_train_batch_size"] = training.get("per_device_train_batch_size")
        params["num_train_epochs"] = training.get("num_train_epochs")
        params["gradient_accumulation_steps"] = training.get("gradient_accumulation_steps")
        params["model_type"] = self.model_type

        # mlflow.log_params silently truncates values > 500 chars —
        # safe for all of the above, but worth knowing.
        mlflow.log_params({k: v for k, v in params.items() if v is not None})

    def push(self, event: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Same signature as TrainingProgressCallback.push() — receives every
        event the training loop produces.
        """
        if not MLFLOW_AVAILABLE:
            return data

        step = data.get("step", 0)

        if event == "start":
            self._start()

        elif event == "log" and self._mlflow_run:
            # Training-phase metrics
            metrics = {}
            if "loss" in data:
                metrics["train/loss"] = data["loss"]
            if "learning_rate" in data:
                metrics["train/learning_rate"] = data["learning_rate"]
            if metrics:
                mlflow.log_metrics(metrics, step=step)

        elif event == "eval" and self._mlflow_run:
            # Eval-phase metrics — covers STT (WER/CER) and LLM (perplexity
            # via eval_loss) automatically, since the push() contract already
            # standardises the key names.
            metrics = {}
            for key in ("eval_loss", "eval_wer", "eval_cer"):
                if key in data:
                    metrics[f"eval/{key.replace('eval_', '')}"] = data[key]
            if metrics:
                mlflow.log_metrics(metrics, step=step)

        elif event == "params" and self._mlflow_run:
            # Trainable parameter counts — logged once at run start
            mlflow.log_params({
                "trainable_params": data.get("trainable_params"),
                "all_params": data.get("all_params"),
                "trainable_pct": data.get("trainable_pct"),
            })

        elif event in ("train_end", "end", "saved") and self._mlflow_run:
            # Log the adapter path as a tag so it's easy to find in the UI
            if event == "saved":
                adapter_path = data.get("adapter_dir") or data.get("path")
                if adapter_path:
                    mlflow.set_tag("adapter_path", str(adapter_path))
            if event == "end":
                mlflow.end_run()
                self._mlflow_run = None

        elif event == "error" and self._mlflow_run:
            mlflow.set_tag("error", str(data.get("message", "unknown error")))
            mlflow.end_run(status="FAILED")
            self._mlflow_run = None

        return data