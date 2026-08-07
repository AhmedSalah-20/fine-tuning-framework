"""
src/base/config_manager.py

Phase 2 (LoRA & Quantization) shared config layer.

Single source of truth for:
  - merging a pipeline's base YAML config (llm_config / stt_config / tts_config,
    already loaded once at startup in app.py per CLAUDE.md §2.3) with a per-request
    UI overrides dict, WITHOUT ever writing back to the YAML on disk. This matches
    the Phase 2 roadmap direction already agreed in CLAUDE.md §6: a PUT that
    rewrites the YAML has the same shared-mutation-risk shape as the original §4.1
    pipeline bug, and it makes LoRA experiments invisible in git history. In-memory
    override + a persisted snapshot solves both.
  - building REAL peft.LoraConfig / transformers.BitsAndBytesConfig objects from
    the merged config. This is the validation step: a bad rank/target_modules
    combo from the UI raises here, before any model download or training attempt.
  - applying named LoRA presets and local/kaggle environment profiles.
  - persisting a config snapshot JSON next to a run's Gold dataset
    (outputs/gold/{pipeline}/{run_id}/lora_config.json), so Phase 4 Benchmarking
    can later look up exactly which config produced which run_id (CLAUDE.md §6).

Ownership boundary: BaseTrainer keeps owning the training lifecycle
(load_model/train/save_model/inference — already established, don't touch).
ConfigManager owns config resolution/validation/persistence and is composed
INTO BaseTrainer, not merged with it — same "shared cross-pipeline logic goes
in src/base/" convention as data_sources.py / text_utils.py / persistence.py
(CLAUDE.md §9).
"""

import copy
import json
import os
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# LoRA presets — Darija-specific starting points from the Phase 2 roadmap
# discussion (CLAUDE.md §6). NOT settled answers — validate empirically in
# Phase 3/4. Kept in Python, not YAML: a preset is a named bundle of several
# peft: keys for a specific architecture family, not a single tunable, and the
# API needs to serve this as JSON to the frontend anyway.
#
# LLM note: CLAUDE.md's own roadmap reasoning is that Darija dialect adaptation
# "likely needs MLP capacity, not just attention" — so unlike STT, LLM's
# "conservative" preset here is still the FULL target_modules set, just at a
# lower rank, not attention-only. Flag if you wanted attention-only instead.
# ---------------------------------------------------------------------------
_LLM_FULL_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

LORA_PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "llm": {
        "conservative": {
            "label": "Conservative",
            "lora_r": 16,
            "lora_alpha": 32,
            "target_modules": _LLM_FULL_TARGETS,
        },
        "dialect_adapted": {
            "label": "Dialect-Adapted",
            "lora_r": 32,
            "lora_alpha": 64,
            "target_modules": _LLM_FULL_TARGETS,
        },
        "aggressive": {
            "label": "Aggressive",
            "lora_r": 64,
            "lora_alpha": 128,
            "target_modules": _LLM_FULL_TARGETS,
        },
    },
    "stt": {
        "conservative": {
            "label": "Conservative",
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
        },
        "aggressive": {
            "label": "Aggressive",
            "lora_r": 16,
            "lora_alpha": 32,
            # CLAUDE.md §6 note: target_modules matches by NAME across encoder +
            # decoder + cross-attention simultaneously in PEFT for Whisper — this
            # is not just "the decoder". Check print_trainable_parameters() output
            # before assuming this expanded where you expect.
            "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
        },
    },
    "tts": {
        # UPDATED 2026-08-XX — ChatterboxTrainer is real now, not a
        # placeholder (a Kaggle run trained successfully, loss 5.25→4.84
        # over 4 steps). That run used r=16 with all four confirmed target
        # modules (q/k/v/o_proj), not this narrower preset specifically —
        # this "conservative" one (r=8, q/v only) is a real, legitimate,
        # even-lighter LoRA scope, same shape as STT's own conservative
        # preset, but hasn't itself been run yet. Missing k_proj/o_proj
        # isn't a bug — just narrower than what was tested tonight.
        "conservative": {
            "label": "Conservative",
            "lora_r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
        },
    },
}

# task_type: LLM uses CAUSAL_LM. STT: FIXED 2026-07-27 — was "SEQ_2_SEQ_LM",
# which routes PEFT through PeftModelForSeq2SeqLM, whose forward() explicitly
# passes input_ids= to the base model. Whisper's forward takes input_features
# and rejects input_ids entirely (confirmed: PEFT issue #1988, TypeError
# "WhisperForConditionalGeneration.forward() got an unexpected keyword
# argument 'input_ids'"). None routes through the generic PeftModel, whose
# forward() is a plain passthrough — matches stt_trainer.py's
# _lora_task_type(), which must stay in sync with this or validation and
# training build two different LoraConfigs (§9).
#
# TTS: confirmed correct for Chatterbox (2026-08-XX) — ChatterboxTrainer.
# _lora_task_type() also returns None (T3 isn't a standard PEFT task type
# either, same situation Whisper was in), and a real Kaggle run trained
# successfully with this value. Nothing to fix here today.
#
# ⚠️ NEW STRUCTURAL GAP, not urgent yet: this dict has ONE slot per
# pipeline_type, but "tts" now covers two different architectures
# (Chatterbox, and eventually SpeechT5 — model.architecture in
# tts_config.yaml routes between them). Chatterbox needs None here.
# SpeechT5 trains through a standard transformers.Seq2SeqTrainer (§5.7) —
# plausible it needs a real task_type instead of None once it's built, and
# there's nowhere for a second TTS value to live without the two
# architectures silently overwriting each other's entry. Real fix: nest
# this by architecture too, matching why model.architecture exists in the
# first place. Not needed until SpeechT5Trainer is actually implemented —
# flagging now so it isn't rediscovered the hard way later.
LORA_TASK_TYPE: dict[str, Optional[str]] = {
    "llm": "CAUSAL_LM",
    "stt": None,
    "tts": None,
}

# ---------------------------------------------------------------------------
# Environment profiles (§8 local-vs-Kaggle, formalized per §6 Phase 2 roadmap).
# Local defaults assume at least a small CUDA GPU is present for the smoke test
# (§8) — if you're truly CPU-only, flip use_4bit to False per-request via
# overrides, since bitsandbytes 4-bit needs CUDA.
# ---------------------------------------------------------------------------
ENVIRONMENT_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "llm": {
        "local": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "per_device_train_batch_size": 1,
                   "gradient_accumulation_steps": 4, "max_samples": 200, "use_4bit": True},
        "kaggle": {"model_id": "Qwen/Qwen2-7B-Instruct", "per_device_train_batch_size": 2,
                   "gradient_accumulation_steps": 8, "max_samples": None, "use_4bit": True},
    },
    "stt": {
        "local": {"model_id": "openai/whisper-small", "per_device_train_batch_size": 2,
                  "gradient_accumulation_steps": 4, "max_samples": 200, "use_4bit": True},
        "kaggle": {"model_id": "openai/whisper-large-v3", "per_device_train_batch_size": 4,
                   "gradient_accumulation_steps": 8, "max_samples": None, "use_4bit": True},
    },
    "tts": {
        # FIXED 2026-08-XX — this profile still said facebook/mms-tts-ara
        # (batch sizes 2/8) and was missed in the sweep that updated
        # everywhere else during the MMS-removal pivot (§10 P5.1). Two real
        # problems, not just staleness: MMS is the model that got DELETED
        # from this project for a licence conflict, and batch sizes of 2/8
        # directly contradict ChatterboxTrainer.train()'s hard requirement
        # of exactly 1 (_prepare_batch() only handles batch_size=1, raises
        # otherwise) — a real launch through /api/training/start/tts with
        # environment=local or =kaggle and no explicit batch-size override
        # would have crashed immediately on this. Both fixed to match the
        # real, Kaggle-proven run (2026-08-XX, loss 5.25→4.84 over 4 steps).
        # Same model both environments on purpose — Chatterbox Multilingual
        # is small enough that local/kaggle mainly differ in how much of the
        # dataset gets pulled (max_samples), not in model choice.
        "local": {"model_id": "ResembleAI/chatterbox", "per_device_train_batch_size": 1,
                  "gradient_accumulation_steps": 8, "max_samples": 200, "use_4bit": False},
        "kaggle": {"model_id": "ResembleAI/chatterbox", "per_device_train_batch_size": 1,
                   "gradient_accumulation_steps": 8, "max_samples": None, "use_4bit": False},
    },
}


def build_lora_config_from_dict(peft_cfg: dict, task_type: Optional[str] = None):
    """Pure function: dict -> real peft.LoraConfig. Factored out so BOTH
    ConfigManager (validating at the API layer, before a trainer even exists)
    AND BaseTrainer (building the same object again inside a trainer's
    load_model()/train(), from self.config['peft']) call this ONE
    implementation instead of each having their own inline construction —
    that duplication is exactly what caused llm_trainer.py's config-key
    mismatch bug in the first place (§9's "shared logic goes in src/base/,
    not duplicated" convention, applied here)."""
    from peft import LoraConfig

    kwargs = dict(
        r=int(peft_cfg["lora_r"]),
        lora_alpha=int(peft_cfg["lora_alpha"]),
        lora_dropout=float(peft_cfg.get("lora_dropout", 0.05)),
        target_modules=list(peft_cfg["target_modules"]),
        bias="none",
    )
    if task_type:
        kwargs["task_type"] = task_type
    return LoraConfig(**kwargs)


def build_quantization_config_from_dict(peft_cfg: dict, bf16: bool = False):
    """Pure function: dict -> real transformers.BitsAndBytesConfig, or None if
    use_4bit is off. Same sharing rationale as build_lora_config_from_dict."""
    if not peft_cfg.get("use_4bit", False):
        return None
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        bnb_4bit_use_double_quant=True,
    )


# ---------------------------------------------------------------------------
# Candidate target_modules per pipeline type — the full set the UI can offer
# as toggleable tags. Kept here (not in the frontend) for the same reason
# LORA_PRESETS/ENVIRONMENT_PROFILES are: one source of truth, served as JSON.
# This also captures a real architecture difference worth not hardcoding
# twice: Whisper's attention output projection is named "out_proj", not
# "o_proj" like LLaMA/Qwen-family models — a naming detail that's easy to
# silently get wrong if the frontend maintains its own copy.
# ---------------------------------------------------------------------------
AVAILABLE_TARGET_MODULES: dict[str, list[str]] = {
    "llm": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "stt": ["q_proj", "k_proj", "v_proj", "out_proj"],
    "tts": ["q_proj", "v_proj"],
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a DEEP COPY of `base`. Never mutates either
    input. Worth being paranoid about this specifically: ConfigManager instances get
    built per-request from the SAME module-level yaml dict app.py loaded once at
    startup (llm_config/stt_config/tts_config) — this is exactly the shallow-copy
    mutation bug class the original §4.1 pipeline bug already burned you on once."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class ConfigManager:
    """
    Wraps one pipeline's base YAML config (as already loaded into memory by app.py
    at startup) plus a per-request overrides dict from the UI. Never touches the
    YAML file on disk — see module docstring.

    Usage (mirrors the pattern app.py's pipeline routes already use for
    advanced_config, per CLAUDE.md §2.3):

        cm = ConfigManager("llm", llm_config, request.overrides)
        cm.apply_environment(request.environment)      # optional
        cm.apply_preset(request.preset)                 # optional
        lora_cfg = cm.build_lora_config()                # validates
        quant_cfg = cm.build_quantization_config()        # validates
        snapshot_path = cm.save_snapshot(request.run_id)
    """

    def __init__(self, pipeline_type: str, base_config: dict, overrides: Optional[dict] = None):
        if pipeline_type not in ("llm", "stt", "tts"):
            raise ValueError(f"Unknown pipeline_type: {pipeline_type!r}")
        self.pipeline_type = pipeline_type
        self.base_config = base_config
        self.overrides = overrides or {}
        self._environment: Optional[str] = None
        self._merged: Optional[dict] = None

    def merged(self) -> dict:
        """dataset: is intentionally left untouched here — Phase 2 only overrides
        model:/peft:/training:. Dataset config stays the Data Pipeline tab's job,
        keeping the two tabs' responsibilities from bleeding into each other."""
        if self._merged is None:
            relevant_overrides = {
                k: v for k, v in self.overrides.items() if k in ("model", "peft", "training")
            }
            self._merged = _deep_merge(self.base_config, relevant_overrides)
        return self._merged

    def apply_preset(self, preset_name: str) -> "ConfigManager":
        """Fill in peft: values from a named preset — ONLY for keys the request
        didn't already explicitly override. Returns self for chaining. Raises
        KeyError (caller maps this to HTTP 400) if the preset doesn't exist for
        this pipeline_type — fail loud, don't silently fall back to something
        the user didn't ask for.

        FIXED 2026-07-28 — same bug class as apply_environment(): this used to
        unconditionally overwrite peft: with the preset's fixed values, so
        editing rank/alpha manually after picking a preset had zero effect —
        flagged as a gotcha several turns ago, now has the fix to match.
        """
        presets = LORA_PRESETS.get(self.pipeline_type, {})
        if preset_name not in presets:
            raise KeyError(
                f"Unknown preset {preset_name!r} for {self.pipeline_type}. "
                f"Available: {list(presets.keys())}"
            )
        preset = {k: v for k, v in presets[preset_name].items() if k != "label"}
        peft_over = self.overrides.get("peft", {}) or {}
        merged_peft = self.merged()["peft"]
        for key, value in preset.items():
            if key not in peft_over:
                merged_peft[key] = value
        return self

    def apply_environment(self, environment: str) -> "ConfigManager":
        """Fill in model_id / batch size / max_samples / use_4bit from the
        local|kaggle profile — but ONLY for keys the request didn't already
        explicitly send in overrides.

        FIXED 2026-07-28 — this was the actual cause of "my UI changes to
        per_device_train_batch_size / gradient_accumulation_steps get
        ignored". The old version ran AFTER merged() had already deep-merged
        `overrides` in, then unconditionally overwrote these exact keys with
        ENVIRONMENT_PROFILES's fixed numbers — so whatever you typed in the
        form was silently clobbered by the environment's defaults on every
        single request, not just the first hydration. Same class of bug as
        apply_preset() below (already flagged, now fixed the same way):
        environment/preset should only supply a value when the request
        didn't provide one, not overwrite one that's already there.
        """
        profiles = ENVIRONMENT_PROFILES.get(self.pipeline_type, {})
        if environment not in profiles:
            raise KeyError(f"Unknown environment {environment!r}. Available: {list(profiles.keys())}")
        profile = profiles[environment]
        merged = self.merged()

        model_over = self.overrides.get("model", {}) or {}
        training_over = self.overrides.get("training", {}) or {}
        peft_over = self.overrides.get("peft", {}) or {}
        dataset_over = self.overrides.get("dataset", {}) or {}

        if "model_id" not in model_over:
            merged["model"]["model_id"] = profile["model_id"]
        if "per_device_train_batch_size" not in training_over:
            merged["training"]["per_device_train_batch_size"] = profile["per_device_train_batch_size"]
        if "gradient_accumulation_steps" not in training_over:
            merged["training"]["gradient_accumulation_steps"] = profile["gradient_accumulation_steps"]
        if "max_samples" not in dataset_over:
            merged.setdefault("dataset", {})["max_samples"] = profile["max_samples"]
        if "use_4bit" not in peft_over:
            merged["peft"]["use_4bit"] = profile["use_4bit"]

        self._environment = environment
        return self

    def build_lora_config(self):
        """Constructs and returns a REAL peft.LoraConfig. If the UI sent a bad
        rank/target_modules combo, this raises here — before any model download
        or training attempt."""
        task_type = LORA_TASK_TYPE.get(self.pipeline_type)
        return build_lora_config_from_dict(self.merged()["peft"], task_type=task_type)

    def build_quantization_config(self):
        """Returns a transformers.BitsAndBytesConfig, or None if use_4bit is off
        for this run (e.g. TTS's mms-tts-ara default — see ENVIRONMENT_PROFILES)."""
        merged = self.merged()
        return build_quantization_config_from_dict(merged["peft"], bf16=bool(merged["training"].get("bf16")))

    def save_snapshot(self, run_id: str, output_dir: Optional[str] = None) -> str:
        """Persists the merged model:/peft:/training: config as JSON alongside the
        Gold layer — outputs/gold/{pipeline}/{run_id}/lora_config.json by default,
        matching persistence.py's existing layout (CLAUDE.md §4.1) so Phase 4
        Benchmarking can find both the dataset and the config from one run_id.
        dataset: is deliberately excluded — that's already fully captured by the
        Gold dataset itself."""
        base_dir = output_dir or os.path.join("outputs", "gold", self.pipeline_type, run_id)
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        snapshot_path = os.path.join(base_dir, "lora_config.json")

        merged = self.merged()
        snapshot = {
            "pipeline_type": self.pipeline_type,
            "run_id": run_id,
            "environment": self._environment,
            "model": merged["model"],
            "peft": merged["peft"],
            "training": merged["training"],
        }
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, ensure_ascii=False)
        return snapshot_path