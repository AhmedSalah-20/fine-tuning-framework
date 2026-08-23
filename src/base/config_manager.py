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
        # NESTED BY ARCHITECTURE (2026-08-15) — "tts" now covers two real
        # trainers (Chatterbox, SpeechT5), each with its own attention
        # module naming and its own proven-or-untested LoRA scope. A single
        # shared preset can't serve both once SpeechT5 exists to actually
        # disagree with Chatterbox's choices (see AVAILABLE_TARGET_MODULES
        # below for the concrete naming collision this avoids: o_proj vs
        # out_proj). The original note below still applies to BOTH
        # sub-entries as written.
        "chatterbox": {
            # UPDATED 2026-08-XX — ChatterboxTrainer is real now, not a
            # placeholder (a Kaggle run trained successfully, loss
            # 5.25→4.84 over 4 steps). That run used r=16 with all four
            # confirmed target modules (q/k/v/o_proj), not this narrower
            # preset specifically — this "conservative" one (r=8, q/v only)
            # is a real, legitimate, even-lighter LoRA scope, same shape as
            # STT's own conservative preset, but hasn't itself been run
            # yet. Missing k_proj/o_proj isn't a bug — just narrower than
            # what was tested tonight.
            "conservative": {
                "label": "Conservative",
                "lora_r": 8,
                "lora_alpha": 16,
                "target_modules": ["q_proj", "v_proj"],
            },
        },
        "speecht5": {
            # NEW (2026-08-15) — matches the local smoke-test LoRA config
            # already exercised this session (r=8, q/v only), not guessed.
            # No "proven Kaggle-scale" preset yet for the same reason
            # nothing else about SpeechT5 is marked proven yet (OI-34).
            "conservative": {
                "label": "Conservative",
                "lora_r": 8,
                "lora_alpha": 16,
                "target_modules": ["q_proj", "v_proj"],
            },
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
# successfully with this value.
#
# NESTED BY ARCHITECTURE (2026-08-15) — the structural gap flagged below
# (kept for the history) predicted exactly this moment: SpeechT5Trainer is
# real now, not hypothetical. Checked its actual _lora_task_type()
# directly rather than assume the old flat None still covers both — it
# also returns None (same generic-PeftModel reasoning as Whisper and
# Chatterbox), so nesting doesn't change today's resolved value for
# either architecture. What it does is stop a future change to either
# trainer's task_type from silently overwriting the other's entry, which
# was the real risk this whole time, not the current value.
# [ORIGINAL NOTE] this dict used to have ONE slot per pipeline_type, but
# "tts" covers two different architectures (Chatterbox, and SpeechT5 —
# model.architecture in tts_config.yaml routes between them), with
# nowhere for a second TTS value to live without the two silently
# overwriting each other's entry.
LORA_TASK_TYPE: dict[str, Any] = {
    "llm": "CAUSAL_LM",
    "stt": None,
    "tts": {"chatterbox": None, "speecht5": None},
}


def resolve_tts_architecture_entry(entry: Any, architecture: str, default: Any = None) -> Any:
    """The four TTS-relevant tables in this module (LORA_PRESETS["tts"],
    LORA_TASK_TYPE["tts"], ENVIRONMENT_PROFILES["tts"],
    AVAILABLE_TARGET_MODULES["tts"]) are all nested one level deeper by
    architecture ("chatterbox" | "speecht5") — this is the one shared
    lookup for all four, so there's a single place to change if a third
    TTS architecture is ever added. Non-dict entries (llm/stt, which
    aren't nested this way) pass through unchanged — callers only apply
    this when pipeline_type == "tts"."""
    if not isinstance(entry, dict):
        return entry
    return entry.get(architecture, default)

# ---------------------------------------------------------------------------
# Environment profiles (§8 local-vs-Kaggle, formalized per §6 Phase 2 roadmap).
# Local defaults assume at least a small CUDA GPU is present for the smoke test
# (§8) — if you're truly CPU-only, flip use_4bit to False per-request via
# overrides, since bitsandbytes 4-bit needs CUDA.
# ---------------------------------------------------------------------------
ENVIRONMENT_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    # NOTE (OI-22, closed 2026-08-23): no profile below carries max_samples
    # anymore — confirmed real dead computation, not just suspected. See
    # apply_environment()'s own comment for the full mechanism. Set
    # max_samples directly in the Data Pipeline tab; it has no effect from
    # here regardless of which environment a training launch picks.
    "llm": {
        "local": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "per_device_train_batch_size": 1,
                   "gradient_accumulation_steps": 4, "use_4bit": True},
        "kaggle": {"model_id": "Qwen/Qwen2-7B-Instruct", "per_device_train_batch_size": 2,
                   "gradient_accumulation_steps": 8, "use_4bit": True},
    },
    "stt": {
        "local": {"model_id": "openai/whisper-small", "per_device_train_batch_size": 2,
                  "gradient_accumulation_steps": 4, "use_4bit": True},
        "kaggle": {"model_id": "openai/whisper-large-v3", "per_device_train_batch_size": 4,
                   "gradient_accumulation_steps": 8, "use_4bit": True},
    },
    "tts": {
        # NESTED BY ARCHITECTURE (2026-08-15) — this whole profile was
        # Chatterbox-only. Confirmed real, not just theoretical, by reading
        # apply_environment() itself: it injects model_id from here
        # whenever a request doesn't explicitly override it, which for TTS
        # meant EVERY UI-launched training got "ResembleAI/chatterbox" —
        # including a SpeechT5 run — since TRAINING_SCHEMA.tts (script.js)
        # has no model: section to send an override from in the first
        # place. Override precedence (§6.1) is exactly why this stayed
        # invisible: a profile silently filling a gap looks identical to a
        # profile silently filling the WRONG gap.
        "chatterbox": {
            # FIXED 2026-08-XX — this profile still said facebook/mms-tts-ara
            # (batch sizes 2/8) and was missed in the sweep that updated
            # everywhere else during the MMS-removal pivot (§10 P5.1). Two
            # real problems, not just staleness: MMS is the model that got
            # DELETED from this project for a licence conflict, and batch
            # sizes of 2/8 directly contradict ChatterboxTrainer.train()'s
            # hard requirement of exactly 1 (_prepare_batch() only handles
            # batch_size=1, raises otherwise) — a real launch through
            # /api/training/start/tts with environment=local or =kaggle and
            # no explicit batch-size override would have crashed immediately
            # on this. Both fixed to match the real, Kaggle-proven run
            # (2026-08-XX, loss 5.25→4.84 over 4 steps). Same model both
            # environments on purpose — Chatterbox Multilingual is small
            # enough that local/kaggle mainly differ in how much of the
            # dataset gets pulled (max_samples), not in model choice.
            "local": {"model_id": "ResembleAI/chatterbox", "per_device_train_batch_size": 1,
                      "gradient_accumulation_steps": 8, "use_4bit": False},
            "kaggle": {"model_id": "ResembleAI/chatterbox", "per_device_train_batch_size": 1,
                       "gradient_accumulation_steps": 8, "use_4bit": False},
        },
        "speecht5": {
            # NEW (2026-08-15) — "local" matches the small local smoke-test
            # config already exercised this session (not guessed).
            # "kaggle" is a reasoned scale-up (bigger batch) — NOT yet run
            # for real, same "not confirmed" status as everything else about
            # SpeechT5 (OI-34). Unlike Chatterbox, SpeechT5 has no hard
            # batch_size=1 requirement — real Seq2SeqTrainer, normal
            # batching — so these numbers are a starting point to tune, not
            # a constraint like Chatterbox's.
            "local": {"model_id": "microsoft/speecht5_tts", "per_device_train_batch_size": 2,
                      "gradient_accumulation_steps": 4, "use_4bit": False},
            "kaggle": {"model_id": "microsoft/speecht5_tts", "per_device_train_batch_size": 8,
                       "gradient_accumulation_steps": 2, "use_4bit": False},
        },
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
#
# TTS nested by architecture for the exact same reason (2026-08-15): T3
# (Chatterbox, Llama-style) uses "o_proj"; SpeechT5's attention uses
# "out_proj" — confirmed by direct inspection of transformers' own
# modeling_speecht5.py (SpeechT5Attention.__init__), not assumed from the
# Whisper precedent above. The old flat ["q_proj", "v_proj"] was
# accidentally safe for both only because it happened to omit the one name
# that differs — which also meant neither architecture could offer its
# actually-proven full set through the UI (Chatterbox's real Kaggle run
# used q/k/v/o_proj). Nesting fixes the collision AND the artificial
# ceiling in one move.
# ---------------------------------------------------------------------------
AVAILABLE_TARGET_MODULES: dict[str, Any] = {
    "llm": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "stt": ["q_proj", "k_proj", "v_proj", "out_proj"],
    "tts": {
        "chatterbox": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "speecht5": ["q_proj", "k_proj", "v_proj", "out_proj"],
    },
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

        UPDATED 2026-08-15 — for pipeline_type=="tts", LORA_PRESETS["tts"] is
        nested by architecture (model.architecture); resolved via
        resolve_tts_architecture_entry() before doing anything else, so a
        "conservative" lookup can't accidentally return the other
        architecture's preset.
        """
        presets = LORA_PRESETS.get(self.pipeline_type, {})
        if self.pipeline_type == "tts":
            presets = resolve_tts_architecture_entry(presets, self._tts_architecture(), {})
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
                # FIXED (OI-20): value can be a mutable object (e.g.
                # target_modules, a list) living inside the module-level
                # LORA_PRESETS dict. Assigning it directly shares that same
                # list by reference into this request's merged config — any
                # future in-place mutation downstream (an .append()/.remove()
                # on merged_peft[key]) would silently corrupt LORA_PRESETS
                # for every future request. Deep-copy so each request gets
                # its own independent value.
                merged_peft[key] = copy.deepcopy(value)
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

        UPDATED 2026-08-15 — for pipeline_type=="tts", ENVIRONMENT_PROFILES
        ["tts"] is nested by architecture; resolved before use, same as
        apply_preset() below. This is the actual fix for the confirmed bug
        where every UI-launched TTS training got "ResembleAI/chatterbox" as
        model_id regardless of which architecture was actually intended.
        """
        profiles = ENVIRONMENT_PROFILES.get(self.pipeline_type, {})
        if self.pipeline_type == "tts":
            profiles = resolve_tts_architecture_entry(profiles, self._tts_architecture(), {})
        if environment not in profiles:
            raise KeyError(f"Unknown environment {environment!r}. Available: {list(profiles.keys())}")
        profile = profiles[environment]
        merged = self.merged()

        model_over = self.overrides.get("model", {}) or {}
        training_over = self.overrides.get("training", {}) or {}
        peft_over = self.overrides.get("peft", {}) or {}

        if "model_id" not in model_over:
            merged["model"]["model_id"] = profile["model_id"]
        if "per_device_train_batch_size" not in training_over:
            merged["training"]["per_device_train_batch_size"] = profile["per_device_train_batch_size"]
        if "gradient_accumulation_steps" not in training_over:
            merged["training"]["gradient_accumulation_steps"] = profile["gradient_accumulation_steps"]
        # REMOVED (OI-22, confirmed real, not just suspected): this used to
        # write merged["dataset"]["max_samples"] here, but grepped every
        # trainer (llm_trainer.py, stt_trainer.py, chatterbox_trainer.py,
        # speecht5_trainer.py) and training_runner.py — zero of them ever
        # read config["dataset"]["max_samples"]. Not an oversight: by the
        # time a training LAUNCH runs, the Gold dataset it trains on is
        # already built and fixed on disk (loaded via load_from_disk()) —
        # row-count truncation only ever does something at Data Pipeline
        # BUILD time, which this method has no reach into. Computing and
        # storing a value nothing downstream consumes is itself misleading
        # (§9, fail loud not fake) — removed rather than left silently
        # inert. Set max_samples directly in the Data Pipeline tab instead.
        if "use_4bit" not in peft_over:
            merged["peft"]["use_4bit"] = profile["use_4bit"]

        self._environment = environment
        return self

    def _tts_architecture(self) -> str:
        """Which TTS architecture this instance's merged config resolves to
        — read from model.architecture the same way tts_pipeline.py's
        gold() does (`... or "chatterbox"`), so a config that never
        mentions architecture at all still resolves consistently with
        whatever the pipeline stage would have done, not a second,
        independently-drifting default."""
        return (self.merged().get("model", {}) or {}).get("architecture") or "chatterbox"

    def build_lora_config(self):
        """Constructs and returns a REAL peft.LoraConfig. If the UI sent a bad
        rank/target_modules combo, this raises here — before any model download
        or training attempt.

        UPDATED 2026-08-15 — for pipeline_type=="tts", LORA_TASK_TYPE["tts"]
        is nested by architecture; resolved before use. Currently a no-op
        in practice (both architectures resolve to None today — confirmed
        by reading speecht5_trainer.py's _lora_task_type() directly), but
        stops that from being silently assumed if either trainer's
        requirement ever changes.
        """
        task_type = LORA_TASK_TYPE.get(self.pipeline_type)
        if self.pipeline_type == "tts":
            task_type = resolve_tts_architecture_entry(task_type, self._tts_architecture())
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