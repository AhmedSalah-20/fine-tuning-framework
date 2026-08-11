# src/base/distributed_training.py
#
# Optional DeepSpeed / FSDP integration (Phase 6, 2026-08-11).
#
# ⚠️ HONEST SCOPE — stated plainly, not buried: this wires DeepSpeed/FSDP
# config into transformers.TrainingArguments correctly, and the resulting
# code path has been smoke-tested on this project's single local GPU
# (confirms it runs without crashing). It has NOT been validated on real
# multi-GPU hardware — that needs actual multiple GPUs, e.g. Kaggle's
# "GPU T4 x2" option (confirmed still available, same free weekly quota
# already used for Chatterbox). Don't describe this as "proven to scale" —
# the accurate claim is "designed for it, smoke-tested, real validation
# pending."
#
# Covers LLMTrainer and STTTrainer only — both use a real
# transformers.Trainer subclass (SFTTrainer / Trainer), so
# TrainingArguments' native deepspeed=/fsdp= kwargs apply directly. Does
# NOT cover ChatterboxTrainer: it's a hand-rolled training loop with no HF
# Trainer at all, so this mechanism can't reach it. Wiring DeepSpeed/FSDP
# there would mean manually wrapping the T3 model with
# deepspeed.initialize() or FullyShardedDataParallel() directly — a
# materially different, larger task, not attempted here.
#
# ⚠️ Launch-mechanism gap, also worth being upfront about: real multi-GPU
# DeepSpeed/FSDP normally needs a multi-process launcher (torchrun, or the
# `deepspeed` CLI) spawning one process per GPU. This project's
# TrainingRunner launches training in a single background thread, in a
# single process — correct for this local machine, but not how you'd
# actually run real multi-GPU training. That's separate, real work for
# whenever Kaggle 2x T4 validation actually happens — this module makes
# the TRAINER logic multi-GPU-ready, not the process-launching layer
# around it.
#
# ⚠️ DeepSpeed on Windows specifically: real support exists (confirmed via
# the official PyPI page), but it's not a plain `pip install deepspeed` —
# it needs Visual C++ Build Tools, an administrator command prompt, and
# either building from source (build_win.bat) or a community-compiled
# wheel matching this project's exact torch/CUDA/Python versions. Left
# OUT of requirements.txt deliberately for that reason — adding it there
# would break a normal `pip install -r requirements.txt` run for anyone
# who doesn't need it. On Kaggle's Linux environment, by contrast,
# `pip install deepspeed` works directly with no special setup.

from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def get_gpu_count() -> int:
    """Real, not assumed — torch.cuda.device_count(), so callers can warn
    honestly rather than silently claiming distributed training is doing
    something it isn't on this hardware."""
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def build_distributed_kwargs(distributed_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Returns extra kwargs to merge into TrainingArguments(...) for whichever
    strategy is configured. Returns {} — zero effect on existing behaviour —
    if distributed_config is None/empty or strategy is null/omitted. This
    is the default, matching every trainer run before this feature existed.
    """
    if not distributed_config:
        return {}

    strategy = distributed_config.get("strategy")
    if not strategy:
        return {}

    gpu_count = get_gpu_count()
    if gpu_count <= 1:
        print(f"⚠️ distributed.strategy={strategy!r} is set, but only "
              f"{gpu_count} GPU(s) detected on this machine. This run will "
              f"be a SMOKE TEST only — it confirms the code path doesn't "
              f"crash, it does NOT validate real multi-GPU sharding. Real "
              f"validation needs actual multiple GPUs (e.g. Kaggle's "
              f"'GPU T4 x2').", flush=True)

    if strategy == "deepspeed":
        return _build_deepspeed_kwargs(distributed_config.get("deepspeed") or {})
    elif strategy == "fsdp":
        return _build_fsdp_kwargs(distributed_config.get("fsdp") or {})
    else:
        raise ValueError(
            f"Unknown distributed.strategy={strategy!r} — expected "
            f"'deepspeed', 'fsdp', or null/omitted."
        )


def _build_deepspeed_kwargs(ds_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds a standard ZeRO config dict, passed directly as
    TrainingArguments(deepspeed=...) — transformers accepts a dict directly,
    not just a JSON file path. "auto" values are a real, documented
    HF+DeepSpeed convention: Trainer fills them in from the corresponding
    TrainingArguments value at init time, avoiding duplicated/conflicting
    settings between the two config systems.
    """
    zero_stage = int(ds_config.get("zero_stage", 2))
    if zero_stage not in (1, 2, 3):
        raise ValueError(f"distributed.deepspeed.zero_stage must be 1, 2, or 3, got {zero_stage}")

    offload_optimizer = bool(ds_config.get("offload_optimizer", False))
    offload_param = bool(ds_config.get("offload_param", False))
    if offload_param and zero_stage != 3:
        print("⚠️ distributed.deepspeed.offload_param only takes effect at "
              f"zero_stage=3 — ignored at zero_stage={zero_stage}.", flush=True)

    zero_opt: Dict[str, Any] = {"stage": zero_stage}
    if offload_optimizer:
        zero_opt["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    if offload_param and zero_stage == 3:
        zero_opt["offload_param"] = {"device": "cpu", "pin_memory": True}

    deepspeed_dict = {
        "zero_optimization": zero_opt,
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "fp16": {"enabled": "auto"},
        "bf16": {"enabled": "auto"},
    }
    return {"deepspeed": deepspeed_dict}


def _build_fsdp_kwargs(fsdp_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Builds the fsdp= / fsdp_config= kwargs TrainingArguments expects
    natively. sharding_strategy maps to the space-separated string format
    Trainer parses (e.g. "full_shard auto_wrap").
    """
    sharding_strategy = fsdp_config.get("sharding_strategy", "full_shard")
    valid_strategies = ("full_shard", "shard_grad_op", "no_shard", "hybrid_shard")
    if sharding_strategy not in valid_strategies:
        raise ValueError(
            f"distributed.fsdp.sharding_strategy must be one of "
            f"{valid_strategies}, got {sharding_strategy!r}"
        )

    min_num_params = int(fsdp_config.get("min_num_params", 100_000_000))

    return {
        "fsdp": f"{sharding_strategy} auto_wrap",
        "fsdp_config": {
            "min_num_params": min_num_params,
        },
    }