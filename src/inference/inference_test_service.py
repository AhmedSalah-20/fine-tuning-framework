# src/inference/inference_test_service.py
#
# Backs the Inference Test feature — POST /api/inference-test/{llm,stt,tts}/{run_id}
# in backend/app.py. Distinct from Benchmarking (read-only, no model loading) and
# from Deploy (writes configs/inference_config.yaml, the shared file the Voice
# Chatbot's resident engines read). This module NEVER touches inference_config.yaml
# and NEVER touches the resident stt_engine/llm_engine/speecht5_engine/tts_client
# instances app.py builds at import time — every engine here is a fresh, throwaway
# instance, built, used once, and released.
#
# Lives in src/inference/, not src/base/ — benchmark_service.py's own header states
# it "ne charge aucun modèle" (loads no model), deliberately read-only. This module
# needs to build and run LLMEngine/STTEngine/SpeechT5Engine directly, so it belongs
# next to the engines it drives, not inside the model-loading-free src/base/ package.

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.base import benchmark_service
from src.base.training_runner import get_active_runner
from src.base.grid_search_runner import get_active_sweep, sweep_is_active


class InferenceTestError(RuntimeError):
    """Base — backend/app.py's routes catch this family the same way existing
    routes already catch ValueError/FileNotFoundError/RuntimeError from
    deployment_service.py."""


class RunNotEligibleError(InferenceTestError):
    """Run doesn't exist, isn't eligible (benchmark_service.validate_run()'s own
    hard invariant), or has no adapter on disk."""


class GpuBusyError(InferenceTestError):
    """Mirrors start_training()'s existing 409 guard (backend/app.py) — same GPU,
    same conflict class, reused rather than reinvented."""

    def __init__(self, message: str, payload: dict):
        super().__init__(message)
        self.payload = payload


class InsufficientMemoryError(InferenceTestError):
    """REAL bug found 2026-08-23: a genuine 7B run's CPU-forced, fp32 load
    (~28GB for weights alone) killed the whole backend process outright — not
    a catchable Python exception, a hard OS-level kill (confirmed: the port
    stopped listening, the PID was gone, no traceback anywhere). Refusing
    loudly BEFORE attempting the load, with a real size number instead of a
    guess, protects the shared server process for every other user/tab, not
    just this one request."""


def _check_cpu_memory_budget(model_id: Optional[str]) -> None:
    """Fetches the base model's REAL on-disk weight size from its
    model.safetensors.index.json (a small metadata file, no weight download)
    and refuses if fp32-on-CPU wouldn't plausibly fit — matching this
    project's own OI-46 precedent ("absent record = proceed", not "absent
    record = block"): if the size can't be determined (single-file model, no
    index, network error, no model_id at all), this does NOT block — a real
    but unconfirmed risk is not the same as a confirmed one, and false
    positives would break every test that doesn't hit this specific issue."""
    if not model_id:
        return
    try:
        import psutil
        from huggingface_hub import hf_hub_download
        index_path = hf_hub_download(model_id, "model.safetensors.index.json")
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        # total_size is the sum of the checkpoint's OWN on-disk dtype (often
        # fp16/bf16) — this project's CPU path loads fp32 explicitly
        # (llm_engine.py), so double it for a real, not-hypothetical bound.
        native_bytes = index.get("metadata", {}).get("total_size")
        if not native_bytes:
            return
        fp32_bytes = native_bytes * 2
        available = psutil.virtual_memory().available
        # 1.5x safety margin: activations, the LoRA adapter, tokenizer,
        # generation buffers, and the rest of this already-running process
        # all need headroom beyond the base weights alone.
        if fp32_bytes * 1.5 > available:
            raise InsufficientMemoryError(
                f"Le modèle de base {model_id!r} nécessite environ "
                f"{fp32_bytes / 1e9:.1f} GB en fp32 (CPU) — seulement "
                f"{available / 1e9:.1f} GB disponibles sur cette machine. "
                f"Un test local risquerait de faire planter le serveur entier "
                f"(déjà arrivé une fois — voir CLAUDE.md §7.25). Ce modèle "
                f"est fait pour tourner sur Kaggle/un serveur GPU, pas ce poste."
            )
    except InsufficientMemoryError:
        raise
    except Exception:  # noqa: BLE001 — an inconclusive check must never block a real test
        return


def check_gpu_available(model_type: str) -> None:
    """Refuses to launch a test while real training is using this GPU for this
    modality — same reasoning start_training()'s own 409 guard already applies
    to a second training launch."""
    active = get_active_runner(model_type)
    if active is not None and active.is_running():
        raise GpuBusyError(
            "Un entraînement est en cours pour cette modalité — arrête-le "
            "avant de lancer un test d'inférence.",
            {"active": active.status_dict()},
        )
    if sweep_is_active(model_type):
        raise GpuBusyError(
            "Un Grid Search est en cours pour cette modalité — arrête-le "
            "avant de lancer un test d'inférence.",
            {"active_sweep": get_active_sweep(model_type).status_dict()},
        )


def read_adapter_base_model_id(adapter_path: Path) -> Optional[str]:
    """The one shared read of adapter_config.json -> base_model_name_or_path —
    PEFT's own standard field, confirmed present in this project's real saved
    adapters. This is the authoritative per-run base model, not
    inference_config.yaml's hardcoded local-safe default (backend/app.py's own
    comment on llm_engine's construction warns explicitly: a real adapter may
    have been trained against a different base model than the local stand-in).
    Returns None, not a guess, if the file/field is missing — callers already
    know how to fall back to their own configured default."""
    config_file = adapter_path / "adapter_config.json"
    if not config_file.is_file():
        return None
    try:
        with open(config_file, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    base_model_id = data.get("base_model_name_or_path")
    return base_model_id if isinstance(base_model_id, str) and base_model_id.strip() else None


def resolve_test_run(model_type: str, run_id: str) -> Dict[str, Any]:
    """Server-side re-check — never trusts that the caller only ever picks an
    eligible run from the /api/benchmarking/runs list. Same reasoning
    require_role() exists for: a direct API call must be refused the same way
    a hidden/disabled UI element already is."""
    if model_type not in benchmark_service.SUPPORTED_TYPES:
        raise InferenceTestError(f"Unknown model_type: {model_type!r}")

    detail = benchmark_service.load_run(model_type, run_id)
    if not detail["validity"]["eligible"]:
        raise RunNotEligibleError(
            f"Run {run_id!r} n'est pas testable : "
            f"{'; '.join(detail['validity']['reason_labels']) or 'raison inconnue'}"
        )

    adapter_path = benchmark_service.adapter_dir(model_type, run_id)
    if not adapter_path.is_dir() or not any(adapter_path.iterdir()):
        raise RunNotEligibleError(f"Aucun adapter trouvé sous {adapter_path}")

    return {
        "run_id": run_id,
        "model_type": model_type,
        "adapter_path": adapter_path,
        "base_model_id": read_adapter_base_model_id(adapter_path),
    }


def _release_gpu(engine_obj) -> None:
    """Lightweight version of training_runner.py's/chatterbox_sweep.py's own
    _release_gpu(). Deliberately SKIPS their accelerate.state.{PartialState,
    AcceleratorState,GradientState}._reset_state() calls (OI-42): that fix
    targets state transformers.Trainer itself pins across SEQUENTIAL launches
    in the same process. No engine here (LLMEngine/STTEngine/SpeechT5Engine)
    ever imports or touches transformers.Trainer — there's no equivalent
    singleton to reset for a single inference call."""
    del engine_obj
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def run_llm_inference_test(
    run_id: str, message: str, *,
    llm_config: dict, temperature: float = 0.7, top_p: float = 0.9,
    max_new_tokens: int = 256,
) -> Dict[str, Any]:
    check_gpu_available("llm")
    resolved = resolve_test_run("llm", run_id)
    _check_cpu_memory_budget(resolved["base_model_id"])

    from src.inference.llm_engine import LLMEngine
    # device="cpu" forced, NOT "auto" — the resident, deployed llm_engine
    # already occupies real VRAM on this 3GB card (STT+LLM already use ~2.47GB
    # combined per inference_config.yaml's own comments). A throwaway test
    # instance of the SAME modality sharing "auto"/cuda risks a real CUDA OOM
    # against the very engine this feature must not disturb.
    engine = LLMEngine(
        llm_config,
        model_id=resolved["base_model_id"],
        adapter_path=str(resolved["adapter_path"]),
        device="cpu",
    )
    try:
        reply = engine.generate_reply(
            message, max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p,
        )
    finally:
        _release_gpu(engine)

    return {**resolved, "reply": reply}


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------

def run_stt_inference_test(run_id: str, audio_array, sampling_rate: int, *, stt_config: dict) -> Dict[str, Any]:
    check_gpu_available("stt")
    resolved = resolve_test_run("stt", run_id)
    _check_cpu_memory_budget(resolved["base_model_id"])

    from src.inference.stt_engine import STTEngine
    engine = STTEngine(
        stt_config,
        model_id=resolved["base_model_id"],
        adapter_path=str(resolved["adapter_path"]),
        device="cpu",  # same reasoning as run_llm_inference_test above
    )
    try:
        transcription = engine.transcribe(audio_array, sampling_rate)
    finally:
        _release_gpu(engine)

    return {**resolved, "transcription": transcription}


# ---------------------------------------------------------------------------
# TTS — architecture-routed, mirrors tts_router.py's own resolve() shape
# ---------------------------------------------------------------------------

def run_tts_inference_test(
    run_id: str, text: str, *,
    tts_config: dict, tts_client, default_reference_audio_path: Optional[str],
    default_architecture: str,
) -> Dict[str, Any]:
    check_gpu_available("tts")
    resolved = resolve_test_run("tts", run_id)

    # Same "absent record" rule as OI-46/OI-49: no architecture.json means a
    # pre-fix adapter, defaulted to the same architecture tts_registry itself
    # defaults to, not an error.
    architecture = default_architecture
    arch_file = resolved["adapter_path"] / "architecture.json"
    if arch_file.is_file():
        with open(arch_file, encoding="utf-8") as f:
            architecture = json.load(f).get("architecture", default_architecture)

    if architecture == "speecht5":
        from src.inference.speecht5_engine import SpeechT5Engine
        engine = SpeechT5Engine(
            tts_config,
            model_id=resolved["base_model_id"],
            adapter_path=str(resolved["adapter_path"]),
            # No per-run reference-audio concept in this project — reuses the
            # globally configured one, same as the resident engine would.
            reference_audio_path=default_reference_audio_path,
            device="cpu",  # already this modality's configured default anyway
        )
        try:
            audio_bytes = engine.synthesize_wav_bytes(text)
        finally:
            _release_gpu(engine)
    else:
        # Chatterbox has no model_id/base-model concept in this project's
        # confirmed usage (ChatterboxMultilingualTTS.from_pretrained() takes
        # no model_id) — resolved["base_model_id"] is read (the helper is
        # shared across all three modalities) but genuinely unused on this
        # path, not silently dropped by mistake.
        audio_bytes = tts_client.test_synthesize(
            adapter_path=str(resolved["adapter_path"]),
            text=text,
            reference_audio_path=default_reference_audio_path,
        )

    return {**resolved, "architecture": architecture, "audio_bytes": audio_bytes}
