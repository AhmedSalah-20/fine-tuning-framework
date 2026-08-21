"""
src/base/deployment_service.py — the WRITE half of "train, benchmark, deploy
the best model." benchmark_service.py is deliberately read-only (its own
header says so explicitly: "ne charge aucun modèle, ne touche pas au GPU,
ne lance rien"); this is where that boundary gets crossed on purpose, kept
in its own file so benchmark_service.py's own stated contract stays true.

Two things live here:

  - get_active_deployment(): what's actually live right now, read straight
    from configs/inference_config.yaml. This is what should power the
    chatbot's "Active Model" panel — replacing the static label it's shown
    since the very first mockup — rather than a second, separate tracking
    system that could quietly drift out of sync with reality.

  - deploy_run(): point one modality's adapter_path at a specific, chosen
    run's saved adapter. Deliberately ONE EXPLICIT CALL PER DEPLOY, not a
    background process that picks automatically. Reasoning: eval_loss /
    perplexity / WER are a real signal, but not the whole picture —
    tonight's own TTS reference-clip choice was made by listening, not by
    a number, and PRIMARY_METRIC["tts"] in benchmark_service.py has no key
    at all for exactly that reason. A human stays in the loop for the
    decision; only the mechanical part (finding the path, editing the
    file) is automated.

⚠️ Real, current gap surfaced while building this (2026-08-08): this
module resolves adapter paths via benchmark_service.adapter_dir(), which
assumes every run lives at outputs/adapters/{model_type}/{run_id}/. The
LLM adapter currently deployed by hand in inference_config.yaml
(outputs/llm_tunisian/checkpoint-40) does NOT follow that convention —
it won't be discoverable through this module or through Benchmarking's
own discover_runs("llm"). Worth resolving before relying on this for LLM
specifically; STT's manually-set path does match the convention already.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ruamel.yaml import YAML

from src.base.benchmark_service import adapter_dir, SUPPORTED_TYPES
from src.base.config_manager import AVAILABLE_TARGET_MODULES

INFERENCE_CONFIG_PATH = Path("configs") / "inference_config.yaml"

_yaml = YAML()
_yaml.preserve_quotes = True  # round-trips the file's existing formatting/
                               # comments intact — plain yaml.safe_load() +
                               # safe_dump() would silently strip every
                               # comment in the file on the first deploy.


def _load_raw() -> dict:
    with open(INFERENCE_CONFIG_PATH, encoding="utf-8") as f:
        return _yaml.load(f)


def _save_raw(data: dict) -> None:
    with open(INFERENCE_CONFIG_PATH, "w", encoding="utf-8") as f:
        _yaml.dump(data, f)


def _infer_run_id(model_type: str, adapter_path: str) -> Optional[str]:
    """Best-effort reverse lookup: does this path look like it came from
    adapter_dir()? If not — e.g. a path set by hand before this feature
    existed, like tonight's LLM one — this correctly returns None rather
    than guessing wrong. None here is honest, not a bug.

    CHANGED (2026-08-08): a real bug caught on the very first live test —
    compared an absolute path (what's actually stored in the config)
    against adapter_dir()'s relative one directly, which can never be
    equal even when they point to the exact same real folder. Both sides
    now resolved to absolute before comparing."""
    try:
        p = Path(adapter_path).resolve()
        expected_parent = adapter_dir(model_type, p.name).resolve().parent
        if p.parent == expected_parent:
            return p.name
    except Exception:
        pass
    return None


def get_active_deployment() -> Dict[str, Any]:
    """What's actually live right now, for all three modalities, straight
    from the one file that controls it."""
    data = _load_raw()
    out: Dict[str, Any] = {}
    for model_type in SUPPORTED_TYPES:
        section = data.get(model_type) or {}
        adapter_path = section.get("adapter_path")
        adapter_path = str(adapter_path) if adapter_path else None
        out[model_type] = {
            "adapter_path": adapter_path,
            "deployed": adapter_path is not None,
            "run_id": _infer_run_id(model_type, adapter_path) if adapter_path else None,
        }
    return out


def deploy_run(model_type: str, run_id: str) -> Dict[str, Any]:
    """The actual deploy action. Computes the real adapter path the SAME
    way benchmark_service.py already does (adapter_dir()) — not a second,
    separate guess that could drift out of sync with it."""
    if model_type not in SUPPORTED_TYPES:
        raise ValueError(f"Unknown model_type: {model_type!r} — expected one of {SUPPORTED_TYPES}")

    resolved = adapter_dir(model_type, run_id)
    if not resolved.is_dir() or not any(resolved.iterdir()):
        raise FileNotFoundError(
            f"No adapter found at {resolved} — this run may not have a "
            f"saved adapter yet, or run_id is wrong."
        )

    # FIXED (OI-49, 2026-08-20): the earlier half of OI-46's fix (§7.19) —
    # that fix checks architecture at load time; this checks it at DEPLOY
    # time instead, so a mismatch is refused immediately rather than
    # silently written to inference_config.yaml. Scoped to "tts" only —
    # STT/LLM have no multi-architecture ambiguity today.
    #
    # UPDATED (2026-08-20, same day): originally hardcoded to refuse
    # anything not literally "chatterbox" — correct at the time (nothing
    # else was servable), but stale the moment SpeechT5Engine went
    # in-process (§5.6). Now checks against AVAILABLE_TARGET_MODULES["tts"]
    # — config_manager.py's own existing, authoritative list of known TTS
    # architectures — instead of a second, hardcoded copy of that same
    # fact drifting out of sync with it. Any architecture NOT in that
    # table still gets refused (a real, currently-unserveable one, or a
    # typo) — this isn't looser, it's the same "known architectures only"
    # rule, just reading from one real source of truth instead of a
    # duplicated string. Same "absent record = proceed, don't silently
    # refuse" rule as before: adapters saved before OI-46 existed —
    # including the real Kaggle Chatterbox adapter currently in use —
    # have no architecture.json and must still be deployable.
    if model_type == "tts":
        arch_file = resolved / "architecture.json"
        if arch_file.is_file():
            import json
            with open(arch_file, encoding="utf-8") as f:
                recorded_arch = json.load(f).get("architecture")
            known_architectures = list(AVAILABLE_TARGET_MODULES.get("tts", {}).keys())
            if recorded_arch not in known_architectures:
                raise RuntimeError(
                    f"Refusing to deploy run {run_id!r} — its own recorded "
                    f"architecture is {recorded_arch!r}, which isn't a TTS "
                    f"architecture this framework currently knows how to serve "
                    f"({known_architectures}). Deploying it would silently break "
                    f"TTS (OI-46/OI-49). Check the run's own architecture.json, "
                    f"or deploy a different run."
                )

    data = _load_raw()
    if model_type not in data or data[model_type] is None:
        data[model_type] = {}
    data[model_type]["adapter_path"] = str(resolved.resolve())
    _save_raw(data)

    return {
        "model_type": model_type,
        "run_id": run_id,
        "adapter_path": str(resolved.resolve()),
        "note": (
            "Restart backend/app.py to pick this up"
            if model_type in ("stt", "llm")
            else "Restart tts_service/app.py to pick this up"
        ),
    }