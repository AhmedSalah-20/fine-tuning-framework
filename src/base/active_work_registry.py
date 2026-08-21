# src/base/active_work_registry.py
#
# Fixes OI-11. Replaces three separate, independent singletons —
# training_runner.py's old _ACTIVE_RUNNER, grid_search_runner.py's old
# _ACTIVE_SWEEP, and app.py's _optuna_runner (added this session) — each of
# which tracked "is anything running" globally, with no notion of WHICH
# model_type. Confirmed real consequence: a single LLM training run blocked
# a single STT run, even though they'd never compete for the same GPU — and
# a single LLM run and an LLM Grid Search sweep didn't block each other at
# all, despite genuinely competing for the same resource, since they were
# two entirely separate variables that never checked each other.
#
# Keyed by (kind, model_type), not just model_type — a real correction made
# while building this: an early version keyed by model_type alone, which
# fixed cross-model_type blocking but broke a genuine existing property —
# _ACTIVE_SWEEP was deliberately SEPARATE from _ACTIVE_RUNNER so a sweep's
# own claim survives in the gap between one cell finishing and the next
# cell's TrainingRunner claiming the slot (see grid_search_runner.py's own
# comment on this exact race). Collapsing both into one slot per model_type
# would let a cell's claim silently overwrite the sweep's claim. Two kinds,
# both keyed by model_type, preserves both real properties at once:
#   ("runner", model_type) — the individual TrainingRunner executing right
#     now (a single launch, one Grid Search cell, or one Optuna trial)
#   ("sweep", model_type)  — the multi-step orchestrator itself (Grid
#     Search OR Optuna — both reuse this same "sweep" kind, since they're
#     the same shape of thing: something that survives across many
#     individual runner claims)
#
# training_runner.py's get_active_runner()/set_active_runner() and
# grid_search_runner.py's get_active_sweep()/set_active_sweep() become thin,
# model_type-aware wrappers around this — see those files for the
# migration. This module itself doesn't know or care whether what it's
# storing is a TrainingRunner, a GridSearchRunner, or an OptunaRunner.

import threading
from typing import Any, Dict, Optional, Tuple

_LOCK = threading.Lock()
_ACTIVE: Dict[Tuple[str, str], Any] = {}


def get_active(kind: str, model_type: str) -> Optional[Any]:
    """Whatever's currently claiming this (kind, model_type) slot — or
    None if free."""
    with _LOCK:
        return _ACTIVE.get((kind, model_type))


def set_active(kind: str, model_type: str, work: Optional[Any]) -> Optional[Any]:
    """Claims (or clears, if work is None) this (kind, model_type) slot.
    Unconditional — matches the exact behaviour every existing caller
    already has, which does its own check-then-set at the call site. Not
    switched to an atomic claim-if-free here — that's a separate, narrower
    race than the one this fixes, and changing it isn't part of what was
    asked for."""
    with _LOCK:
        key = (kind, model_type)
        if work is None:
            _ACTIVE.pop(key, None)
            return None
        _ACTIVE[key] = work
        return work


def is_running(work: Any) -> bool:
    """TrainingRunner and GridSearchRunner both already expose a real
    is_running() — confirmed identical underlying check in both
    (self._thread is not None and self._thread.is_alive()), verified by
    reading both directly, not assumed. Call it rather than duplicating
    that logic here. OptunaRunner has no such method, but has the same
    _thread attribute internally — same fallback its own callers in
    app.py already use externally."""
    if work is None:
        return False
    if hasattr(work, "is_running"):
        return work.is_running()
    thread = getattr(work, "_thread", None)
    return thread is not None and thread.is_alive()