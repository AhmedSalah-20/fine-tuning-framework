"""
src/base/benchmark_service.py — Phase 4 (Benchmarking & Performance Analysis)

Lecture SEULE. Ce module ne charge aucun modèle, ne touche pas au GPU, ne lance
rien: il scanne le disque, parse ce que Phase 2 et Phase 3 ont déjà écrit, et
calcule des métriques dérivées. Donc il tourne sans problème sur la GTX 1050
pendant qu'un training est en cours.

Où vivent les artefacts (CLAUDE.md §5 — vérifié contre training_runner.py):

    outputs/gold/{model_type}/{run_id}/
        train/  val/                  <- dataset Gold (Phase 1)
        lora_config.json              <- snapshot ConfigManager (Phase 2)
        training_result.json          <- écrit par TrainingRunner._write_result_file (Phase 3)
        metrics_history.jsonl         <- NOUVEAU Phase 4 (patch training_runner.py)

    outputs/adapters/{model_type}/{run_id}/
        adapter_model.safetensors, adapter_config.json, ...

⚠️ Les métriques sont dans gold/, PAS dans adapters/. adapters/ ne contient que
des poids. On joint les deux par run_id.

INVARIANT DUR (CLAUDE.md §10 Phase 4) — implémenté dans validate_run():
un run à 0 step ne doit JAMAIS entrer dans une comparaison. Motivation réelle:
l'ancien tts_trainer no-op produisait un training_result.json "completed" en 2s
avec zéro step. Ici, chaque rejet porte un code + un message affiché dans l'UI —
skipper en silence, c'est le même bug avec un autre manteau.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constantes (mêmes racines que training_runner.py — volontairement dupliquées
# ici plutôt qu'importées, pour que ce module reste lisible seul et n'ait aucune
# dépendance vers le runner, qui lui importe transformers)
# ---------------------------------------------------------------------------

GOLD_ROOT = Path("outputs") / "gold"
ADAPTER_ROOT = Path("outputs") / "adapters"

RESULT_FILE = "training_result.json"
SNAPSHOT_FILE = "lora_config.json"
HISTORY_FILE = "metrics_history.jsonl"

SUPPORTED_TYPES = ("llm", "stt", "tts")

# --- Seuils de l'invariant. Tunables ici, pas éparpillés dans le code. -------
MIN_STEPS = 1                    # < 1 step  => le training n'a pas eu lieu
MIN_DURATION_S = 5.0             # < 5s      => signature d'un train() no-op
REQUIRE_EVAL = True              # CLAUDE.md §10 P4: "absent final_eval" = rejet dur
REQUIRE_ADAPTER_DIR = True       # pas de poids sur disque => rien à benchmarker

# Statuts terminaux écrits par TrainingRunner
STATUS_COMPLETED = "completed"
STATUS_STOPPED = "stopped"
STATUS_ERROR = "error"

# Codes de rejet -> libellé affiché dans l'UI
REJECTION_LABELS = {
    "missing_result": "Aucun training_result.json — run jamais entraîné",
    "corrupt_result": "training_result.json illisible ou corrompu",
    "zero_steps": "0 step effectué — l'entraînement n'a pas eu lieu",
    "implausible_duration": "Durée invraisemblable (< {min}s) pour un vrai training",
    "no_eval": "Aucune évaluation enregistrée — rien à comparer",
    "no_adapter": "Répertoire d'adapter absent ou vide",
    "run_errored": "Run terminé en erreur",
}

# Warnings: le run reste comparable, mais on le signale.
WARNING_LABELS = {
    "run_stopped": "Run arrêté manuellement — pas un run complet",
    "no_history": "Pas de courbe enregistrée (run antérieur à Phase 4)",
    "no_snapshot": "Pas de lora_config.json — hyperparamètres inconnus",
    "no_vram": "Pic VRAM non mesuré (run antérieur à Phase 4)",
    "no_params": "Compte de paramètres non mesuré (run antérieur à Phase 4)",
}


# ---------------------------------------------------------------------------
# I/O défensif — tout fichier sur disque est considéré potentiellement corrompu
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Tuple[Optional[dict], Optional[str]]:
    """Retourne (data, error). Ne lève jamais."""
    if not path.exists():
        return None, "missing"
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, "not_an_object"
        return data, None
    except json.JSONDecodeError as exc:
        return None, f"json_error: {exc.msg} (line {exc.lineno})"
    except OSError as exc:
        return None, f"io_error: {exc}"


def _read_jsonl(path: Path) -> List[dict]:
    """
    JSONL et pas JSON: le fichier est écrit ligne par ligne pendant le run, donc
    un crash / OOM laisse quand même un historique partiel exploitable. Une
    ligne tronquée en fin de fichier est ignorée, pas fatale.
    """
    if not path.exists():
        return []
    frames: List[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue          # ligne tronquée (crash pendant l'écriture)
                if isinstance(obj, dict):
                    frames.append(obj)
    except OSError:
        return frames
    return frames


def _dig(obj: Any, *path: str, default=None):
    """Accès imbriqué tolérant: _dig(d, 'final_train', 'raw', 'train_loss')."""
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _first(obj: Any, paths: Iterable[Tuple[str, ...]], default=None):
    """Premier chemin qui existe. Sert pour lora_config.json, dont on ne
    contrôle pas finement la forme (ConfigManager.save_snapshot)."""
    for p in paths:
        val = _dig(obj, *p)
        if val is not None:
            return val
    return default


def _num(value: Any) -> Optional[float]:
    """float() sûr. bool exclu (bool est un int en Python)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _round(value: Optional[float], nd: int = 4) -> Optional[float]:
    return None if value is None else round(value, nd)


# ---------------------------------------------------------------------------
# Résolution des chemins
# ---------------------------------------------------------------------------

def gold_dir(model_type: str, run_id: str) -> Path:
    return GOLD_ROOT / model_type / run_id


def adapter_dir(model_type: str, run_id: str) -> Path:
    """
    ⚠️ On NE fait PAS confiance à result["adapter_dir"]. Sur Windows, le runner
    y écrit `str(Path(...))`, ce qui donne "outputs\\adapters\\stt\\<run_id>" —
    des backslashes. Relu sous Linux (Kaggle), Path() en ferait UN SEUL nom de
    fichier littéral. On recalcule donc le chemin depuis la convention §5.
    """
    return ADAPTER_ROOT / model_type / run_id


def _adapter_present(model_type: str, run_id: str) -> bool:
    d = adapter_dir(model_type, run_id)
    if not d.is_dir():
        return False
    try:
        return any(d.iterdir())
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Historique -> séries exploitables
# ---------------------------------------------------------------------------

def _series_from_history(history: List[dict]) -> Dict[str, List[Dict[str, float]]]:
    """
    metrics_history.jsonl contient des frames SSE bruts:
        {"seq":.., "event":"log"|"eval"|"gpu"|"params", "ts":.., "data":{...}}

    On en sort des séries {métrique: [{x: step, y: valeur}, ...]}.
    """
    series: Dict[str, List[Dict[str, float]]] = {
        "train_loss": [], "learning_rate": [], "grad_norm": [],
        "eval_loss": [], "eval_wer": [], "eval_cer": [],
    }

    for frame in history:
        event = frame.get("event")
        data = frame.get("data")
        if not isinstance(data, dict):
            continue
        step = _num(data.get("step"))
        if step is None:
            continue

        if event == "log":
            for src, dst in (("loss", "train_loss"),
                             ("learning_rate", "learning_rate"),
                             ("grad_norm", "grad_norm")):
                v = _num(data.get(src))
                if v is not None:
                    series[dst].append({"x": step, "y": v})

        elif event == "eval":
            for key in ("eval_loss", "eval_wer", "eval_cer"):
                v = _num(data.get(key))
                if v is not None:
                    series[key].append({"x": step, "y": v})

    return {k: v for k, v in series.items() if v}


def _peak_vram_from_history(history: List[dict]) -> Optional[float]:
    """Repli pour les runs Phase 3: pas de peak_vram_mb dans le result, mais des
    snapshots `gpu` dans l'historique -> on prend le max de reserved_mb."""
    peak = None
    for frame in history:
        if frame.get("event") != "gpu":
            continue
        v = _num(_dig(frame, "data", "reserved_mb"))
        if v is not None and (peak is None or v > peak):
            peak = v
    return peak


def _params_from_history(history: List[dict]) -> Dict[str, Optional[float]]:
    for frame in history:
        if frame.get("event") != "params":
            continue
        d = frame.get("data") or {}
        return {
            "trainable_params": _num(d.get("trainable_params")),
            "all_params": _num(d.get("all_params")),
            "trainable_pct": _num(d.get("trainable_pct")),
        }
    return {"trainable_params": None, "all_params": None, "trainable_pct": None}


def _best(points: List[Dict[str, float]], lower_is_better: bool = True) -> Optional[Dict[str, float]]:
    if not points:
        return None
    return min(points, key=lambda p: p["y"]) if lower_is_better else max(points, key=lambda p: p["y"])


# ---------------------------------------------------------------------------
# Chargement d'un run
# ---------------------------------------------------------------------------

def load_run(model_type: str, run_id: str) -> Dict[str, Any]:
    """
    Charge tout ce qui existe pour un run. Ne lève pas sur fichier manquant:
    l'absence est une information, elle remonte dans `validity`.
    """
    g = gold_dir(model_type, run_id)
    result, result_err = _read_json(g / RESULT_FILE)
    snapshot, _snapshot_err = _read_json(g / SNAPSHOT_FILE)
    history = _read_jsonl(g / HISTORY_FILE)

    detail: Dict[str, Any] = {
        "run_id": run_id,
        "model_type": model_type,
        "gold_dir": g.as_posix(),
        "adapter_dir": adapter_dir(model_type, run_id).as_posix(),
        "result": result,
        "result_error": result_err,
        "snapshot": snapshot,
        "history_frames": len(history),
        "series": _series_from_history(history),
        "_history": history,
    }
    detail["validity"] = validate_run(detail)
    detail["metrics"] = derive_metrics(detail)
    detail["hyperparams"] = extract_hyperparams(detail)
    return detail


# ---------------------------------------------------------------------------
# INVARIANT DUR — CLAUDE.md §10 Phase 4
# ---------------------------------------------------------------------------

def validate_run(detail: Dict[str, Any]) -> Dict[str, Any]:
    """
    Retourne {eligible, reasons[], warnings[]}.

    Choix de conception à connaître:

    1. `metrics_history.jsonl` absent = WARNING, pas rejet. Ce fichier n'existe
       que depuis Phase 4; tous les runs Phase 3 (dont stt_20260727_200456_872e6c)
       en sont dépourvus. Les rejeter reviendrait à jeter les seuls vrais runs du
       projet. L'invariant porte sur "est-ce que le training a EU LIEU", et
       52 steps + train_runtime=623s le prouvent. Conséquence: ces runs sont
       comparables dans le TABLEAU mais absents des COURBES.

    2. `status == "stopped"` = WARNING + badge distinct, pas rejet. CLAUDE.md
       autorise explicitement cette branche ("or at minimum label them
       distinctly"). Un run stoppé à 40/52 steps reste une donnée honnête tant
       qu'il est étiqueté comme tel.

    3. `status == "error"` = REJET dur. Les métriques y sont partielles par
       construction.
    """
    reasons: List[str] = []
    warnings: List[str] = []

    result = detail.get("result")
    if result is None:
        code = "corrupt_result" if detail.get("result_error") not in (None, "missing") else "missing_result"
        return {"eligible": False, "reasons": [code], "warnings": [],
                "reason_labels": [REJECTION_LABELS[code]], "warning_labels": []}

    status = str(result.get("status") or "").lower()

    # --- 1. steps: LE garde-fou -------------------------------------------
    steps = _num(_dig(result, "final_train", "step")) or 0.0
    if steps < MIN_STEPS:
        reasons.append("zero_steps")

    # --- 2. durée invraisemblable (signature du train() no-op) -------------
    duration = _num(result.get("duration_s"))
    if duration is None or duration < MIN_DURATION_S:
        reasons.append("implausible_duration")

    # --- 3. évaluation présente -------------------------------------------
    final_eval = result.get("final_eval")
    has_eval = isinstance(final_eval, dict) and any(
        _num(final_eval.get(k)) is not None for k in ("eval_loss", "eval_wer", "eval_cer")
    )
    if REQUIRE_EVAL and not has_eval:
        reasons.append("no_eval")

    # --- 4. statut ---------------------------------------------------------
    if status == STATUS_ERROR:
        reasons.append("run_errored")
    elif status == STATUS_STOPPED:
        warnings.append("run_stopped")

    # --- 5. adapter sur disque --------------------------------------------
    if REQUIRE_ADAPTER_DIR and not _adapter_present(detail["model_type"], detail["run_id"]):
        reasons.append("no_adapter")

    # --- warnings non bloquants -------------------------------------------
    if not detail.get("series"):
        warnings.append("no_history")
    if detail.get("snapshot") is None:
        warnings.append("no_snapshot")

    return {
        "eligible": not reasons,
        "reasons": reasons,
        "warnings": warnings,
        "reason_labels": [
            REJECTION_LABELS[c].format(min=MIN_DURATION_S) for c in reasons
        ],
        "warning_labels": [WARNING_LABELS[c] for c in warnings if c in WARNING_LABELS],
    }


# ---------------------------------------------------------------------------
# Métriques dérivées
# ---------------------------------------------------------------------------

def _perplexity(eval_loss: Optional[float]) -> Optional[float]:
    """
    exp(loss). Garde-fou: une loss élevée (modèle non entraîné, mismatch de
    tokenizer) fait exploser exp() -> OverflowError, et un inf sérialisé en JSON
    donne `Infinity`, que JSON.parse() côté navigateur refuse.
    """
    if eval_loss is None or eval_loss > 40:
        return None
    try:
        return math.exp(eval_loss)
    except (OverflowError, ValueError):
        return None


def derive_metrics(detail: Dict[str, Any]) -> Dict[str, Any]:
    """
    Métriques comparables, normalisées. Toutes peuvent être None: le frontend
    affiche "—" et ne calcule pas de diff dessus.
    """
    result = detail.get("result") or {}
    series = detail.get("series") or {}
    history = detail.get("_history") or []
    model_type = detail.get("model_type")

    ft = result.get("final_train") or {}
    fe = result.get("final_eval") or {}
    raw_train = ft.get("raw") or {}

    steps = _num(ft.get("step"))
    max_steps = _num(ft.get("max_steps"))
    epochs = _num(ft.get("epoch"))
    duration_s = _num(result.get("duration_s"))
    train_runtime = _num(raw_train.get("train_runtime"))

    # ⚠️ PIÈGE DE PARSING (vérifié sur un vrai training_result.json):
    # `final_train` = self.last_log, et le DERNIER on_log d'un run HF est le
    # résumé de fin (train_runtime / train_loss / total_flos), pas un log de
    # step. Ce résumé ne contient PAS la clé "loss" -> final_train.loss est
    # absent, et final_train.raw.train_loss est la loss MOYENNE du run, pas la
    # dernière. La dernière loss de step n'existe que dans l'historique.
    mean_train_loss = _num(raw_train.get("train_loss"))
    last_step_loss = series.get("train_loss", [{}])[-1].get("y") if series.get("train_loss") else None
    if last_step_loss is None:
        last_step_loss = _num(ft.get("loss"))

    steps_per_sec = _num(raw_train.get("train_steps_per_second"))
    if steps_per_sec is None and steps and train_runtime:
        steps_per_sec = steps / train_runtime

    final_eval_loss = _num(fe.get("eval_loss"))
    final_eval_wer = _num(fe.get("eval_wer"))
    final_eval_cer = _num(fe.get("eval_cer"))

    best_eval_loss_pt = _best(series.get("eval_loss", []))
    best_eval_wer_pt = _best(series.get("eval_wer", []))
    best_eval_loss = best_eval_loss_pt["y"] if best_eval_loss_pt else final_eval_loss
    best_eval_wer = best_eval_wer_pt["y"] if best_eval_wer_pt else final_eval_wer

    # VRAM: champ direct (Phase 4) sinon max des snapshots gpu (Phase 3)
    peak_vram_mb = _num(result.get("peak_vram_mb")) or _peak_vram_from_history(history)

    params = {
        "trainable_params": _num(_dig(result, "params", "trainable_params")),
        "all_params": _num(_dig(result, "params", "all_params")),
        "trainable_pct": _num(_dig(result, "params", "trainable_pct")),
    }
    if params["trainable_params"] is None:
        params = _params_from_history(history)

    metrics: Dict[str, Any] = {
        "steps": steps,
        "max_steps": max_steps,
        "epochs": _round(epochs, 3),
        "duration_s": _round(duration_s, 2),
        "train_runtime_s": _round(train_runtime, 2),
        # duration - train_runtime = chargement du modèle + sauvegarde adapter.
        # Utile: c'est le surcoût fixe, il domine les runs courts.
        "overhead_s": _round(duration_s - train_runtime, 2) if (duration_s and train_runtime) else None,
        "steps_per_sec": _round(steps_per_sec, 4),
        "samples_per_sec": _round(_num(raw_train.get("train_samples_per_second")), 4),
        "total_flos": _num(raw_train.get("total_flos")),
        "mean_train_loss": _round(mean_train_loss),
        "last_train_loss": _round(_num(last_step_loss)),
        "final_eval_loss": _round(final_eval_loss),
        "best_eval_loss": _round(best_eval_loss),
        "peak_vram_mb": _round(peak_vram_mb, 1),
        **params,
    }

    # -- spécifique modalité ------------------------------------------------
    if model_type == "stt":
        metrics.update({
            "final_eval_wer": _round(final_eval_wer),
            "best_eval_wer": _round(best_eval_wer),
            "final_eval_wer_pct": _round(final_eval_wer * 100, 2) if final_eval_wer is not None else None,
            "best_eval_wer_pct": _round(best_eval_wer * 100, 2) if best_eval_wer is not None else None,
            "final_eval_cer": _round(final_eval_cer),
        })
    elif model_type == "llm":
        # ⚠️ La perplexité n'est comparable qu'entre runs partageant le MÊME
        # tokenizer et le même max_seq_length. Deux modèles de base différents
        # => deux échelles différentes. Le frontend affiche cet avertissement.
        metrics.update({
            "perplexity": _round(_perplexity(final_eval_loss), 3),
            "best_perplexity": _round(_perplexity(best_eval_loss), 3),
        })

    return metrics


def extract_hyperparams(detail: Dict[str, Any]) -> Dict[str, Any]:
    """
    Lit lora_config.json (snapshot ConfigManager, Phase 2).

    ⚠️ Hypothèse assumée: on ne connaît de sa forme que ce que app.py en lit
    déjà (`model.model_id`, `environment`). Donc chaque clé est cherchée sur
    plusieurs chemins plausibles via _first(), et vaut None si introuvable —
    jamais de KeyError. À resserrer une fois config_manager.py relu.
    """
    snap = detail.get("snapshot") or {}

    lora_r = _first(snap, [("peft", "lora_r"), ("peft", "r"), ("lora", "r"), ("lora_r",)])
    lora_alpha = _first(snap, [("peft", "lora_alpha"), ("lora", "alpha"), ("lora_alpha",)])
    lora_dropout = _first(snap, [("peft", "lora_dropout"), ("lora", "dropout"), ("lora_dropout",)])
    targets = _first(snap, [("peft", "target_modules"), ("lora", "target_modules"), ("target_modules",)])
    use_4bit = _first(snap, [("peft", "use_4bit"), ("quantization", "use_4bit"), ("use_4bit",)])

    lr = _first(snap, [("training", "learning_rate"), ("learning_rate",)])
    bs = _first(snap, [("training", "per_device_train_batch_size"), ("per_device_train_batch_size",)])
    ga = _first(snap, [("training", "gradient_accumulation_steps"), ("gradient_accumulation_steps",)])
    epochs = _first(snap, [("training", "num_train_epochs"), ("num_train_epochs",)])

    bs_n, ga_n = _num(bs), _num(ga)

    return {
        "model_id": _first(snap, [("model", "model_id"), ("model", "name"), ("model_id",)]),
        "environment": _first(snap, [("environment",), ("meta", "environment")]),
        "preset": _first(snap, [("preset",), ("meta", "preset")]),
        "lora_r": _num(lora_r),
        "lora_alpha": _num(lora_alpha),
        "lora_dropout": _num(lora_dropout),
        "target_modules": targets if isinstance(targets, list) else None,
        "use_4bit": bool(use_4bit) if use_4bit is not None else None,
        "learning_rate": _num(lr),
        "per_device_train_batch_size": bs_n,
        "gradient_accumulation_steps": ga_n,
        "effective_batch_size": bs_n * ga_n if (bs_n and ga_n) else None,
        "num_train_epochs": _num(epochs),
    }


# ---------------------------------------------------------------------------
# Découverte
# ---------------------------------------------------------------------------

def discover_runs(model_type: str, include_ineligible: bool = True) -> List[Dict[str, Any]]:
    """
    Scan de outputs/gold/{model_type}/. Même approche que
    /api/training/runs/{model_type}: c'est un listing de répertoires, pas une
    requête — il n'y a pas de base de runs. Tri: plus récent d'abord.
    """
    root = GOLD_ROOT / model_type
    if not root.is_dir():
        return []

    try:
        run_dirs = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return []

    # Un run sans training_result.json n'a jamais été entraîné (Gold seul) —
    # on ne l'affiche même pas comme "rejeté", ce serait du bruit.
    run_dirs = [p for p in run_dirs if (p / RESULT_FILE).exists()]
    run_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    out: List[Dict[str, Any]] = []
    for d in run_dirs:
        detail = load_run(model_type, d.name)
        if not include_ineligible and not detail["validity"]["eligible"]:
            continue
        result = detail.get("result") or {}
        out.append({
            "run_id": d.name,
            "model_type": model_type,
            "status": result.get("status"),
            "finished_at": result.get("finished_at"),
            "eligible": detail["validity"]["eligible"],
            "reasons": detail["validity"]["reasons"],
            "reason_labels": detail["validity"]["reason_labels"],
            "warnings": detail["validity"]["warnings"],
            "warning_labels": detail["validity"]["warning_labels"],
            "has_history": bool(detail.get("series")),
            "hyperparams": detail["hyperparams"],
            "metrics": detail["metrics"],
        })
    return out


# ---------------------------------------------------------------------------
# Colonnes par modalité — le frontend ne code AUCUN fait métier en dur
# ---------------------------------------------------------------------------

_SHARED_COLUMNS = [
    {"key": "steps", "label": "Steps", "unit": "", "direction": "none", "group": "run", "decimals": 0},
    {"key": "epochs", "label": "Epochs", "unit": "", "direction": "none", "group": "run", "decimals": 2},
    {"key": "mean_train_loss", "label": "Train loss (mean)", "unit": "", "direction": "lower", "group": "quality", "decimals": 4},
    {"key": "best_eval_loss", "label": "Best eval loss", "unit": "", "direction": "lower", "group": "quality", "decimals": 4},
    {"key": "final_eval_loss", "label": "Final eval loss", "unit": "", "direction": "lower", "group": "quality", "decimals": 4},
    {"key": "steps_per_sec", "label": "Steps/sec", "unit": "", "direction": "higher", "group": "speed", "decimals": 3},
    {"key": "train_runtime_s", "label": "Train runtime", "unit": "s", "direction": "lower", "group": "speed", "decimals": 0},
    {"key": "peak_vram_mb", "label": "Peak VRAM", "unit": "MB", "direction": "lower", "group": "cost", "decimals": 0},
    {"key": "trainable_pct", "label": "Trainable", "unit": "%", "direction": "none", "group": "cost", "decimals": 4},
]

_MODALITY_COLUMNS = {
    "stt": [
        {"key": "best_eval_wer_pct", "label": "Best WER", "unit": "%", "direction": "lower", "group": "quality", "decimals": 2},
        {"key": "final_eval_wer_pct", "label": "Final WER", "unit": "%", "direction": "lower", "group": "quality", "decimals": 2},
    ],
    "llm": [
        {"key": "best_perplexity", "label": "Best PPL", "unit": "", "direction": "lower", "group": "quality", "decimals": 2},
        {"key": "perplexity", "label": "Final PPL", "unit": "", "direction": "lower", "group": "quality", "decimals": 2},
    ],
    "tts": [],
}

_HYPERPARAM_COLUMNS = [
    {"key": "lora_r", "label": "r", "unit": "", "direction": "none", "group": "config", "decimals": 0},
    {"key": "lora_alpha", "label": "α", "unit": "", "direction": "none", "group": "config", "decimals": 0},
    {"key": "learning_rate", "label": "LR", "unit": "", "direction": "none", "group": "config", "decimals": 6},
    {"key": "effective_batch_size", "label": "Batch (eff.)", "unit": "", "direction": "none", "group": "config", "decimals": 0},
]

PRIMARY_METRIC = {
    "stt": {"key": "best_eval_wer_pct", "label": "Best WER", "unit": "%", "direction": "lower"},
    "llm": {"key": "best_perplexity", "label": "Best perplexity", "unit": "", "direction": "lower"},
    "tts": {"key": None, "label": "Non disponible (Phase 5)", "unit": "", "direction": "lower"},
}

# Séries traçables, par modalité. Chaque entrée = un graphe overlay.
CHART_SERIES = {
    "stt": [
        {"key": "train_loss", "label": "Training loss", "y_label": "loss"},
        {"key": "eval_loss", "label": "Eval loss", "y_label": "eval_loss"},
        {"key": "eval_wer", "label": "WER", "y_label": "wer (ratio)"},
    ],
    "llm": [
        {"key": "train_loss", "label": "Training loss", "y_label": "loss"},
        {"key": "eval_loss", "label": "Eval loss", "y_label": "eval_loss"},
    ],
    "tts": [],
}


def columns_for(model_type: str) -> List[Dict[str, Any]]:
    cols = list(_HYPERPARAM_COLUMNS)
    cols += _MODALITY_COLUMNS.get(model_type, [])
    cols += _SHARED_COLUMNS
    return cols


# ---------------------------------------------------------------------------
# Comparaison
# ---------------------------------------------------------------------------

def compare_runs(model_type: str, run_ids: List[str]) -> Dict[str, Any]:
    """
    Construit le payload complet du tableau + des courbes.

    `best` mappe chaque colonne -> run_id gagnant. Calculé ICI et pas dans le
    navigateur, pour la même raison que LORA_PRESETS est servi par le backend
    (§6): le sens d'une métrique (WER plus bas = mieux, steps/sec plus haut =
    mieux) est un fait métier, il ne doit pas être dupliqué en JS.
    """
    columns = columns_for(model_type)
    rows: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    series_by_metric: Dict[str, List[Dict[str, Any]]] = {}

    for run_id in run_ids:
        detail = load_run(model_type, run_id)
        validity = detail["validity"]

        if not validity["eligible"]:
            # INVARIANT: on ne compare pas, MAIS on dit pourquoi.
            rejected.append({
                "run_id": run_id,
                "reasons": validity["reasons"],
                "reason_labels": validity["reason_labels"],
                "status": (detail.get("result") or {}).get("status"),
            })
            continue

        merged = {**detail["hyperparams"], **detail["metrics"]}
        rows.append({
            "run_id": run_id,
            "status": (detail.get("result") or {}).get("status"),
            "model_id": detail["hyperparams"].get("model_id"),
            "environment": detail["hyperparams"].get("environment"),
            "preset": detail["hyperparams"].get("preset"),
            "warnings": validity["warnings"],
            "warning_labels": validity["warning_labels"],
            "has_history": bool(detail.get("series")),
            "values": {c["key"]: merged.get(c["key"]) for c in columns},
        })

        for metric_key, points in (detail.get("series") or {}).items():
            series_by_metric.setdefault(metric_key, []).append({
                "run_id": run_id,
                "label": _short_label(run_id, detail["hyperparams"]),
                "points": points,
            })

    best = _compute_best(columns, rows)

    return {
        "model_type": model_type,
        "primary_metric": PRIMARY_METRIC.get(model_type, PRIMARY_METRIC["stt"]),
        "columns": columns,
        "rows": rows,
        "best": best,
        "series": series_by_metric,
        "chart_series": CHART_SERIES.get(model_type, []),
        "rejected": rejected,
        "compared": len(rows),
        "notes": _comparison_notes(model_type, rows),
    }


def _short_label(run_id: str, hp: Dict[str, Any]) -> str:
    """Légende de courbe lisible: 'r=8 lr=1e-4 · …f30c63' plutôt qu'un run_id
    de 30 caractères, illisible dans une légende Chart.js."""
    bits = []
    if hp.get("lora_r") is not None:
        bits.append(f"r={int(hp['lora_r'])}")
    if hp.get("learning_rate") is not None:
        bits.append(f"lr={hp['learning_rate']:g}")
    if hp.get("effective_batch_size"):
        bits.append(f"bs={int(hp['effective_batch_size'])}")
    tail = run_id[-6:]
    return (" ".join(bits) + f" · {tail}") if bits else run_id


def _compute_best(columns: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, str]:
    best: Dict[str, str] = {}
    if len(rows) < 2:
        return best   # surligner un "meilleur" sur une seule ligne n'a pas de sens
    for col in columns:
        direction = col.get("direction")
        if direction not in ("lower", "higher"):
            continue
        candidates = [(r["run_id"], r["values"].get(col["key"])) for r in rows]
        candidates = [(rid, v) for rid, v in candidates if isinstance(v, (int, float))]
        if len(candidates) < 2:
            continue
        winner = min(candidates, key=lambda t: t[1]) if direction == "lower" \
            else max(candidates, key=lambda t: t[1])
        best[col["key"]] = winner[0]
    return best


def _comparison_notes(model_type: str, rows: List[Dict[str, Any]]) -> List[str]:
    """Avertissements de comparabilité — affichés au-dessus du tableau."""
    notes: List[str] = []
    models = {r.get("model_id") for r in rows if r.get("model_id")}
    if len(models) > 1:
        notes.append(
            "Ces runs n'utilisent pas le même modèle de base — les valeurs de loss "
            "ne sont pas directement comparables entre eux."
        )
        if model_type == "llm":
            notes.append(
                "La perplexité dépend du tokenizer: elle n'est comparable qu'entre "
                "runs partageant le même modèle de base."
            )
    if any(not r.get("has_history") for r in rows):
        notes.append(
            "Certains runs n'ont pas de courbe enregistrée (antérieurs à Phase 4). "
            "Ils apparaissent dans le tableau mais pas dans les graphiques."
        )
    if any("run_stopped" in (r.get("warnings") or []) for r in rows):
        notes.append("Un run arrêté manuellement est inclus — ce n'est pas un run complet.")
    return notes


# ---------------------------------------------------------------------------
# Export CSV
# ---------------------------------------------------------------------------

def comparison_to_csv(comparison: Dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    columns = comparison["columns"]
    writer.writerow(["run_id", "status", "model_id", "environment"] + [c["label"] for c in columns])
    for row in comparison["rows"]:
        writer.writerow(
            [row["run_id"], row.get("status"), row.get("model_id"), row.get("environment")]
            + [row["values"].get(c["key"]) for c in columns]
        )
    if comparison.get("rejected"):
        writer.writerow([])
        writer.writerow(["-- runs rejetés --"])
        for rej in comparison["rejected"]:
            writer.writerow([rej["run_id"], "; ".join(rej["reason_labels"])])
    return buf.getvalue()