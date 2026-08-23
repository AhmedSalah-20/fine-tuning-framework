"""
src/base/training_runner.py — Phase 3 (Active Training)

Moteur d'exécution: on fait tourner trainer.train() f thread séparé, w kol log
yetdafa3 fi queue thread-safe bech l'endpoint SSE yaqra menha sans ma yeb9a
yeblocki l'event loop mtaa FastAPI.

Flow (CLAUDE.md §10, Phase 3):

    TrainingRunner.start()
        └─ threading.Thread ─> trainer.load_model() ─> trainer.train(train_ds, eval_ds)
                                        │
                                        └─ TrainingProgressCallback.on_log / on_evaluate
                                                    └─ queue.Queue ─> GET /api/training/stream/{type}

Pourquoi un thread et pas un process (§10.1): PyTorch libère le GIL pendant
l'exécution des kernels CUDA, donc le thread d'entraînement n'affame pas la boucle
FastAPI comme le ferait une boucle Python CPU-bound.

Contrainte: UN SEUL run actif à la fois — module-level _ACTIVE_RUNNER, même forme
que le global `training_state` existant dans backend/app.py.
"""

from __future__ import annotations

import gc
import json
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from transformers import TrainerCallback

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

GOLD_ROOT = Path("outputs") / "gold"
ADAPTER_ROOT = Path("outputs") / "adapters"

STATUS_IDLE = "idle"
STATUS_LOADING = "loading_model"
STATUS_TRAINING = "training"
STATUS_SAVING = "saving"
STATUS_COMPLETED = "completed"
STATUS_STOPPED = "stopped"
STATUS_ERROR = "error"

TERMINAL_STATUSES = {STATUS_COMPLETED, STATUS_STOPPED, STATUS_ERROR}

# Queue bornée: si personne n'écoute (browser fermé), on jette les vieux frames
# plutôt que de bloquer le thread d'entraînement. Jamais de put() bloquant ici.
MAX_QUEUE = 2000
# Historique gardé en RAM pour qu'un client SSE qui se connecte en retard puisse
# rejouer ce qu'il a raté (utilisé au Step 3).
MAX_HISTORY = 1000

# --- NOUVEAU Phase 4 ---------------------------------------------------------
# L'historique ci-dessus vit uniquement en RAM et meurt avec le process. Le
# Benchmarking (Phase 4) a besoin des courbes APRÈS la fin du run, donc on
# écrit aussi sur disque, à côté de training_result.json.
HISTORY_FILE = "metrics_history.jsonl"

# JSONL et pas JSON: écrit ligne par ligne pendant le run -> un crash / OOM
# laisse quand même un historique partiel exploitable. On ne persiste que ce
# qui a une valeur analytique: `status`, `stopping`, `warning`, `end`... n'ont
# aucun intérêt une fois le run terminé, et training_result.json porte déjà
# le statut final.
PERSISTED_EVENTS = {"log", "eval", "gpu", "params", "dataset", "start", "error"}


# ---------------------------------------------------------------------------
# Résolution du trainer (import paresseux)
# ---------------------------------------------------------------------------

def resolve_trainer_class(model_type: str, architecture: str = None):
    """
    Import lazy — mouhim: `tts_trainer.py` importe la lib Coqui-TTS (§3), qui
    n'est pas forcément installée. Si on importait les trois trainers en haut du
    fichier, un ImportError Coqui ferait tomber TOUTE l'app au démarrage.
    Donc on n'importe que ce dont on a besoin, au moment où on en a besoin.

    JDID (§10 P5.0, 2026-08-04, pivot 2026-08-XX): pour mt == "tts" spécifiquement,
    `architecture` route vers un trainer PAR FAMILLE de modèle ("chatterbox" |
    "speecht5") au lieu d'un seul TTSTrainer générique — stratégie multi-
    architecture, voir CLAUDE.md §10 P5.0. MMS retiré du routing (licence
    CC BY-NC 4.0 — voir CLAUDE.md §10 P5.1, historique conservé). AUCUN
    changement pour llm/stt: `architecture` est simplement ignoré pour ces
    deux-là, donc rien de ce qui marchait avant ne peut casser.

    Si `architecture` est absent/inconnu pour tts, on retombe EXACTEMENT sur
    l'ancien comportement: le placeholder générique `TTSTrainer`, toujours
    fail-loud (§9). C'est délibéré — tant que la config n'envoie pas encore
    `model.architecture` (script.js pas encore mis à jour), aucun run TTS
    existant ne change de comportement.
    """
    mt = (model_type or "").lower().strip()
    if mt == "llm":
        from src.trainers.llm_trainer import LLMTrainer
        return LLMTrainer
    if mt == "stt":
        from src.trainers.stt_trainer import STTTrainer
        return STTTrainer
    if mt == "tts":
        arch = (architecture or "").lower().strip()
        if arch == "speecht5":
            from src.trainers.speecht5_trainer import SpeechT5Trainer
            return SpeechT5Trainer
        if arch == "chatterbox":
            from src.trainers.chatterbox_trainer import ChatterboxTrainer
            return ChatterboxTrainer
        # Pas d'architecture spécifiée, ou valeur inconnue -> comportement
        # IDENTIQUE à avant: le placeholder générique fail-loud.
        from src.trainers.tts_trainer import TTSTrainer
        return TTSTrainer
    raise ValueError(f"model_type inconnu: {model_type!r} (attendu: llm | stt | tts)")


# ---------------------------------------------------------------------------
# Callback: traduit les hooks HF Trainer en events JSON
# ---------------------------------------------------------------------------

class TrainingProgressCallback(TrainerCallback):
    """
    Branché sur Trainer / Seq2SeqTrainer / SFTTrainer via `callbacks=[...]`.

    on_log       -> tous les `logging_steps` : loss, learning_rate, epoch
    on_evaluate  -> tous les `eval_steps`    : eval_loss, wer, ...
    on_step_end  -> CHAQUE step : c'est ici qu'on teste le stop flag.
                    Plus réactif que on_log (qui ne tire que tous les N steps),
                    et c'est le hook où `control.should_training_stop = True`
                    est proprement respecté par la boucle HF (§10.4).
    """

    def __init__(self, push, stop_event: threading.Event, run_id: str, model_type: str):
        self.push = push                # callable(event: str, data: dict)
        self.stop_event = stop_event
        self.run_id = run_id
        self.model_type = model_type

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _progress(state) -> Dict[str, Any]:
        total = int(getattr(state, "max_steps", 0) or 0)
        step = int(getattr(state, "global_step", 0) or 0)
        return {
            "step": step,
            "max_steps": total,
            "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 4),
            "pct": round(100.0 * step / total, 2) if total else None,
        }

    @staticmethod
    def _numeric(d: Dict[str, Any]) -> Dict[str, float]:
        # bool est une sous-classe de int en Python -> on l'exclut explicitement
        return {k: float(v) for k, v in d.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}

    # -- hooks --------------------------------------------------------------

    def on_train_begin(self, args, state, control, **kwargs):
        self.push("start", {**self._progress(state), "message": "boucle d'entraînement démarrée"})
        # NOUVEAU Phase 4 — comptage des paramètres.
        # C'est LE bon point de capture: HF passe ici le modèle réellement
        # utilisé par la boucle. Le faire dans BaseTrainer.apply_lora() raterait
        # tous les runs LLM, puisque llm_trainer.py n'appelle pas apply_lora()
        # (SFTTrainer wrappe via peft_config=, §3 CLAUDE.md).
        self._push_param_counts(kwargs.get("model"))
        return control

    def _push_param_counts(self, model) -> None:
        if model is None:
            return
        try:
            trainable = total = 0
            for param in model.parameters():
                n = param.numel()
                # bitsandbytes stocke les poids 4-bit empaquetés dans un uint8:
                # numel() renvoie alors la MOITIÉ du vrai nombre de paramètres.
                # PEFT applique la même correction dans
                # print_trainable_parameters() — c'est ce qui donne les
                # 242,619,648 params de whisper-small dans CLAUDE.md §7.1.
                if param.__class__.__name__ == "Params4bit":
                    n = n * 2
                total += n
                if param.requires_grad:
                    trainable += n
            self.push("params", {
                "trainable_params": trainable,
                "all_params": total,
                "trainable_pct": round(100.0 * trainable / total, 4) if total else None,
            })
        except Exception:  # noqa: BLE001 — un comptage raté ne casse pas un run
            pass

    def on_step_end(self, args, state, control, **kwargs):
        if self.stop_event.is_set() and not control.should_training_stop:
            control.should_training_stop = True
            self.push("stopping", {**self._progress(state),
                                   "message": "stop demandé — arrêt à la fin du step courant"})
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = dict(logs or {})
        # Les métriques d'éval repassent aussi par on_log -> on évite le doublon,
        # on_evaluate les gère déjà avec un event dédié.
        if any(k.startswith("eval_") for k in logs):
            return control

        payload = self._progress(state)
        for key in ("loss", "learning_rate", "grad_norm"):
            if key in logs:
                payload[key] = float(logs[key])
        payload["raw"] = self._numeric(logs)
        self.push("log", payload)
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = dict(metrics or {})
        payload = self._progress(state)
        # eval_wer / eval_cer: pertinents pour STT (§10.5)
        for key in ("eval_loss", "eval_wer", "eval_cer", "eval_runtime"):
            if key in metrics:
                payload[key] = float(metrics[key])
        payload["raw"] = self._numeric(metrics)
        self.push("eval", payload)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        best = getattr(state, "best_metric", None)
        # REAL bug found 2026-08-23 (LLM full Kaggle run): when
        # load_best_model_at_end=True, HF reloads the best checkpoint's
        # weights in-place right here at train() end — but no on_evaluate()
        # fires again to report it, so _write_result_file()'s final_eval
        # (built from the LAST on_evaluate event) can silently report a
        # strictly worse, earlier checkpoint's number than what actually
        # got saved. state.best_metric is the authoritative value; args.
        # metric_for_best_model says which key it corresponds to (HF
        # prefixes with "eval_" internally if not already present — same
        # convention applied here so the label matches on_evaluate's own
        # keys, e.g. "eval_loss"/"eval_wer").
        metric_name = getattr(args, "metric_for_best_model", None)
        if metric_name and not metric_name.startswith("eval_"):
            metric_name = f"eval_{metric_name}"
        self.push("train_end", {
            **self._progress(state),
            "best_metric": float(best) if best is not None else None,
            "best_metric_name": metric_name,
        })
        return control


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class TrainingRunner:
    """
    Encapsule: instanciation du trainer + thread + queue + stop flag + statut.

    Cycle de vie:
        runner = TrainingRunner(
            "stt", training_run_id, merged_config,
            source_gold_dir=f"outputs/gold/stt/{dataset_run_id}",   # lecture: train/val
        )                                                            # écriture: outputs/gold/stt/{training_run_id}/
        runner.start()          # non bloquant
        runner.status_dict()    # état courant (pour /api/training/status)
        runner.stop()           # lève le flag; l'arrêt effectif se fait au step suivant

    `run_id` != `source_gold_dir`'s dataset (bug #9, §10). `run_id` identifie CE
    LANCEMENT de training — chaque appel doit recevoir un `run_id` frais, minté
    par l'appelant (app.py `start_training()`), jamais réutilisé d'un lancement
    à l'autre même contre le même dataset. `source_gold_dir` pointe vers le
    dataset Gold (un run de Data Pipeline) dont `train/`+`val/` sont lus —
    plusieurs lancements peuvent partager le même `source_gold_dir` sans se
    marcher dessus, puisqu'ils écrivent chacun sous leur propre `run_id`.
    """

    def __init__(
        self,
        model_type: str,
        run_id: str,
        config: Dict[str, Any],
        gold_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        source_gold_dir: Optional[str] = None,
        sweep_id: Optional[str] = None,
        trainer_cls=None,
    ):
        self.model_type = (model_type or "").lower().strip()
        self.run_id = str(run_id)
        self.config = config or {}

        # Convention §5: outputs/gold/{pipeline}/{run_id}/{train,val}
        self.gold_dir = Path(gold_dir) if gold_dir else GOLD_ROOT / self.model_type / self.run_id
        self.output_dir = Path(output_dir) if output_dir else ADAPTER_ROOT / self.model_type / self.run_id

        # --- BUG #9 FIX -------------------------------------------------------
        # `gold_dir` used to serve DOUBLE duty: source of train/val AND
        # destination for lora_config.json/training_result.json/metrics_history.jsonl.
        # That's exactly what caused the collision — every training launch against
        # the SAME dataset (e.g. sweeping lora_r) wrote into that dataset's own
        # directory and clobbered the previous launch's artifacts.
        #
        # Now: `run_id` identifies THIS TRAINING LAUNCH (fresh per call, minted by
        # app.py's start_training()). `source_gold_dir` identifies the DATASET
        # (a prior Data Pipeline run) train/val is read from. Falls back to
        # `self.gold_dir` when omitted, so any existing caller that doesn't pass
        # it (tests, a future CLI, etc.) keeps the old single-directory behaviour
        # unchanged — nothing breaks if a caller doesn't know about this split.
        self.source_gold_dir = Path(source_gold_dir) if source_gold_dir else self.gold_dir

        # --- Phase 2.1 (Grid Search) ---
        # None for a normal single launch (the overwhelming majority of runs).
        # Set by GridSearchRunner when this TrainingRunner is one cell of a
        # sweep — lets Benchmarking group N runs that share a sweep_id, the
        # same additive lineage pattern as source_run_id (bug #9): a field
        # that's None for every run today and populated only once the feature
        # writing it actually exists.
        self.sweep_id = sweep_id

        self._trainer_cls = trainer_cls

        # FIXED (OI-13): used to be one shared queue.Queue — a live tail read via
        # get_nowait() CONSUMES each frame, so with two SSE clients open on the
        # same run, each frame went to whichever one happened to poll first, never
        # both. Now each SSE connection gets its own queue via subscribe()/
        # unsubscribe(); _enqueue() fans every frame out to all of them. history/
        # replay() were already safe for multiple readers (they only ever read a
        # shared list under a lock) — only this live-tail path was single-reader.
        self._subscribers: List["queue.Queue"] = []
        self.stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # RLock et pas Lock: _set_status() appelle push() qui reprend le même lock.
        self._lock = threading.RLock()

        self.status = STATUS_IDLE
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.last_log: Dict[str, Any] = {}
        self.last_eval: Dict[str, Any] = {}
        self.last_train_end: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self.trainer = None
        self.seq = 0

        # --- NOUVEAU Phase 4 ---
        self.last_params: Dict[str, Any] = {}
        self.peak_vram_mb: Optional[float] = None
        self._history_path = self.gold_dir / HISTORY_FILE
        self._history_broken = False   # une écriture ratée désactive la suite

    # -- API publique -------------------------------------------------------

    def start(self) -> "TrainingRunner":
        if self.is_running():
            raise RuntimeError("Un entraînement est déjà en cours sur ce runner.")
        self.started_at = time.time()
        self.finished_at = None
        self.error = None
        self._set_status(STATUS_LOADING)
        # daemon=True: si tu tues uvicorn (Ctrl+C), le process ne reste pas
        # bloqué à attendre la fin d'un run de plusieurs heures.
        self._thread = threading.Thread(
            target=self._run,
            name=f"train-{self.model_type}-{self.run_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Any]:
        """Step 4: on lève juste le flag. Le callback fera should_training_stop."""
        self.stop_event.set()
        self.push("stop_requested", {"message": "stop reçu — en attente de la fin du step"})
        return self.status_dict()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status_dict(self) -> Dict[str, Any]:
        with self._lock:
            ref = self.finished_at or time.time()
            return {
                "run_id": self.run_id,
                "model_type": self.model_type,
                "status": self.status,
                "is_running": self.is_running(),
                "stop_requested": self.stop_event.is_set(),
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_s": round(ref - self.started_at, 2) if self.started_at else 0,
                "last_log": dict(self.last_log),
                "last_eval": dict(self.last_eval),
                "gold_dir": str(self.gold_dir),
                "output_dir": str(self.output_dir),
                "last_seq": self.seq,
            }

    def replay(self, after_seq: int = 0) -> List[Dict[str, Any]]:
        """Utilisé au Step 3 (SSE): rejouer ce qu'un client tardif a raté."""
        with self._lock:
            return [f for f in self.history if f["seq"] > after_seq]

    # -- Queue / events -----------------------------------------------------

    def subscribe(self) -> "queue.Queue":
        """One call per SSE connection (Step 3) — returns a fresh, private queue
        that will receive every frame pushed from this point on, independently
        of any other subscriber. Pair with unsubscribe() when the connection
        closes, or the list grows unbounded across reconnects."""
        q: "queue.Queue" = queue.Queue(maxsize=MAX_QUEUE)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: "queue.Queue") -> None:
        with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass  # already removed — a double-unsubscribe must stay a safe no-op

    def push(self, event: str, data: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.seq += 1
            frame = {
                "seq": self.seq,
                "event": event,
                "ts": round(time.time(), 3),
                "run_id": self.run_id,
                "model_type": self.model_type,
                "data": data,
            }
            self.history.append(frame)
            if len(self.history) > MAX_HISTORY:
                del self.history[: len(self.history) - MAX_HISTORY]
            if event == "log":
                self.last_log = data
            elif event == "eval":
                self.last_eval = data
            elif event == "train_end":
                self.last_train_end = data
            elif event == "params":          # <-- NOUVEAU Phase 4
                self.last_params = data
        self._enqueue(frame)
        self._persist_frame(frame)   # <-- NOUVEAU Phase 4
        return frame

    def _enqueue(self, frame) -> None:
        """
        Non bloquant, toujours. Fans the same frame out to every subscriber's
        own queue (OI-13) — each SSE connection gets a full, independent copy
        of the live stream instead of competing for items off one shared queue.
        Si une queue de subscriber est pleine (ce client-là est en retard / son
        onglet est fermé), on drop le frame le plus ancien DE CETTE queue-là
        uniquement — un abonné lent ne doit jamais affamer ou bloquer les autres.
        Un put() bloquant ici ferait geler l'entraînement dès qu'un seul
        navigateur est fermé — bug silencieux garanti.
        """
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            while True:
                try:
                    q.put_nowait(frame)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break

    # -- Persistance de l'historique (NOUVEAU Phase 4) ------------------------

    def _persist_frame(self, frame) -> None:
        """
        Append d'une ligne JSON par frame. Ouvre/ferme le fichier à chaque
        appel: avec logging_steps=1 sur un run de 52 steps ça fait ~60 opens,
        négligeable devant un forward/backward, et ça garantit qu'un kill -9
        ne perd rien (pas de buffer applicatif à vider).

        Silencieux par conception: si le disque est plein ou le répertoire
        illisible, on désactive la persistance et on continue à entraîner.
        Perdre une courbe ne doit jamais faire échouer un training.
        """
        if frame is None or self._history_broken:
            return
        if frame.get("event") not in PERSISTED_EVENTS:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(frame, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            self._history_broken = True

    def _reset_history_file(self) -> None:
        """
        Un run_id peut être relancé (même dossier Gold, nouvel entraînement).
        Sans troncature, les courbes du run précédent s'ajouteraient à celles
        du nouveau et le graphe de Benchmarking mélangerait les deux runs.
        """
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            self._history_path.write_text("", encoding="utf-8")
        except Exception:  # noqa: BLE001
            self._history_broken = True

    def _capture_peak_vram(self) -> None:
        """
        torch.cuda.max_memory_allocated() = pic depuis le dernier reset. À
        lire AVANT _release_gpu(), qui vide le cache. C'est la seule métrique
        de coût mémoire du framework: sur 3 Go de VRAM, c'est elle qui dit si
        une config passe sur la GTX 1050 ou si elle est réservée à Kaggle.
        """
        try:
            import torch
            if torch.cuda.is_available():
                self.peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        except Exception:  # noqa: BLE001
            pass

    def _set_status(self, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            self.status = status
            if error:
                self.error = error
        self.push("status", {"status": status, "error": error})

    # -- Thread -------------------------------------------------------------

    def _run(self) -> None:
        try:
            # --- NOUVEAU Phase 4 ---
            self._reset_history_file()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001
                pass

            # NEW (2026-08-19): Chatterbox structurally cannot be
            # instantiated in-process here — chatterbox-tts needs
            # torch>=2.6.0, this process has torch==2.5.1 loaded (confirmed
            # via a real ModuleNotFoundError/ImportError from
            # ChatterboxTrainer.load_model()'s own guard). Branches to a
            # subprocess in venv-chatterbox instead, BEFORE resolve_trainer_
            # class()/cls(self.config) below ever run — those two lines are
            # exactly what raised the ImportError, so Chatterbox must never
            # reach them. Every OTHER architecture (llm/stt/tts-speecht5)
            # falls through unchanged below this block, byte-for-byte the
            # same as before this fix.
            architecture = (self.config.get("model", {}).get("architecture") or "").lower().strip()
            if self.model_type == "tts" and architecture == "chatterbox":
                self._run_chatterbox_via_subprocess()
                return

            cls = self._trainer_cls or resolve_trainer_class(
                self.model_type,
                architecture=self.config.get("model", {}).get("architecture"),
            )
            self.trainer = cls(self.config)

            self._set_status(STATUS_LOADING)
            self.push("gpu", self._gpu_snapshot("avant load_model"))
            self.trainer.load_model()
            self.push("gpu", self._gpu_snapshot("après load_model"))

            train_ds, eval_ds = self._load_gold_datasets()

            # NEW (Phase 6, 2026-08-08): MLflow integration.
            # CHANGED (2026-08-10): the original version called
            # self._attach_callback(mlflow_cb), appending it to
            # self.trainer.callbacks alongside TrainingProgressCallback below.
            # That's wrong — HuggingFace's own Trainer expects EVERY item in
            # that list to implement the full TrainerCallback interface
            # (on_init_end, on_step_begin, etc.), not just this project's own
            # push(event, data) method. Confirmed by a real crash on all 10
            # trials of a live Optuna sweep: AttributeError: 'MLflowLogging
            # Callback' object has no attribute 'on_init_end', raised from
            # inside transformers' callback_handler before training could
            # even start. Fixed by wrapping self.push itself instead — MLflow
            # observes the exact same event stream TrainingProgressCallback
            # already funnels everything through below, without needing to
            # pretend to be a full HuggingFace-native callback. Must happen
            # BEFORE TrainingProgressCallback is constructed, since it
            # captures whatever self.push IS at that moment — wrapping after
            # would silently do nothing.
            try:
                import os
                tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
                from src.base.mlflow_callback import MLflowLoggingCallback
                mlflow_cb = MLflowLoggingCallback(
                    run_id=self.run_id,
                    model_type=self.model_type,
                    config=self.trainer.config if hasattr(self.trainer, "config") else {},
                    tracking_uri=tracking_uri,
                )
                _original_push = self.push

                def _push_with_mlflow(event, data, _orig=_original_push, _mlf=mlflow_cb):
                    result = _orig(event, data)
                    try:
                        _mlf.push(event, data)
                    except Exception:   # noqa: BLE001
                        pass  # MLflow is never allowed to break a real training run
                    return result

                self.push = _push_with_mlflow
            except Exception:   # noqa: BLE001
                pass  # MLflow is never allowed to break a real training run

            callback = TrainingProgressCallback(
                push=self.push,   # the wrapped version, if MLflow attached successfully above
                stop_event=self.stop_event,
                run_id=self.run_id,
                model_type=self.model_type,
            )
            self._attach_callback(callback)

            self._set_status(STATUS_TRAINING)
            self.trainer.train(train_ds, eval_ds)

            self._set_status(STATUS_SAVING)
            self._save_adapter()

            final = STATUS_STOPPED if self.stop_event.is_set() else STATUS_COMPLETED
            self._write_result_file(final)
            self._set_status(final)

        except BaseException as exc:  # noqa: BLE001 — on veut aussi attraper OOM/KeyboardInterrupt
            self.error = f"{type(exc).__name__}: {exc}"
            full_tb = traceback.format_exc()  # complet ici, pour le terminal — pas de limit=12

            # Le push("error", ...) plus bas envoyait déjà `traceback` au navigateur
            # depuis le Step 1 — mais rien ne l'affichait nulle part (ni ici côté
            # serveur, ni côté script.js). Autrement dit: la donnée existait déjà,
            # elle n'était juste jamais montrée. `flush=True` pour que ça sorte
            # immédiatement dans le terminal uvicorn, pas mis en buffer.
            print(
                f"\n{'=' * 70}\n"
                f"❌ TRAINING CRASHED — {self.model_type}/{self.run_id}\n"
                f"{'=' * 70}\n"
                f"{full_tb}"
                f"{'=' * 70}\n",
                flush=True,
            )

            self.push("gpu", self._gpu_snapshot("au moment du crash"))
            self.push("error", {
                "error": self.error,
                "traceback": traceback.format_exc(limit=12),
            })
            try:
                self._write_result_file(STATUS_ERROR)
            except Exception:
                pass
            self._set_status(STATUS_ERROR, error=self.error)

        finally:
            self.finished_at = time.time()
            self._release_gpu()
            self.push("end", {
                "status": self.status,
                "duration_s": round(self.finished_at - (self.started_at or self.finished_at), 2),
            })
            # Sentinelle: dit au générateur SSE (Step 3) qu'il peut fermer la connexion.
            self._enqueue(None)

    # -- Étapes internes ----------------------------------------------------

    def _load_gold_datasets(self) -> Tuple[Any, Optional[Any]]:
        from datasets import load_from_disk

        # BUG #9 FIX: lit depuis source_gold_dir (le dataset), pas gold_dir (les
        # artefacts DE CE training). Avant ce fix les deux étaient le même
        # chemin, donc ça marchait "par accident" — mais écrivait au même endroit
        # que ça lisait, d'où la collision entre lancements successifs.
        train_path = self.source_gold_dir / "train"
        val_path = self.source_gold_dir / "val"
        if not train_path.exists():
            raise FileNotFoundError(
                f"Gold train dataset introuvable: {train_path}. "
                "Lance d'abord le Data Pipeline pour ce run_id."
            )
        train_ds = load_from_disk(str(train_path))
        eval_ds = load_from_disk(str(val_path)) if val_path.exists() else None
        self.push("dataset", {
            "train_rows": len(train_ds),
            "eval_rows": len(eval_ds) if eval_ds is not None else 0,
            # CHANGÉ: c'est source_gold_dir qui a effectivement été lu — annoncer
            # gold_dir ici aurait été correct avant ce fix (même chemin), mais
            # serait redevenu trompeur maintenant que les deux divergent.
            "gold_dir": str(self.source_gold_dir),
        })
        return train_ds, eval_ds

    def _attach_callback(self, callback: TrainerCallback) -> None:
        """
        BaseTrainer.train(train_ds, eval_ds) n'a pas de paramètre `callbacks`
        (signature ABC, §3). Plutôt que de casser l'ABC, on dépose le callback sur
        l'instance; chaque trainer le relit avec getattr au moment de construire
        son SFTTrainer / Seq2SeqTrainer. Un seul one-liner par trainer, zéro
        changement de signature.
        """
        existing = getattr(self.trainer, "callbacks", None)
        if isinstance(existing, list):
            existing.append(callback)
        else:
            self.trainer.callbacks = [callback]

    def _save_adapter(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.trainer.save_model(str(self.output_dir))
            self.push("saved", {"output_dir": str(self.output_dir)})
        except Exception as exc:  # noqa: BLE001
            # Un échec de sauvegarde ne doit pas transformer un run réussi en erreur.
            self.push("warning", {"message": f"save_model a échoué: {type(exc).__name__}: {exc}"})

    def _write_result_file(self, final_status: str) -> None:
        """
        §10 Phase 3, item 5 — on écrit le résultat final À CÔTÉ de lora_config.json
        dans outputs/gold/{pipeline}/{run_id}/, pour que le Benchmarking (Phase 4)
        ait un seul run_id qui porte dataset + config + résultat.
        """
        try:
            self._capture_peak_vram()          # <-- NOUVEAU Phase 4, avant _release_gpu()
            self.gold_dir.mkdir(parents=True, exist_ok=True)
            final_eval = dict(self.last_eval)
            # Real fix, 2026-08-23: prefer HF's own authoritative reloaded-
            # best-checkpoint metric over the last mid-loop eval, when they
            # differ — see TrainingProgressCallback.on_train_end()'s own
            # comment for the full mechanism. Without this, a run whose
            # max_steps isn't a multiple of eval_steps can report a worse
            # number than the checkpoint actually saved to disk.
            best_metric = self.last_train_end.get("best_metric")
            best_metric_name = self.last_train_end.get("best_metric_name")
            if best_metric is not None and best_metric_name:
                final_eval[best_metric_name] = best_metric
                final_eval["corrected_from_final_train_end"] = True
            payload = {
                "run_id": self.run_id,
                "model_type": self.model_type,
                "status": final_status,
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": time.time(),
                "duration_s": round(time.time() - (self.started_at or time.time()), 2),
                "final_train": dict(self.last_log),
                "final_eval": final_eval,
                # CHANGÉ: as_posix() et pas str(). str(Path(...)) écrit des
                # antislashs sous Windows ("outputs\\adapters\\stt\\<run_id>").
                # Relu sous Linux (Kaggle), Path() en fait UN SEUL nom de
                # fichier littéral contenant des antislashs, pas un chemin à
                # 4 segments — le fichier devient introuvable et rien ne le
                # signale. as_posix() écrit toujours des "/", que Windows
                # accepte tout aussi bien.
                "adapter_dir": self.output_dir.as_posix(),
                # --- NOUVEAU Phase 4 ---
                "peak_vram_mb": self.peak_vram_mb,
                "params": dict(self.last_params),
                "history_file": HISTORY_FILE,
                # --- NOUVEAU bug #9 (lineage) ---
                # De quel dataset (Data Pipeline run) ce training a été lancé.
                # Sans ce champ, une fois plusieurs trainings accumulés sous des
                # run_id distincts, il n'y a plus aucun moyen de savoir lesquels
                # partagent le même Gold dataset — utile pour Benchmarking
                # (regrouper par dataset) et pour le débogage.
                "source_run_id": self.source_gold_dir.name,
                # --- NOUVEAU Phase 2.1 (Grid Search lineage) ---
                # None pour tout run avant cette fonctionnalité et pour tout
                # lancement normal (single) après — seulement non-None pour une
                # cellule lancée par GridSearchRunner. Aucun changement requis
                # côté benchmark_service.py: load_run() renvoie déjà le dict
                # JSON complet tel quel (même constat que source_run_id).
                "sweep_id": self.sweep_id,
            }
            (self.gold_dir / "training_result.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001
            self.push("warning", {"message": f"écriture training_result.json échouée: {exc}"})

    # -- GPU ----------------------------------------------------------------

    @staticmethod
    def _gpu_snapshot(label: str = "") -> Dict[str, Any]:
        info: Dict[str, Any] = {"label": label, "cuda": False}
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                info.update(
                    cuda=True,
                    device=torch.cuda.get_device_name(0),
                    allocated_mb=round(torch.cuda.memory_allocated() / 1024 ** 2, 1),
                    reserved_mb=round(torch.cuda.memory_reserved() / 1024 ** 2, 1),
                    free_mb=round(free / 1024 ** 2, 1),
                    total_mb=round(total / 1024 ** 2, 1),
                )
        except Exception:  # noqa: BLE001
            pass
        return info

    def _run_chatterbox_via_subprocess(self) -> None:
        """
        Chatterbox bridge — spawns venv-chatterbox's own python.exe running
        src/trainers/chatterbox_sweep.py --mode single, instead of importing
        ChatterboxTrainer in THIS process (confirmed impossible — see the
        call site in _run() for the real ImportError this replaces). Passes
        this run's REAL, already-resolved self.config through a temp JSON
        file — not chatterbox_sweep.py's own BASE_CONFIG defaults — so Grid
        Search/Optuna overrides actually reach real training, not just a
        single launch. Passes this run's REAL self.run_id too, so results
        land under the exact id the web UI and Benchmarking both already
        expect, not a second, disconnected id this script would otherwise
        mint on its own.

        Real, known limitation, not glossed over: this does NOT relay live
        per-step SSE progress the way the in-process path does —
        subprocess.Popen()'s stdout is read line-by-line as it arrives, but
        chatterbox_sweep.py's own prints aren't structured SSE events, so
        the UI will show "training" with no live loss curve until the
        subprocess actually finishes, then jump straight to a result. This
        wasn't a priority for now given every real local attempt so far has
        OOM'd within seconds of starting — real live-streaming would be
        separate, genuine work worth doing once a multi-minute Kaggle run
        actually makes that gap visible.
        """
        import json
        import os
        import subprocess
        import tempfile

        self._set_status(STATUS_LOADING)
        self.push("start", {
            "step": 0, "max_steps": None, "epoch": 0.0, "pct": 0.0,
            "message": "delegating to venv-chatterbox (subprocess) — see "
                       "the server's own console for live output in the meantime",
        })

        project_root = Path(__file__).resolve().parent.parent.parent

        venv_python = os.environ.get("CHATTERBOX_VENV_PYTHON")
        if not venv_python:
            candidate = project_root / "venv-chatterbox" / "Scripts" / "python.exe"
            if not candidate.exists():
                candidate = project_root / "venv-chatterbox" / "bin" / "python"
            venv_python = str(candidate)
        if not Path(venv_python).exists():
            raise RuntimeError(
                f"venv-chatterbox python not found at {venv_python!r}. Set the "
                f"CHATTERBOX_VENV_PYTHON environment variable to the real path, "
                f"or confirm venv-chatterbox exists at the project root."
            )

        if not self.source_gold_dir:
            raise RuntimeError("source_gold_dir not set — cannot determine which TTS Gold dataset to use.")
        dataset_run_id = self.source_gold_dir.name

        config_path = Path(tempfile.gettempdir()) / f"chatterbox_config_{self.run_id}.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f)

        cmd = [
            venv_python, "src/trainers/chatterbox_sweep.py",
            "--mode", "single",
            "--dataset-run-id", dataset_run_id,
            "--config-file", str(config_path),
            "--run-id", self.run_id,
        ]

        self._set_status(STATUS_TRAINING)
        # FIXED (2026-08-19, confirmed via a real UnicodeEncodeError): every
        # trainer's own BaseTrainer.__init__ prints an emoji ("✅ {name}
        # initialized") that has worked fine in every terminal all session —
        # this crashed specifically because piping a subprocess's stdout
        # (rather than a real console) can make Windows silently fall back
        # to cp1252 for the CHILD's own stdout encoding, and cp1252 has no
        # mapping for U+2705 at all. This is about how the child WRITES,
        # not how this process reads — encoding= below on Popen only
        # affects decoding on this side, so PYTHONIOENCODING has to be set
        # in the child's own environment instead. Scoped to just this
        # subprocess call, not a system-wide env change.
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        process = subprocess.Popen(
            cmd, cwd=str(project_root), env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        while process.poll() is None:
            if self.stop_event.is_set():
                process.terminate()
                self.push("stopping", {
                    "step": 0, "max_steps": None, "epoch": None, "pct": None,
                    "message": "stop requested — terminating the venv-chatterbox subprocess",
                })
                process.wait(timeout=10)
                break
            line = process.stdout.readline()
            if line:
                print(f"[chatterbox subprocess] {line.rstrip()}", flush=True)

        # Drain anything left after the loop exits (process finished or was terminated)
        for line in process.stdout:
            print(f"[chatterbox subprocess] {line.rstrip()}", flush=True)

        returncode = process.returncode

        # The subprocess's OWN run_one_trial() already wrote a real
        # training_result.json under this exact run_id (chatterbox_sweep.py)
        # — read it back rather than trusting returncode alone. A clean
        # process exit and "training actually succeeded" are two different
        # claims — this project already found and fixed exactly that gap
        # once before (the Optuna false-success bug, §7.9: a crashed trial
        # showing "done" because only thread-alive was checked, not real
        # success). Same discipline applied here.
        result_path = GOLD_ROOT / self.model_type / self.run_id / "training_result.json"
        if result_path.exists():
            with open(result_path, encoding="utf-8") as f:
                subprocess_result = json.load(f)
            real_status = subprocess_result.get("status", STATUS_ERROR)
        else:
            real_status = STATUS_ERROR
            subprocess_result = {
                "error_message": f"subprocess exited {returncode} with no "
                                  f"training_result.json written — see the "
                                  f"server console output above for the real cause."
            }

        if real_status == STATUS_COMPLETED:
            final_train = subprocess_result.get("final_train") or {}
            self.push("train_end", {
                "step": final_train.get("step"),
                "max_steps": final_train.get("max_steps"),
                "epoch": final_train.get("epoch"),
                "pct": 100.0,
                "best_metric": None,
            })
            self._set_status(STATUS_STOPPED if self.stop_event.is_set() else STATUS_COMPLETED)
        else:
            error_message = subprocess_result.get("error_message") or (
                f"venv-chatterbox subprocess failed (exit {returncode}) — "
                f"see the server console for the full real traceback."
            )
            self.push("error", {"message": error_message})
            self._set_status(STATUS_ERROR, error=error_message)

        self.push("end", {"status": self.status})

    def _release_gpu(self) -> None:
        """
        3 Go de VRAM (GTX 1050) = zéro marge. Le runner reste référencé au niveau
        module (_ACTIVE_RUNNER) même après la fin du run, pour que le frontend
        puisse encore lire son statut. Mais si on garde `self.trainer`, le modèle
        reste épinglé en VRAM et le run SUIVANT part direct en CUDA OOM.
        Donc: on lâche la référence, gc, puis empty_cache().

        FIXED (2026-08-18, confirmed via real, reproducible measurements —
        a consistent +~590MB per completed Grid Search cell, matching this
        model's own all_params count × 4 bytes almost exactly): the
        del/gc/empty_cache above was already correct but NOT sufficient by
        itself. accelerate.state.{PartialState,AcceleratorState,
        GradientState} are real, documented process-wide singletons
        (Borg/Monostate pattern — self.__dict__ = self._shared_state, a
        CLASS-level dict every instance shares, which survives
        independently of any individual Accelerator/Trainer instance being
        garbage collected). Every Seq2SeqTrainer/SFTTrainer construction
        creates a fresh Accelerator() internally, which populates this
        shared state — and nothing was ever clearing it between runs, so
        it kept holding a live reference to the previous run's model long
        after self.trainer = None dropped only THIS class's own reference.
        Confirmed directly against the real installed accelerate==0.32.1
        source (accelerate/state.py): all three classes expose their own
        _reset_state(), the same mechanism HF's own test suite uses
        between test cases — not invented here. Must run BEFORE
        gc.collect()/empty_cache() below, so whatever the singleton was
        holding actually becomes collectable in the same pass.
        """
        self.trainer = None
        try:
            from accelerate.state import AcceleratorState, GradientState
            AcceleratorState._reset_state(reset_partial_state=True)
            GradientState._reset_state()
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# CHANGED (OI-11 fix): was one module-level _ACTIVE_RUNNER, global regardless
# of model_type — an LLM run and an STT run blocked each other even though
# they'd never compete for the same GPU. Now a thin, model_type-aware
# wrapper around src/base/active_work_registry.py, shared with
# grid_search_runner.py's get_active_sweep()/set_active_sweep() (same
# underlying storage) — so a single LLM run and an LLM Grid Search sweep
# correctly still block each other (they really do compete), while an LLM
# run and an STT run no longer do.
#
# Every caller of get_active_runner()/set_active_runner() now needs to pass
# model_type — this is a real, deliberate signature change, not backward
# compatible. See app.py for the migrated call sites.
# ---------------------------------------------------------------------------

from src.base import active_work_registry


def get_active_runner(model_type: str) -> Optional[TrainingRunner]:
    return active_work_registry.get_active("runner", model_type)


def set_active_runner(model_type: str, runner: Optional[TrainingRunner]) -> Optional[TrainingRunner]:
    return active_work_registry.set_active("runner", model_type, runner)


def clear_active_runner(model_type: str) -> None:
    set_active_runner(model_type, None)