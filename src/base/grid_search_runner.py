"""
src/base/grid_search_runner.py — Phase 2.1 (Grid Search)

Ce module NE remplace RIEN de Phase 3. Il séquence des lancements NORMAUX de
TrainingRunner, un par cellule de la grille, à travers EXACTEMENT le même
chemin qu'un lancement manuel (set_active_runner() -> runner.start() ->
attendre la fin -> cellule suivante). Aucune modification de TrainingRunner
au-delà du paramètre sweep_id déjà ajouté (voir training_runner.py).

Pourquoi un thread par sweep plutôt que par cellule (mirrors TrainingRunner
lui-même, §10 P3 item 1): daemon=True, ne bloque jamais l'event loop FastAPI,
et le GTX 1050 (3 Go, §2) ne tolère de toute façon qu'UN SEUL modèle en VRAM
à la fois — le séquencement strict N=1-à-la-fois n'est pas une limitation
temporaire de ce module, c'est une contrainte matérielle non négociable (§2.1).

Lignée: chaque cellule reçoit un training_run_id FRAIS (même minting que
app.py's start_training(), bug #9) et partage le MÊME source_gold_dir — donc
la garantie "N lancements contre un dataset, zéro collision" prouvée pour les
runs manuels (§7.2) s'applique ici automatiquement, sans rien de nouveau à
vérifier de ce côté-là.
"""

from __future__ import annotations

import copy
import itertools
import threading
import time
import traceback
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.base.training_runner import (
    TrainingRunner,
    get_active_runner,
    set_active_runner,
)

STATUS_IDLE = "idle"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_STOPPED = "stopped"
STATUS_ERROR = "error"

# Statuts terminaux d'UNE cellule (TrainingRunner.status) après lesquels
# l'orchestrateur passe à la suivante sans y retoucher.
CELL_TERMINAL = {"completed", "stopped", "error"}

MAX_CELLS = 60  # garde-fou dur — voir _validate_cell_count()


# ---------------------------------------------------------------------------
# Expansion de la grille — fonction pure, testable sans thread ni GPU
# ---------------------------------------------------------------------------

def _set_dotted(target: dict, dotted_key: str, value: Any) -> None:
    """'peft.lora_r' -> target['peft']['lora_r'] = value. Crée les niveaux
    intermédiaires manquants (setdefault), cohérent avec la forme
    model:/peft:/training: que ConfigManager attend déjà en overrides."""
    parts = dotted_key.split(".")
    cur = target
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def expand_grid(base_overrides: Dict[str, Any], grid_axes: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Produit cartésien de grid_axes (ex: {"peft.lora_r": [8,16], "training.learning_rate": [1e-4, 5e-5]})
    appliqué sur une COPIE PROFONDE de base_overrides par cellule.

    Ordre déterministe (itertools.product — le dernier axe varie le plus
    vite), donc la même requête redonne toujours la même séquence de
    training_run_id dans le même ordre, utile pour le debug/reproductibilité.

    Axe absent/vide -> traité comme "pas de sweep sur cet axe": le champ
    garde simplement la valeur déjà présente dans base_overrides (le
    formulaire single-run sert de valeur par défaut pour tout axe non balayé
    explicitement — c'est le frontend qui construit grid_axes ainsi, cette
    fonction n'a pas besoin de le savoir).
    """
    if not grid_axes:
        return [copy.deepcopy(base_overrides)]

    keys = list(grid_axes.keys())
    value_lists = [grid_axes[k] for k in keys]

    cells: List[Dict[str, Any]] = []
    for combo in itertools.product(*value_lists):
        cell = copy.deepcopy(base_overrides)
        for key, value in zip(keys, combo):
            _set_dotted(cell, key, value)
        cells.append(cell)
    return cells


def _mint_training_run_id(model_type: str, custom_name: str = None, cell_index: int = None) -> str:
    """Même forme EXACTE que app.py's start_training() (bug #9) — délibérément
    dupliqué plutôt qu'importé depuis app.py, pour ne pas faire dépendre
    src/base/ (importé par app.py) de app.py (dépendance circulaire).
    NEW: Support custom name and cell index for grid search."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    short_uuid = uuid.uuid4().hex[:6]
    
    if custom_name and custom_name.strip():
        if cell_index is not None:
            return f"{custom_name.strip()}_cell{cell_index}_train_{timestamp}_{short_uuid}"
        else:
            return f"{custom_name.strip()}_train_{timestamp}_{short_uuid}"
    else:
        return f"{model_type}_train_{timestamp}_{short_uuid}"


def _mint_sweep_id(model_type: str, custom_name: str = None) -> str:
    """Generate sweep ID, optionally using custom name."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    short_uuid = uuid.uuid4().hex[:6]
    
    if custom_name and custom_name.strip():
        return f"{custom_name.strip()}_sweep_{timestamp}_{short_uuid}"
    else:
        return f"sweep_{model_type}_{timestamp}_{short_uuid}"


# ---------------------------------------------------------------------------
# Orchestrateur
# ---------------------------------------------------------------------------

class GridSearchRunner:
    """
    Une instance = un sweep. Cycle de vie volontairement symétrique à
    TrainingRunner (§10 P3): thread daemon, stop_event, status machine,
    status_dict() pour le polling. PAS de queue.Queue/SSE ici — voir
    "Pourquoi pas de flux SSE dédié" plus bas.

    IMPORTANT — ce que save_snapshot()/ConfigManager font ou ne font pas:
    vérifié directement contre config_manager.py réel (pas deviné): chaque
    ConfigManager() est instancié FRAIS par cellule, jamais réutilisé.
    self.base_config n'est JAMAIS muté (_deep_merge fait un deepcopy AVANT
    tout merge), donc aucun état ne fuit d'une cellule à la suivante, et le
    dict yaml partagé chargé une fois au démarrage d'app.py (_CONFIG_MAP)
    n'est jamais touché non plus. Sûr à boucler dessus N fois. Le seul risque
    latent trouvé (pas lié au bootage en boucle en soi): apply_preset() fait
    merged_peft[key] = value où `value` peut être LA LISTE MODULE-LEVEL d'un
    preset (_LLM_FULL_TARGETS) plutôt qu'une copie — rien aujourd'hui ne mute
    cette liste en place, donc ce n'est pas un bug actif, mais si un jour du
    code fait `merged["peft"]["target_modules"].append(...)`, ça corromprait
    le preset pour TOUTE requête future tant que le process tourne. Non
    corrigé ici (rien ne le déclenche via lora_r/learning_rate), signalé pour
    mémoire.
    """

    def __init__(
        self,
        model_type: str,
        dataset_run_id: str,
        source_gold_dir: str,
        environment: str,
        preset: Optional[str],
        base_overrides: Dict[str, Any],
        grid_axes: Dict[str, List[Any]],
        config_map: Dict[str, Any],
        custom_name: Optional[str] = None,  # NEW: custom training run name
    ):
        self.sweep_id = _mint_sweep_id(model_type, custom_name)
        self.model_type = model_type
        self.dataset_run_id = dataset_run_id
        self.source_gold_dir = source_gold_dir
        self.environment = environment
        self.preset = preset
        self.grid_axes = grid_axes
        self._config_map = config_map  # référence au yaml chargé par app.py — jamais mutée (voir merged())
        self.custom_name = custom_name  # NEW: store for cell ID generation

        self.cells = expand_grid(base_overrides, grid_axes)
        self.total = len(self.cells)

        self.status = STATUS_IDLE
        self.error: Optional[str] = None
        self.stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()

        self.current_index = -1
        self.current_training_run_id: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        # Un résumé léger par cellule terminée — PAS les métriques complètes
        # (Benchmarking les lit depuis training_result.json, pas d'ici).
        self.cell_results: List[Dict[str, Any]] = []

    # -- API publique ---------------------------------------------------

    def start(self) -> "GridSearchRunner":
        if self.is_running():
            raise RuntimeError("Ce sweep est déjà en cours.")
        self.started_at = time.time()
        self.status = STATUS_RUNNING
        self._thread = threading.Thread(
            target=self._run, name=f"gridsearch-{self.sweep_id}", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Arrête la cellule EN COURS proprement (comme /training/stop) PUIS
        annule toutes les cellules restantes — n'attend PAS la fin ici, c'est
        _run() qui observe stop_event et se termine à son prochain point de
        contrôle. Différent de "Stop Training" (bouton existant, §10 P3): ce
        dernier arrête aussi la cellule en cours mais SANS positionner ce
        stop_event, donc le sweep enchaîne sur la cellule suivante — voir
        _run() plus bas. Les deux comportements sont intentionnels, pas un
        oubli l'un de l'autre."""
        self.stop_event.set()
        active = get_active_runner(self.model_type)
        if active is not None and active.run_id == self.current_training_run_id and active.is_running():
            active.stop()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "sweep_id": self.sweep_id,
                "model_type": self.model_type,
                "dataset_run_id": self.dataset_run_id,
                "status": self.status,
                "error": self.error,
                "total": self.total,
                "current_index": self.current_index,
                "current_training_run_id": self.current_training_run_id,
                "completed": len(self.cell_results),
                "cell_results": list(self.cell_results),
                "grid_axes": self.grid_axes,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
            }

    # -- Thread -----------------------------------------------------------

    def _run(self) -> None:
        # Import paresseux — même raison que resolve_trainer_class() dans
        # training_runner.py: ne pas payer/risquer l'import de peft/torch au
        # chargement du module si ce fichier est importé sans jamais lancer
        # de sweep (ex: tests unitaires sur expand_grid() seul).
        from src.base.config_manager import ConfigManager

        try:
            for i, cell_overrides in enumerate(self.cells):
                if self.stop_event.is_set():
                    self.status = STATUS_STOPPED
                    return

                with self._lock:
                    self.current_index = i

                training_run_id = _mint_training_run_id(self.model_type, self.custom_name, i)
                with self._lock:
                    self.current_training_run_id = training_run_id

                # --- Validation + snapshot (identique à start_training(), une
                # instance FRAÎCHE de ConfigManager par cellule — voir docstring
                # de la classe pour pourquoi c'est prouvé sûr en boucle) ---
                try:
                    manager = ConfigManager(self.model_type, self._config_map, cell_overrides)
                    manager.apply_environment(self.environment)
                    if self.preset:
                        manager.apply_preset(self.preset)
                    manager.build_lora_config()
                    manager.build_quantization_config()
                    merged_config = manager.merged()
                    manager.save_snapshot(training_run_id)
                except Exception as exc:
                    # Une combinaison invalide (ex: rank incompatible avec un
                    # target_module) ne doit pas perdre tout le reste du sweep —
                    # enregistrée, on continue avec la cellule suivante.
                    # Design choice à reconsidérer si tu préfères fail-fast.
                    self.cell_results.append({
                        "index": i, "training_run_id": training_run_id,
                        "status": "config_error", "error": str(exc),
                    })
                    continue

                runner = TrainingRunner(
                    model_type=self.model_type,
                    run_id=training_run_id,
                    config=merged_config,
                    source_gold_dir=self.source_gold_dir,
                    sweep_id=self.sweep_id,
                )
                set_active_runner(self.model_type, runner)
                try:
                    runner.start()
                except Exception as exc:
                    set_active_runner(self.model_type, None)
                    self.cell_results.append({
                        "index": i, "training_run_id": training_run_id,
                        "status": "launch_error", "error": str(exc),
                    })
                    continue

                # Bloque jusqu'à la fin de CETTE cellule avant la suivante —
                # remplit le même rôle que le stop_event de TrainingRunner:
                # un seul modèle en VRAM à la fois (§2.1, non négociable ici).
                while runner.is_running():
                    time.sleep(1)

                self.cell_results.append({
                    "index": i, "training_run_id": training_run_id, "status": runner.status,
                })

                # REMOVED (2026-08-18): this used to carry its own
                # del/gc.collect()/empty_cache() here, added while chasing a
                # real OOM (SpeechT5 Grid Search: 3 cells fine, cell 4+
                # OOM'd every time). Confirmed via real measurements that
                # fix had zero effect — the actual leak was
                # accelerate.state.AcceleratorState/PartialState being
                # real process-wide singletons never reset between
                # sequential Trainer constructions, holding a live
                # reference to each cell's model long after this file's own
                # `runner` went out of scope. The real fix now lives in
                # TrainingRunner._release_gpu() (called from its own
                # finally:, already runs after every cell here) — see that
                # method's docstring for the full mechanism. Confirmed
                # clean with real numbers: allocated memory identical
                # (0.017 GB) after all 4 cells of the sweep that used to
                # fail at cell 4 every time. Nothing to duplicate here.

                if self.stop_event.is_set():
                    self.status = STATUS_STOPPED
                    return

            self.status = STATUS_COMPLETED

        except BaseException as exc:  # noqa: BLE001 — même posture que TrainingRunner._run()
            self.error = f"{type(exc).__name__}: {exc}"
            print(
                f"\n{'=' * 70}\n❌ GRID SEARCH CRASHED — {self.model_type}/{self.sweep_id}\n"
                f"{'=' * 70}\n{traceback.format_exc()}{'=' * 70}\n",
                flush=True,
            )
            self.status = STATUS_ERROR
        finally:
            self.finished_at = time.time()


# ---------------------------------------------------------------------------
# Singleton module-level — même forme que _ACTIVE_RUNNER dans training_runner.py
# ---------------------------------------------------------------------------
#
# GLOBAL, pas par model_type — exactement comme _ACTIVE_RUNNER: un seul GPU,
# donc au plus UN sweep ET UN training normal en vie à la fois, tous types
# confondus. Voir app.py: start_training() ET grid_search_start() vérifient
# TOUS LES DEUX ce singleton avant de démarrer quoi que ce soit — c'est ce qui
# empêche la fenêtre de course décrite dans app_grid_search_routes.py.

# CHANGED (OI-11 fix): was "au plus UN sweep ET UN training normal en vie à
# la fois, TOUS TYPES CONFONDUS" — a Grid Search sweep for ANY model_type
# blocked a single run for ANY OTHER model_type too, not just the same one.
# Now delegates to the SAME shared registry training_runner.py's
# get_active_runner()/set_active_runner() use — an LLM sweep and an LLM
# single run still correctly block each other (they compete for the same
# GPU), but an LLM sweep and an STT single run no longer do.

from src.base import active_work_registry


def get_active_sweep(model_type: str) -> Optional[GridSearchRunner]:
    return active_work_registry.get_active("sweep", model_type)


def set_active_sweep(model_type: str, sweep: Optional[GridSearchRunner]) -> Optional[GridSearchRunner]:
    return active_work_registry.set_active("sweep", model_type, sweep)


def sweep_is_active(model_type: str) -> bool:
    """True si un sweep existe ET n'a pas fini son thread — utilisé par
    app.py pour rejeter un lancement normal concurrent POUR CE model_type
    (voir la fenêtre de course documentée dans app_grid_search_routes.py —
    toujours réelle pour le même model_type, plus pour des types différents)."""
    sweep = get_active_sweep(model_type)
    return active_work_registry.is_running(sweep)


def validate_cell_count(total: int) -> Optional[str]:
    """Retourne un message d'erreur si total est hors bornes, sinon None.
    Fonction séparée (pas juste un if inline dans la route) pour rester
    testable seule, et parce que 0/1 ont des messages différents de >MAX_CELLS."""
    if total < 1:
        return "La grille est vide — donne au moins une valeur à au moins un axe."
    if total > MAX_CELLS:
        return (
            f"{total} combinaisons demandées — {MAX_CELLS} maximum. "
            f"Au-delà, un sweep séquentiel sur un seul GPU prend trop longtemps "
            f"pour être un vrai smoke test (§12)."
        )
    return None