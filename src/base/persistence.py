"""
src/base/persistence.py

Persistance du Gold layer (§4.5 de CLAUDE.md).

Avant, les 3 routes /api/pipeline/*/process traitaient le dataset jusqu'au Gold
layer mais ne sauvegardaient rien — kif tsalli el request, kolla 7aja tetfaseh.
Bark 3 samples il preview kanou yetba3thou lel frontend. Phase 2/3 (LoRA config +
training) 3andhom besoin d'un artifact persisté 3la disque bech ynajmou
load_from_disk() 3lih mba3d, mahich re-run tout le pipeline mel jdid.
"""
import os
import uuid
from datetime import datetime


def save_gold_dataset(pipeline_type: str, gold_splits: dict, output_root: str = "outputs/gold") -> dict:
    """
    Sauvegarde les splits Gold (train/val) sur disque via Dataset.save_to_disk().

    gold_splits: dict kima {"train": Dataset, "val": Dataset} — splits fihom None
    yetsaltou (ex: TTS/LLM 3andhom ken train/val, mafihomch test fel gold).

    Retourne: {"run_id": str, "paths": {"train": "...", "val": "..."}}
    Ken save_to_disk() fail (permissions, disque plein...), traba3 exception —
    l'appelant (app.py) houwa elli ye5tar ken yban erreur wela ykhalliha warning.
    """
    run_id = f"{pipeline_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = os.path.join(output_root, pipeline_type, run_id)
    os.makedirs(run_dir, exist_ok=True)

    paths = {}
    for split_name, dataset in gold_splits.items():
        if dataset is None:
            continue
        split_path = os.path.join(run_dir, split_name)
        dataset.save_to_disk(split_path)
        paths[split_name] = split_path

    return {"run_id": run_id, "output_dir": run_dir, "paths": paths}