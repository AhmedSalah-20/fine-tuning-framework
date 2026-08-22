"""
src/base/data_sources.py

Chargeur générique multi-source, partagé entre STT / LLM / TTS.

Ce code existait déjà, mais seulement à l'intérieur de STTPipeline.load().
LLMPipeline et TTSPipeline ignoraient complètement le champ "source" envoyé
par le frontend et traitaient toujours le "path" comme si c'était forcément
un repo id Hugging Face — voir CLAUDE.md §4.2.

Extrait ici pour que les 3 pipelines utilisent exactement la même logique.

JDID (session "make it bulletproof"): zid deux garde-fous partagés STT/TTS:
- resolve_audio_column(): l'audio column mel barcha datasets fiha ken sma el
  fichier ("0337.wav"), mahich chemin kmel — confirmé réel sur Elyadata/TunArTTS
  (HF) ET un risque identique pour n'importe quel CSV/JSONL local. Deux stratégies
  de résolution: snapshot HF complet (source huggingface), ou "audio_base_dir"
  fourni par l'utilisateur (sources locales).
- _validate_audio_folder_metadata(): la source "audio_folder" (HF audiofolder
  builder) a besoin d'un metadata.csv/.jsonl avec une colonne "file_name" — s'il
  manque ou est mal formé, l'ancien comportement laissait Silver tout filtrer
  silencieusement (aucun texte associé). Tawa erreur claire, immédiate.
"""
import os
import csv
import json
import glob
from datasets import load_dataset
from datasets import Audio as AudioFeature


def load_by_source(source: str, path: str, train_split: str = "train",
                    test_split: str = "test", streaming: bool = False,
                    max_samples: int = None) -> dict:
    """
    Charge un dataset selon sa source: huggingface / jsonl / csv / parquet / audio_folder.

    Retourne toujours {"train": Dataset, "test": Dataset|None}.
    Si le dataset chargé n'a pas de split "test", un split 10% est créé
    automatiquement (mahma kanet el source, kifkif).

    max_samples (Point "debug limit"): limite train/test à ce nombre de lignes,
    AVANT le split auto 10% — bech run rapide locale (§8) ma tzid tqasm/traite
    ken chwaya lignes, mahich tout le dataset. ATTENTION: pour source=huggingface
    non-streaming, load_dataset() télécharge déjà tout AVANT que max_samples
    n'agisse — combine avec streaming: true si tu veux vraiment éviter le
    téléchargement complet, mahich ken accélérer le traitement après.
    """
    if not path:
        raise ValueError("Dataset path manquant — vérifie le champ 'Path' dans l'UI.")

    if source == "huggingface":
        # Protection: ken user 7at URL kemla bl ghalet, nndhafouha
        if path.startswith("http"):
            path = path.replace("https://huggingface.co/datasets/", "").replace("http://huggingface.co/datasets/", "")

        train = load_dataset(path, split=train_split, streaming=streaming)
        try:
            test = load_dataset(path, split=test_split, streaming=streaming)
        except ValueError:
            test = None  # Famma datasets ma fihomch test

    elif source == "jsonl":
        ds = load_dataset("json", data_files=path)
        train, test = ds.get("train"), ds.get("test")
    elif source == "csv":
        ds = load_dataset("csv", data_files=path)
        train, test = ds.get("train"), ds.get("test")
    elif source == "parquet":
        ds = load_dataset("parquet", data_files=path)
        train, test = ds.get("train"), ds.get("test")
    elif source == "audio_folder":
        # JDID: valider AVANT d'appeler audiofolder — sinon un metadata.csv
        # manquant/mal formé produit un dataset audio-only sans aucun texte,
        # et Silver filtre tout silencieusement des heures plus tard.
        _validate_audio_folder_metadata(path)
        # HuggingFace yaqra dossier kemel mtaa audio w ykharej metadata
        ds = load_dataset("audiofolder", data_dir=path)
        train, test = ds.get("train"), ds.get("test")
    else:
        raise ValueError(
            f"Source '{source}' n'est pas supportée. "
            f"Valeurs possibles: huggingface, jsonl, csv, parquet, audio_folder."
        )

    if max_samples:
        train = _limit_samples(train, max_samples, streaming)
        if test is not None:
            test = _limit_samples(test, max_samples, streaming)

    # Protection: ken l'dataset fiha ken train (kima barcha fichiers CSV/JSON), na9smouha houni
    if test is None and hasattr(train, "train_test_split"):
        print("⚠️ No test split found in source. Creating an automatic 10% test split...")
        splits = train.train_test_split(test_size=0.1, seed=42)
        train, test = splits["train"], splits["test"]

    return {"train": train, "test": test}


def _limit_samples(dataset, max_samples: int, streaming: bool):
    """Point 'debug limit' (§6 roadmap item 5) — cap a dataset to max_samples rows."""
    if dataset is None:
        return dataset
    if streaming:
        return dataset.take(max_samples) if hasattr(dataset, "take") else dataset
    if hasattr(dataset, "select"):
        return dataset.select(range(min(max_samples, len(dataset))))
    return dataset


def _validate_audio_folder_metadata(path: str) -> None:
    """
    Point 2 — Local Metadata Guardrails.

    HF's "audiofolder" builder needs a metadata.csv or metadata.jsonl directly
    inside `path`, with at minimum a "file_name" column matching each audio
    file's filename. Without it (or with the wrong column name), audiofolder
    silently loads audio with NO transcript attached — Silver's "empty text"
    filter then quietly drops every single row, with no clear signal why.
    """
    metadata_csv = os.path.join(path, "metadata.csv")
    metadata_jsonl = os.path.join(path, "metadata.jsonl")

    if not os.path.isfile(metadata_csv) and not os.path.isfile(metadata_jsonl):
        audio_files = []
        for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg"):
            audio_files.extend(glob.glob(os.path.join(path, "**", ext), recursive=True))
        raise ValueError(
            f"No metadata.csv or metadata.jsonl found in '{path}'. Found {len(audio_files)} "
            f"audio file(s) but no labels file. HF's 'Local Audio Folder' source requires a "
            f"metadata.csv or metadata.jsonl directly in that folder, with at least a "
            f"'file_name' column matching each audio file's exact filename, plus your text "
            f"column (e.g. 'transcript'/'sentence'). Without it, every row will end up with "
            f"no transcript attached."
        )

    if os.path.isfile(metadata_csv):
        with open(metadata_csv, "r", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if "file_name" not in header:
            raise ValueError(
                f"'{metadata_csv}' is missing the required 'file_name' column. "
                f"Found columns: {header}. HF's audiofolder loader needs a 'file_name' "
                f"column whose values match each audio file's filename exactly "
                f"(e.g. '0001.wav')."
            )
    else:
        with open(metadata_jsonl, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        try:
            first_row = json.loads(first_line) if first_line else {}
        except json.JSONDecodeError:
            raise ValueError(f"'{metadata_jsonl}' is not valid JSONL — could not parse the first line.")
        if "file_name" not in first_row:
            raise ValueError(
                f"'{metadata_jsonl}' is missing the required 'file_name' key. "
                f"Found keys: {list(first_row.keys())}. HF's audiofolder loader needs a "
                f"'file_name' field whose value matches each audio file's filename exactly "
                f"(e.g. '0001.wav')."
            )


def resolve_audio_column(dataset, audio_col: str, source: str, path_or_repo: str, base_dir: str = None):
    """
    Point 1 — resolves an audio column when its values are bare filenames
    ("0337.wav") rather than real paths, bytes, or URLs. Two strategies:

    - source == "huggingface": download the full repo snapshot and index every
      audio file by filename (confirmed necessary for Elyadata/TunArTTS, whose
      metadata table and .wav files live in different parts of the same repo).
    - local sources (jsonl/csv/parquet) + `base_dir` configured: resolve each
      filename against that directory (tries a direct join first, then a
      recursive basename search).

    If the column already looks resolved (existing path, dict, URL) or there's
    nothing to resolve against, returns the dataset unchanged.
    """
    if len(dataset) == 0:
        return dataset

    # FIXED (2026-08-22) — real Kaggle crash: peeking at dataset[0][audio_col]
    # unconditionally triggers a full audio DECODE via whatever native backend
    # `datasets` has active for Audio-typed columns — torchcodec in recent
    # `datasets` versions, which needs an exact-matching FFmpeg/torch native
    # build. On a fresh Kaggle environment this raised a real, hard
    # RuntimeError ("Could not load libtorchcodec") before training ever got
    # anywhere near the model — the same class of "datasets audio decoding
    # backend fights the installed torch build" problem already solved for
    # Chatterbox's own pipeline (cast_column(..., Audio(decode=False)) +
    # librosa directly, §7.7 bug #8). If the column's own FEATURE TYPE is
    # already `Audio` (true for any well-formed HF audio dataset, including
    # linagora/linto-dataset-audio-ar-tn), it is by definition already
    # resolved — real audio data, not a bare filename needing path
    # resolution — so there's no need to decode a row just to confirm that.
    # Checking the schema instead of a row's value avoids the decode
    # entirely for the common case this function exists to skip past anyway.
    if isinstance(dataset.features.get(audio_col), AudioFeature):
        return dataset

    sample_val = dataset[0][audio_col]
    if not isinstance(sample_val, str) or os.path.exists(sample_val) or sample_val.startswith(("http://", "https://")):
        return dataset

    if source == "huggingface":
        return _resolve_via_hf_snapshot(dataset, audio_col, path_or_repo)
    elif base_dir:
        return _resolve_via_base_dir(dataset, audio_col, base_dir)
    else:
        print(
            f"⚠️ Audio column '{audio_col}' looks like bare filenames (e.g. '{sample_val}') "
            f"but no 'Audio Base Directory' is configured in Advanced Configuration — "
            f"paths will likely fail to resolve when decoded."
        )
        return dataset


def _resolve_via_hf_snapshot(dataset, audio_col: str, hub_repo_id: str):
    from huggingface_hub import snapshot_download
    print(f"📁 '{audio_col}' looks like bare filenames — downloading full repo snapshot to resolve real paths...")
    snapshot_dir = snapshot_download(repo_id=hub_repo_id, repo_type="dataset")
    filename_index = _build_filename_index(snapshot_dir)
    print(f"📁 Indexed {len(filename_index)} audio files from the snapshot")
    return _apply_filename_index(dataset, audio_col, filename_index)


def _resolve_via_base_dir(dataset, audio_col: str, base_dir: str):
    if not os.path.isdir(base_dir):
        raise ValueError(
            f"Audio Base Directory '{base_dir}' does not exist or is not a directory. "
            f"Set it to the local folder containing your audio files."
        )
    print(f"📁 '{audio_col}' looks like bare filenames — resolving against base directory: {base_dir}")
    filename_index = _build_filename_index(base_dir)
    print(f"📁 Indexed {len(filename_index)} audio files under {base_dir}")

    missing = {"count": 0}

    def _resolve(example):
        fname = example[audio_col]
        # 1. Direct join first — covers the case where the CSV already has a
        #    correct relative path (e.g. "clips/0337.wav") under base_dir.
        direct = os.path.join(base_dir, fname)
        if os.path.isfile(direct):
            example[audio_col] = direct
            return example
        # 2. Otherwise, search recursively by basename.
        resolved = filename_index.get(os.path.basename(fname))
        if resolved is None:
            missing["count"] += 1
            example[audio_col] = None  # ma tla9ach — Silver's has_audio/corrupted check yenehiha
        else:
            example[audio_col] = resolved
        return example

    result = dataset.map(_resolve)
    if missing["count"] > 0:
        print(f"⚠️ {missing['count']} audio filenames could not be resolved under {base_dir}")
    return result


def _build_filename_index(root_dir: str, extensions=(".wav", ".mp3", ".flac", ".ogg")) -> dict:
    index = {}
    for root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(extensions):
                index[fname] = os.path.join(root, fname)
    return index


def _apply_filename_index(dataset, audio_col: str, filename_index: dict):
    missing = {"count": 0}

    def _resolve(example):
        fname = example[audio_col]
        resolved = filename_index.get(fname)
        if resolved is None:
            missing["count"] += 1
            example[audio_col] = None
        else:
            example[audio_col] = resolved
        return example

    result = dataset.map(_resolve)
    if missing["count"] > 0:
        print(f"⚠️ {missing['count']} audio filenames could not be resolved in the snapshot")
    return result