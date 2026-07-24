from datasets import load_dataset
 
 
def load_by_source(source: str, path: str, train_split: str = "train",
                    test_split: str = "test", streaming: bool = False) -> dict:
    """
    Charge un dataset selon sa source: huggingface / jsonl / csv / parquet / audio_folder.
 
    Retourne toujours {"train": Dataset, "test": Dataset|None}.
    Si le dataset chargé n'a pas de split "test", un split 10% est créé
    automatiquement (mahma kanet el source, kifkif).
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
        # HuggingFace yaqra dossier kemel mtaa audio w ykharej metadata
        ds = load_dataset("audiofolder", data_dir=path)
        train, test = ds.get("train"), ds.get("test")
    else:
        raise ValueError(
            f"Source '{source}' n'est pas supportée. "
            f"Valeurs possibles: huggingface, jsonl, csv, parquet, audio_folder."
        )
 
    # Protection: ken l'dataset fiha ken train (kima barcha fichiers CSV/JSON), na9smouha houni
    if test is None and hasattr(train, "train_test_split"):
        print("⚠️ No test split found in source. Creating an automatic 10% test split...")
        splits = train.train_test_split(test_size=0.1, seed=42)
        train, test = splits["train"], splits["test"]
 
    return {"train": train, "test": test}