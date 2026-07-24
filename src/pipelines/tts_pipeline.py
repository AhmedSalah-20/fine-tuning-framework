import os
import yaml
from datasets import Audio
from huggingface_hub import snapshot_download
from src.base.data_sources import load_by_source
import numpy as np

class TTSPipeline:
    def __init__(self, config=None, config_path="configs/tts_config.yaml"):
        if config is not None:
            self.config = config
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
                
        self.dataset_config = self.config.get("dataset", {})
        self.col_text = "sentence"
        self.col_audio = "audio"

    def detect_format(self, columns):
        """
        JDID: qbal, hethi el fonction kanet dima t7awel taghmed 3la text_candidates/
        audio_candidates mahma ken el user 7at 7aja fi "Text Column"/"Audio Column"
        fel Advanced Config UI — el override matet3achech abadan (bug msakhet, TTS
        khassa 3la Elyadata/TunArTTS elli feha "tgt_text_without_diacritization" mahich
        "sentence"). Tawa: ken el user configura column explicitement w mawjouda
        fel dataset, nesta3mlouha kima hiya. Ken ma configurach, nrawa7ou lel
        auto-détection kima qbal. Ken lawla wala loukha ma na5dmech, error clair
        wa9t l'crash silencieux (kolha rows yetfiltrew barra fel Silver layer).
        """
        configured_text = self.dataset_config.get("text_column")
        configured_audio = self.dataset_config.get("audio_column")

        if configured_text and configured_text in columns:
            self.col_text = configured_text
        else:
            text_candidates = ["sentence", "text", "transcription", "normalized_text"]
            found = next((c for c in text_candidates if c in columns), None)
            if found is None:
                raise ValueError(
                    f"Could not detect a text column for TTS. Got columns: {columns}. "
                    f"Set 'text_column' explicitly in Advanced Configuration."
                )
            self.col_text = found

        if configured_audio and configured_audio in columns:
            self.col_audio = configured_audio
        else:
            audio_candidates = ["audio", "speech", "wav"]
            found = next((c for c in audio_candidates if c in columns), None)
            if found is None:
                raise ValueError(
                    f"Could not detect an audio column for TTS. Got columns: {columns}. "
                    f"Set 'audio_column' explicitly in Advanced Configuration."
                )
            self.col_audio = found

        print(f"🔍 TTS Format - Text: '{self.col_text}', Audio: '{self.col_audio}'")

    def _resolve_bare_audio_filenames(self, dataset, hub_repo_id):
        """
        JDID: confirmé 3la Elyadata/TunArTTS — el metadata CSV/TSV mte3 barcha
        HF audio datasets fih ken sma el fichier ("0337.wav"), mahich chemin
        kmel wala bytes mrap9in, w le fichiers .wav el 7a9i9iyin mawjoudin
        f'sous-dossier akhar mel repo (ex: dataset/wav/). load_dataset() bel CSV
        generic loader ma yjibch ken el metadata, ki tzid tcasti l'colonne l'Audio,
        el chemin ma yetla9ach → [Errno 2] No such file or directory.

        Fix: ken el valeur mte3 audio column plain string w mahich chemin mawjoud,
        n7amlou snapshot kemel mel repo (kolla les fichiers, cached mel marra
        el jeya) w nbniw index {filename: chemin kmel} bech npdated el column.
        """
        if len(dataset) == 0:
            return dataset

        sample_val = dataset[0][self.col_audio]
        if not isinstance(sample_val, str) or os.path.exists(sample_val) or sample_val.startswith(("http://", "https://")):
            return dataset  # déjà chemin valide / URL / pas un string — ma7ajitich

        print(f"📁 '{self.col_audio}' looks like bare filenames — downloading full repo snapshot to resolve real paths...")
        snapshot_dir = snapshot_download(repo_id=hub_repo_id, repo_type="dataset")

        filename_index = {}
        for root, _, files in os.walk(snapshot_dir):
            for fname in files:
                if fname.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                    filename_index[fname] = os.path.join(root, fname)

        print(f"📁 Indexed {len(filename_index)} audio files from the snapshot")

        missing = {"count": 0}

        def _resolve(example):
            fname = example[self.col_audio]
            resolved = filename_index.get(fname)
            if resolved is None:
                missing["count"] += 1
                example[self.col_audio] = None  # ma tla9ach — Silver's has_audio filter yenehiha
            else:
                example[self.col_audio] = resolved
            return example

        dataset = dataset.map(_resolve)
        if missing["count"] > 0:
            print(f"⚠️ {missing['count']} audio filenames could not be resolved in the snapshot")
        return dataset

    def load_data(self):
        # JDID: naqraw "source" mel config bech nnajmou n7amlou JSONL/CSV/Parquet/
        # audio_folder, mahich ken Hugging Face Hub id (§4.2)
        source = self.dataset_config.get("source", "huggingface")
        dataset_path = self.dataset_config.get("path") or self.dataset_config.get(
            "huggingface", "mozilla-foundation/common_voice_13_0"
        )
        print(f"📥 Loading TTS dataset from {source.upper()}: {dataset_path}")

        train_split = self.dataset_config.get("train_split", "train")

        raw = load_by_source(source, dataset_path, train_split=train_split, test_split="test")
        ds_train, ds_test = raw["train"], raw["test"]

        self.detect_format(ds_train.column_names)

        # JDID: résoudre les bare filenames (ex: "0337.wav") vers de vrais chemins
        # AVANT le cast_column — une fois casté en Audio, l'accès déclenche déjà
        # une tentative de décodage, trop tard pour les corriger proprement.
        if source == "huggingface":
            ds_train = self._resolve_bare_audio_filenames(ds_train, dataset_path)
            if ds_test is not None:
                ds_test = self._resolve_bare_audio_filenames(ds_test, dataset_path)

        target_sr = self.dataset_config.get("target_sample_rate", 22050)
        ds_train = ds_train.cast_column(self.col_audio, Audio(sampling_rate=target_sr))
        if ds_test:
            ds_test = ds_test.cast_column(self.col_audio, Audio(sampling_rate=target_sr))

        return {"train": ds_train, "test": ds_test}

    def extract_audio_info(self, audio_val):
        """
        Safely extracts (numpy_array, sampling_rate) from various audio formats,
        handling standard dicts and torchcodec / PyTorch AudioDecoder objects.
        """
        if audio_val is None:
            return None, None
            
        # 1. Hugging Face Audio dict format (Standard)
        if isinstance(audio_val, dict):
            return audio_val.get("array"), audio_val.get("sampling_rate")
            
        # 2. torchcodec / PyTorch AudioDecoder format
        try:
            sr = None
            # Extract sampling rate
            if hasattr(audio_val, "metadata"):
                meta = audio_val.metadata
                sr = getattr(meta, "sample_rate", getattr(meta, "sampling_rate", None))
            if sr is None and hasattr(audio_val, "get_metadata"):
                meta = audio_val.get_metadata()
                sr = getattr(meta, "sample_rate", getattr(meta, "sampling_rate", None))
            if sr is None:
                sr = getattr(audio_val, "sample_rate", getattr(audio_val, "sampling_rate", 22050))
                
            # Extract the raw waveform array
            arr = None
            for method_name in ["get_all_audio_frames", "read_all", "get_audio_frames"]:
                if hasattr(audio_val, method_name):
                    try:
                        method = getattr(audio_val, method_name)
                        frames = method()
                        # Convert PyTorch tensor to numpy if needed
                        if hasattr(frames, "numpy"):
                            arr = frames.numpy()
                        elif hasattr(frames, "detach"):
                            arr = frames.detach().cpu().numpy()
                        else:
                            arr = frames
                        if arr is not None:
                            break
                    except Exception:
                        continue
            
            # Direct fallback
            if arr is None:
                if hasattr(audio_val, "numpy"):
                    arr = audio_val.numpy()
                elif hasattr(audio_val, "detach"):
                    arr = audio_val.detach().cpu().numpy()

            if arr is not None and sr is not None:
                arr = np.asarray(arr, dtype=np.float32)
                # Convert to mono if it's stereo
                if arr.ndim > 1:
                    if arr.shape[0] < arr.shape[1]:
                        arr = arr[0]
                    else:
                        arr = arr[:, 0]
                return arr, int(sr)
                
        except Exception as e:
            print(f"⚠️ Failed to dynamically extract audio: {e}")
            
        return None, None

    def process_silver(self, dataset):
        print("🧼 Silver layer: Filtering empty text, missing/corrupted audio, and duration...")

        # JDID: TTS ma3andouch 7atta filtre duration (STT 3andou), w corrupt files
        # kanou ycrashiw el pipeline el kemla — tawa mowa7ad m3a STT.
        min_dur = float(self.dataset_config.get("min_duration", 0.0))
        max_dur = float(self.dataset_config.get("max_duration", 30.0))
        skipped = {"count": 0}

        def filter_valid(example):
            try:
                text_val = example.get(self.col_text)
                has_text = bool(text_val and str(text_val).strip())
                if not has_text:
                    return False

                audio_val = example.get(self.col_audio)
                if audio_val is None:
                    return False

                arr, sr = self.extract_audio_info(audio_val)
                if arr is None or sr is None:
                    skipped["count"] += 1
                    return False

                duration = len(arr) / sr
                return min_dur <= duration <= max_dur
            except Exception:
                skipped["count"] += 1
                return False

        result = dataset.filter(filter_valid)
        if skipped["count"] > 0:
            print(f"⚠️ Skipped {skipped['count']} row(s) with corrupted/unreadable audio")
        return result

    def process_gold(self, dataset):
        print("🏆 Gold layer: Normalizing text for TTS...")
        def normalize(example):
            text = str(example[self.col_text]).strip()
            return {"tts_normalized_text": text}
        return dataset.map(normalize)
        
    def run(self):
        raw_data = self.load_data()
        val_size = self.dataset_config.get("val_size", 300)
        
        splits = raw_data["train"].train_test_split(test_size=val_size, seed=42)
        
        train_silver = self.process_silver(splits["train"])
        val_silver = self.process_silver(splits["test"])
        
        train_gold = self.process_gold(train_silver)
        val_gold = self.process_gold(val_silver)
        
        return {
            "raw": raw_data,
            "silver": {"train": train_silver, "val": val_silver},
            "gold": {"train": train_gold, "val": val_gold},
            "cols": {"text": self.col_text, "audio": self.col_audio}
        }