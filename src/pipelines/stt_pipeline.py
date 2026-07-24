import re
from datasets import load_dataset, Audio
from transformers import WhisperProcessor
from src.base.base_pipeline import BasePipeline
from src.base.data_sources import load_by_source

class STTPipeline(BasePipeline):
    def __init__(self, config):
        super().__init__(config)
        model_config = config["model"]
        
        print(f"✅ Loading Whisper processor: {model_config['model_id']}")
        self.processor = WhisperProcessor.from_pretrained(
            model_config["model_id"],
            language=model_config.get("language", "ar"),
            task=model_config.get("task", "transcribe")
        )

    def load(self):
        dataset_config = self.config["dataset"]
        source = dataset_config.get("source", "huggingface")
        path = dataset_config.get("path")
        streaming = dataset_config.get("streaming", False)
        train_split = dataset_config.get("train_split", "train")
        test_split = dataset_config.get("test_split", "test")

        print(f"📥 Loading dataset from {source.upper()}: {path}")

        try:
            # JDID: l'logique mel source (huggingface/jsonl/csv/parquet/audio_folder)
            # tawa f'src/base/data_sources.py, mcharkin biha m3a LLM w TTS (§4.2)
            return load_by_source(source, path, train_split=train_split,
                                   test_split=test_split, streaming=streaming)
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            raise e

    def split(self, dataset):
        val_size = self.config["dataset"].get("val_size", 200)
        print(f"✂️ Splitting dataset - val_size={val_size}")

        if hasattr(dataset["train"], "train_test_split"):
            result = dataset["train"].train_test_split(test_size=val_size, seed=42)
            return {
                "train": result["train"],
                "val": result["test"],
                "test": dataset["test"]
            }
        else:
            # Streaming mode
            val = dataset["train"].take(val_size)
            train = dataset["train"].skip(val_size)
            return {"train": train, "val": val, "test": dataset["test"]}

    def silver(self, dataset):
        print("🧼 Silver layer - cleaning text & filtering duration...")

        cfg = self.config["dataset"]
        text_col = cfg["text_column"]
        audio_col = cfg.get("audio_column", "audio")
        
        remove_punct = cfg.get("remove_punctuation", True)
        lower_case = cfg.get("lowercase", True)
        
        # 1. نجبدو الـ Min والـ Max من الـ Config اللي بعثها الـ UI
        min_dur = float(cfg.get("min_duration", 1.0))
        max_dur = float(cfg.get("max_duration", 20.0))

        # 2. تنظيف النص (نخليوها Batched باش تخدم فيسع)
        def _clean_text_batch(batch):
            cleaned = []
            for text in batch[text_col]:
                val = str(text) if text is not None else ""
                if remove_punct:
                    val = re.sub(r'[,\?\.\!\-\;\:\"\%“”،؟؛]', '', val)
                if lower_case:
                    val = val.lower()
                cleaned.append(val.strip())
            batch[text_col] = cleaned
            return batch

        print("⏳ Cleaning text...")
        dataset = dataset.map(_clean_text_batch, batched=True)

        # 3. فيلتر يثبت في النص والوقت مع بعضهم
        # JDID: dataset 7a9i9i (mahich kif linagora, elli déjà propre) ynajem yfih
        # fichiers corrompus/illisibles. Qbal, ken wa7ed fichier ma yeftahch, .filter()
        # kant tcrashi el pipeline el kemla. Tawa nes9touh w nkomplaw, mahich nwa96fou.
        skipped = {"count": 0}

        def _filter_valid(ex):
            try:
                # الشرط الأول: النص ميكونش فارغ
                text_valid = bool(ex[text_col] and len(str(ex[text_col]).strip()) > 0)

                # الشرط الثاني: طول الصوت بالثواني
                audio = ex[audio_col]
                duration = len(audio["array"]) / audio["sampling_rate"]
                dur_valid = (min_dur <= duration <= max_dur)

                return text_valid and dur_valid
            except Exception as e:
                skipped["count"] += 1
                return False

        print(f"⏳ Filtering: Duration [{min_dur}s - {max_dur}s] and Empty Text...")
        dataset = dataset.filter(_filter_valid)
        if skipped["count"] > 0:
            print(f"⚠️ Skipped {skipped['count']} row(s) with corrupted/unreadable audio or unexpected format")

        return dataset


    def gold(self, dataset):
        print("🏆 Gold layer - Preparing features and labels...")
        
        cfg = self.config["dataset"]
        audio_col = cfg.get("audio_column", "audio")
        text_col = cfg.get("text_column", "transcript")
        
        # 1. Resampling 16kHz
        dataset = dataset.cast_column(audio_col, Audio(sampling_rate=16000))
        
        def _prepare_dataset(batch):
            audio = batch[audio_col]
            
            # Extract features
            batch["input_features"] = self.processor.feature_extractor(
                audio["array"], 
                sampling_rate=audio["sampling_rate"]
            ).input_features[0]
            
            # Tokenize labels
            batch["labels"] = self.processor.tokenizer(
                batch[text_col],
                truncation=True,
                max_length=self.config["model"].get("max_label_length", 448)
            ).input_ids
            
            return batch

        # 2. Apply Mapping w نغطسو الـ Tensors (ونحينا الفيلتر الغالط)
        dataset = dataset.map(_prepare_dataset, remove_columns=dataset.column_names)
        
        print(f"✅ Gold layer ready! Dataset size: {len(dataset)}")
        return dataset