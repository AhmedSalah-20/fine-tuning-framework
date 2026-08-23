import re
import hashlib
import numpy as np
# REORDERED (2026-08-15, unconfirmed candidate fix): transformers now
# imports before datasets. WhisperProcessor's import chain pulls in
# torchvision (transformers/processing_utils.py -> image_utils.py, generic
# multimodal-processor plumbing, not Whisper-specific) which does one-time
# native operator registration (torch.library.register_fake) the instant
# it's imported. datasets does its own audio/vision backend probing when
# Audio is touched. Importing datasets first, then transformers, is the
# best current hypothesis for a real access-violation crash isolated to
# this exact combination (confirmed: `from transformers import
# WhisperProcessor` alone is clean; this file's full import chain is not).
# Reordering costs nothing either way, whether or not it's the actual cause.
# load_dataset dropped too — never called anywhere in this file; load()
# uses load_by_source() instead (see the §4.2 comment below), a leftover
# from before that consolidation existed.
from transformers import WhisperProcessor
from datasets import Audio
from src.base.base_pipeline import BasePipeline
from src.base.data_sources import load_by_source, resolve_audio_column
from src.base.text_utils import fix_encoding, find_empty_columns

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
        audio_col = dataset_config.get("audio_column", "audio")
        text_col = dataset_config.get("text_column")
        base_dir = dataset_config.get("audio_base_dir")
        sampling_rate = dataset_config.get("sampling_rate", 16000)
        max_samples = dataset_config.get("max_samples")

        print(f"📥 Loading dataset from {source.upper()}: {path}")
        if max_samples:
            print(f"🔢 max_samples={max_samples} — debug limit active, only a slice will be processed")

        try:
            # JDID: l'logique mel source (huggingface/jsonl/csv/parquet/audio_folder)
            # tawa f'src/base/data_sources.py, mcharkin biha m3a LLM w TTS (§4.2)
            raw = load_by_source(source, path, train_split=train_split,
                                  test_split=test_split, streaming=streaming,
                                  max_samples=max_samples)
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            raise e

        train, test = raw["train"], raw.get("test")

        # JDID (Point 2 généralisé): valider que les colonnes configurées existent
        # VRAIMENT dans ce qui vient d'être chargé — surtout utile ken source =
        # "audio_folder" w metadata mal formée (déjà bloquée plus tôt par
        # _validate_audio_folder_metadata), wela ken text_column ghalet tap9a.
        if hasattr(train, "column_names"):
            if text_col and text_col not in train.column_names:
                raise ValueError(
                    f"Configured text_column '{text_col}' not found in the loaded dataset. "
                    f"Available columns: {train.column_names}. If you used 'Local Audio "
                    f"Folder' source, check your metadata.csv/jsonl column names."
                )
            if audio_col not in train.column_names:
                raise ValueError(
                    f"Configured audio_column '{audio_col}' not found in the loaded dataset. "
                    f"Available columns: {train.column_names}."
                )

        # JDID (Point 1): résoudre les bare filenames PUIS caster en Audio ICI,
        # mahich f'gold() — Silver besoin l'audio déjà décodable bech t7seb
        # duration/clipping. Qbal, hetha kan yekhdem ken b'hasard (linagora déjà
        # fih colonne Audio native mel HF schema) — CSV/JSONL locales ma kanou
        # ynajmouch. Streaming mode: skip, mahich supporté (IterableDataset).
        if not streaming:
            train = resolve_audio_column(train, audio_col, source, path, base_dir=base_dir)
            train = train.cast_column(audio_col, Audio(sampling_rate=sampling_rate))
            if test is not None:
                test = resolve_audio_column(test, audio_col, source, path, base_dir=base_dir)
                test = test.cast_column(audio_col, Audio(sampling_rate=sampling_rate))

        return {"train": train, "test": test}

    def split(self, dataset):
        # FIXED (OI-21): same unclamped-val_size pattern already fixed for
        # LLM/TTS (§6.1, OI-2) — never audited here specifically because
        # STT's own smoke tests always used large enough slices to never hit
        # it. Real risk was identical: val_size sent raw straight to
        # train_test_split(test_size=...) with no check against the actual
        # row count, e.g. max_samples=50 + val_size=200 -> ValueError.
        val_size = self.config["dataset"].get("val_size", 200)
        print(f"✂️ Splitting dataset - val_size={val_size}")

        if hasattr(dataset["train"], "train_test_split"):
            n_train = len(dataset["train"])
            if n_train < 2:
                raise ValueError(
                    f"Cannot split a dataset with {n_train} row(s) — need at least 2 "
                    f"(1 train + 1 val). Check max_samples and your Silver filters."
                )
            if isinstance(val_size, float) and 0.0 < val_size < 1.0:
                n_val = max(1, int(n_train * val_size))
            else:
                n_val = int(val_size)
            if n_val >= n_train:
                n_val = max(1, int(n_train * 0.1))
                print(
                    f"⚠️ val_size={val_size} >= {n_train} rows available "
                    f"(max_samples active?) — falling back to 10% ({n_val} row(s))"
                )
            result = dataset["train"].train_test_split(test_size=n_val, seed=42)
            return {
                "train": result["train"],
                "val": result["test"],
                "test": dataset["test"]
            }
        else:
            # Streaming mode — row count isn't known ahead of time, so the
            # same clamp can't apply here; left as-is (pre-existing
            # behavior, not part of this fix).
            val = dataset["train"].take(val_size)
            train = dataset["train"].skip(val_size)
            return {"train": train, "val": val, "test": dataset["test"]}

    def silver(self, dataset):
        print("🧼 Silver layer - cleaning text & filtering duration...")

        cfg = self.config["dataset"]
        text_col = cfg["text_column"]
        audio_col = cfg.get("audio_column", "audio")

        if cfg.get("drop_empty_columns", False):
            if self.dropped_empty_columns is None:
                self.dropped_empty_columns = find_empty_columns(
                    dataset, protected_columns={audio_col, text_col}
                )
                if self.dropped_empty_columns:
                    print(f"🗑️ Dropping empty column(s): {self.dropped_empty_columns}")
            if self.dropped_empty_columns:
                to_drop = [c for c in self.dropped_empty_columns if c in dataset.column_names]
                if to_drop:
                    dataset = dataset.remove_columns(to_drop)
        # -----------------------------------------------------------------------
        remove_punct = cfg.get("remove_punctuation", True)
        lower_case = cfg.get("lowercase", True)
        fix_enc = cfg.get("fix_encoding", True)
        deduplicate = cfg.get("deduplicate", True)
        
        # 1. نجبدو الـ Min والـ Max من الـ Config اللي بعثها الـ UI
        min_dur = float(cfg.get("min_duration", 1.0))
        max_dur = float(cfg.get("max_duration", 20.0))

        # JDID: alignment sanity check (mots/seconde) w clipping detection —
        # heuristiques رخآص, ma yeb9uch besoin new dependencies.
        min_wps = float(cfg.get("min_words_per_second", 0.3))
        max_wps = float(cfg.get("max_words_per_second", 8.0))
        clip_threshold = float(cfg.get("clipping_threshold", 0.99))
        clip_ratio_limit = float(cfg.get("clipping_ratio_limit", 0.01))

        # 2. تنظيف النص (نخليوها Batched باش تخدم فيسع)
        # JDID (Point 4): fix_encoding() qbal remove_punct/lowercase — el mojibake
        # lezem yet7all qbal ma na7iw ponctuation, wa9tha el regex ynajem ye5dem sa7i7.
        # FIXED (OI-9): clean_regex was a real dead key — the UI showed an
        # editable regex field, but this function always used a hardcoded
        # pattern regardless of what was actually configured, actively
        # misleading. Default below is the exact same hardcoded pattern that
        # was already here, so behavior is unchanged unless someone actually
        # customizes clean_regex — a bad user-supplied pattern fails loud
        # here (§9) rather than crashing deep inside .map() with a cryptic
        # traceback.
        clean_regex = cfg.get("clean_regex") or r'[,\?\.\!\-\;\:\"\%“”،؟؛]'
        try:
            _punct_re = re.compile(clean_regex)
        except re.error as e:
            raise ValueError(
                f"dataset.clean_regex={clean_regex!r} is not a valid regex: {e}"
            ) from e

        def _clean_text_batch(batch):
            cleaned = []
            for text in batch[text_col]:
                val = str(text) if text is not None else ""
                if fix_enc:
                    val = fix_encoding(val)
                if remove_punct:
                    val = _punct_re.sub('', val)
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
        report = {"corrupted": 0, "empty_text": 0, "bad_duration": 0, "misaligned": 0,
                  "clipped": 0, "duplicate_audio": 0}
        seen_audio_hashes = set()

        # NOTE (Point 3): dedup 3la HASH DE L'AUDIO, mahich 3la text. Ken n-dedup-iw
        # 3la text kif kif, exemples b'nafs transcript ama b'speakers/enregistrements
        # mokhtalfin (chay normal w mrigoub f'STT) yetnahaw bel ghalat — audio hash
        # ykhalli ken el VRAI nafs recording mkarrar (byte-for-byte) elli yetnaha.
        def _filter_valid(ex):
            try:
                # الشرط الأول: النص ميكونش فارغ
                text = str(ex[text_col]) if ex[text_col] else ""
                if not text.strip():
                    report["empty_text"] += 1
                    return False

                # الشرط الثاني: طول الصوت بالثواني
                audio = ex[audio_col]
                arr = audio["array"]
                duration = len(arr) / audio["sampling_rate"]
                if not (min_dur <= duration <= max_dur):
                    report["bad_duration"] += 1
                    return False

                # JDID: alignment — ken l'nombre de mots/seconde absurde (ex: 20
                # mots f'2 secondes, wela 1 mot f'15 secondes), fama désalignement
                # transcript/audio, mahich just "long or short".
                wps = len(text.split()) / duration if duration > 0 else 0
                if not (min_wps <= wps <= max_wps):
                    report["misaligned"] += 1
                    return False

                # JDID: clipping — ken proportion kbira mel samples wselou l'amplitude
                # maximale (saturation), l'audio mqass w ma ynajemch yet3allem menou sa7i7.
                arr_np = np.asarray(arr)
                clipped_ratio = np.mean(np.abs(arr_np) >= clip_threshold) if len(arr_np) else 0
                if clipped_ratio > clip_ratio_limit:
                    report["clipped"] += 1
                    return False

                if deduplicate:
                    audio_hash = hashlib.md5(arr_np.tobytes()).hexdigest()
                    if audio_hash in seen_audio_hashes:
                        report["duplicate_audio"] += 1
                        return False
                    seen_audio_hashes.add(audio_hash)

                return True
            except Exception:
                report["corrupted"] += 1
                return False

        print(f"⏳ Filtering: Duration [{min_dur}s - {max_dur}s], alignment, clipping, duplicates, empty text...")
        dataset = dataset.filter(_filter_valid)
        self.quality_report = report
        dropped = sum(report.values())
        if dropped:
            print(f"⚠️ Silver filtering dropped {dropped} row(s): {report}")

        return dataset


    def gold(self, dataset):
        print("🏆 Gold layer - Preparing features and labels...")
        
        cfg = self.config["dataset"]
        audio_col = cfg.get("audio_column", "audio")
        text_col = cfg.get("text_column", "transcript")
        
        # 1. Resampling — déjà casté dans load() pour le cas non-streaming (Silver en
        # a besoin), ce re-cast ici est un no-op idempotent dans ce cas; c'est le seul
        # cast pour le cas streaming, qui saute cette étape dans load().
        sampling_rate = cfg.get("sampling_rate", 16000)
        dataset = dataset.cast_column(audio_col, Audio(sampling_rate=sampling_rate))
        
        def _prepare_dataset(batch):
            audio = batch[audio_col]
            
            # Extract features
            # FIXED (2026-08-22, real gap found on the whisper-large-v3 Kaggle
            # run, §7.11 — previously only worked around ad hoc on that
            # session, never landed here): the feature extractor returns
            # float32 by default. That's a non-issue for whisper-small/medium
            # (80 mel channels), but whisper-large-v3's 128 channels roughly
            # double the on-disk footprint per row — real Kaggle run filled
            # the session's disk mid-save on an 11,065-row dataset. Safe to
            # halve here regardless of model size: training already runs
            # fp16=true unconditionally in both stt_config.yaml and
            # stt_trainer.py's Seq2SeqTrainingArguments, so the data was
            # always going to be cast to fp16 for the forward pass anyway —
            # this just does it once, on disk, instead of on every batch.
            batch["input_features"] = self.processor.feature_extractor(
                audio["array"],
                sampling_rate=audio["sampling_rate"]
            ).input_features[0].astype(np.float16)
            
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