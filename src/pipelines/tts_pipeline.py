import hashlib
import yaml
from datasets import Audio
from src.base.base_pipeline import BasePipeline
from src.base.data_sources import load_by_source, resolve_audio_column
from src.base.text_utils import fix_encoding, normalize_whitespace, find_empty_columns
import numpy as np

class TTSPipeline(BasePipeline):
    """
    JDID (stretch goal §6/§4.7): tawa TTSPipeline y'extendi BasePipeline sa7i7,
    kifma STTPipeline. Constructeur (config/config_path) w run() baqyin identiques
    bech app.py ma yeb9ach besoin taghyir — bark internal method names tbadlou
    (load_data->load, process_silver->silver, process_gold->gold).
    """
    def __init__(self, config=None, config_path="configs/tts_config.yaml"):
        if config is not None:
            cfg = config
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

        super().__init__(cfg)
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

        JDID (Point 2 généralisé): ken el user configura text_column/audio_column
        EXPLICITEMENT ama l'valeur MOJOUDACH fel dataset (typo, wela metadata.csv
        mel "Local Audio Folder" fiha colonnes okhrin) — qbal, kant tsakket w
        traja3 lel auto-détection (yenajem yle9i colonne GHALTA b'sacana!). Tawa
        raise ValueError direct, mahich silent fallback.
        """
        configured_text = self.dataset_config.get("text_column")
        configured_audio = self.dataset_config.get("audio_column")

        if configured_text:
            if configured_text not in columns:
                raise ValueError(
                    f"Configured text_column '{configured_text}' not found in the dataset. "
                    f"Available columns: {columns}. Check Advanced Configuration or, if using "
                    f"'Local Audio Folder' source, your metadata.csv/jsonl column names."
                )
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

        if configured_audio:
            if configured_audio not in columns:
                raise ValueError(
                    f"Configured audio_column '{configured_audio}' not found in the dataset. "
                    f"Available columns: {columns}. Check Advanced Configuration or, if using "
                    f"'Local Audio Folder' source, your metadata.csv/jsonl column names."
                )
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

    def load(self):
        # JDID: naqraw "source" mel config bech nnajmou n7amlou JSONL/CSV/Parquet/
        # audio_folder, mahich ken Hugging Face Hub id (§4.2). Renamed mel
        # load_data() bech ykoun consistent m3a BasePipeline/STTPipeline.
        source = self.dataset_config.get("source", "huggingface")
        dataset_path = self.dataset_config.get("path") or self.dataset_config.get(
            "huggingface", "Elyadata/TunArTTS"
        )
        max_samples = self.dataset_config.get("max_samples")
        print(f"📥 Loading TTS dataset from {source.upper()}: {dataset_path}")
        if max_samples:
            print(f"🔢 max_samples={max_samples} — debug limit active, only a slice will be processed")

        train_split = self.dataset_config.get("train_split", "train")

        raw = load_by_source(source, dataset_path, train_split=train_split, test_split="test",
                              max_samples=max_samples)
        ds_train, ds_test = raw["train"], raw["test"]

        self.detect_format(ds_train.column_names)

        # JDID (Point 1): résoudre les bare filenames (ex: "0337.wav") vers de vrais
        # chemins AVANT le cast_column — une fois casté en Audio, l'accès déclenche
        # déjà une tentative de décodage, trop tard pour corriger proprement. Marche
        # maintenant pour source huggingface (snapshot complet) ET sources locales
        # (audio_base_dir configuré) — mahich ken HF kifma qbal.
        base_dir = self.dataset_config.get("audio_base_dir")
        ds_train = resolve_audio_column(ds_train, self.col_audio, source, dataset_path, base_dir=base_dir)
        if ds_test is not None:
            ds_test = resolve_audio_column(ds_test, self.col_audio, source, dataset_path, base_dir=base_dir)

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

    def silver(self, dataset):
        """
        JDID: renamed mel process_silver().
        - Point 4/5: text cleaning avant le filtrage — fix_encoding() (mojibake)
          et normalize_whitespace() (espaces, PAS la ponctuation — TTS a besoin
          de la ponctuation pour la prosodie). Toggleable séparément via config.
        - Point 3: dedup 3la HASH DE L'AUDIO (mahich text) — mm raisonnement que
          STT: texte identique avec audio différent est une diversité normale.
        """
        print("🧼 Silver layer: Cleaning text, filtering empty/corrupted/duplicate rows...")

        if self.dataset_config.get("drop_empty_columns", False):
            if self.dropped_empty_columns is None:
                self.dropped_empty_columns = find_empty_columns(
                    dataset, protected_columns={self.col_audio, self.col_text}
                )
                if self.dropped_empty_columns:
                    print(f"🗑️ Dropping empty column(s): {self.dropped_empty_columns}")
            if self.dropped_empty_columns:
                to_drop = [c for c in self.dropped_empty_columns if c in dataset.column_names]
                if to_drop:
                    dataset = dataset.remove_columns(to_drop)
         
        clean_text_enabled = self.dataset_config.get("clean_text", True)
        fix_enc_enabled = self.dataset_config.get("fix_encoding", True)
        deduplicate = self.dataset_config.get("deduplicate", True)

        if clean_text_enabled or fix_enc_enabled:
            def _clean_text_batch(batch):
                cleaned = []
                for text in batch[self.col_text]:
                    val = str(text) if text is not None else ""
                    if fix_enc_enabled:
                        val = fix_encoding(val)
                    if clean_text_enabled:
                        val = normalize_whitespace(val)
                    cleaned.append(val)
                batch[self.col_text] = cleaned
                return batch

            print("⏳ Cleaning text (encoding recovery + whitespace, punctuation kept for prosody)...")
            dataset = dataset.map(_clean_text_batch, batched=True)

        min_dur = float(self.dataset_config.get("min_duration", 0.0))
        max_dur = float(self.dataset_config.get("max_duration", 30.0))

        report = {"empty_text": 0, "corrupted": 0, "bad_duration": 0, "duplicate_audio": 0}
        seen_audio_hashes = set()

        def filter_valid(example):
            try:
                text_val = example.get(self.col_text)
                if not (text_val and str(text_val).strip()):
                    report["empty_text"] += 1
                    return False

                audio_val = example.get(self.col_audio)
                if audio_val is None:
                    report["corrupted"] += 1
                    return False

                arr, sr = self.extract_audio_info(audio_val)
                if arr is None or sr is None:
                    report["corrupted"] += 1
                    return False

                duration = len(arr) / sr
                if not (min_dur <= duration <= max_dur):
                    report["bad_duration"] += 1
                    return False

                if deduplicate:
                    audio_hash = hashlib.md5(np.asarray(arr).tobytes()).hexdigest()
                    if audio_hash in seen_audio_hashes:
                        report["duplicate_audio"] += 1
                        return False
                    seen_audio_hashes.add(audio_hash)

                return True
            except Exception:
                report["corrupted"] += 1
                return False

        result = dataset.filter(filter_valid)
        self.quality_report = report
        dropped = sum(report.values())
        if dropped:
            print(f"⚠️ Silver filtering dropped {dropped} row(s): {report}")
        return result

    def gold(self, dataset):
        """
        JDID: renamed mel process_gold().

        JDID (§10 P5.0, pivot 2026-08-XX): tawa ta9ra "architecture" mel config
        bech te3raf lil model hedhi el Gold data mou3edda — "chatterbox" wela
        "speecht5". MMS metnaha kamla (licence CC BY-NC 4.0, §10 P5.1 —
        historique conservé barka).

        REAL implementations as of 2026-08-12 (both were routing-skeleton-only
        before this): Chatterbox needed only a column-name fix (see the
        chatterbox branch below); SpeechT5 needed real log-mel spectrogram +
        x-vector speaker embedding extraction — see _gold_speecht5() below,
        grounded in HF's own official fine-tuning guide, not guessed.
        """
        architecture = (
            self.config.get("model", {}).get("architecture")
            or "chatterbox"
        )
        print(f"🏆 Gold layer: Preparing TTS targets (architecture={architecture})...")

        if architecture == "speecht5":
            return self._gold_speecht5(dataset)
        elif architecture == "chatterbox":
            # FIXED (2026-08-12) — real gap found reading ChatterboxTrainer
            # directly, not guessed: _prepare_batch() reads
            # rows["tgt_text_without_diacritization"][0] and rows["audio"][0]
            # by exact name — confirmed from chatterbox_trainer.py's own code,
            # not assumed. It needs NO pre-extracted feature at all (no
            # mel-spectrogram, no speaker embedding) — tokenization for both
            # text and speech happens INSIDE the trainer, per batch, at train
            # time. Audio doesn't need fixing here either: train() already
            # defensively re-casts it to undecoded regardless of what it
            # receives. The one real gap was the text column name: below
            # renamed whatever self.col_text points to into
            # "tts_normalized_text" — a name the trainer never asked for.
            # detect_format() already lets the UI configure
            # text_column: tgt_text_without_diacritization correctly (TunArTTS's
            # own real column, confirmed in this file's own comment above) —
            # this was a naming mismatch between Silver's source column and
            # Gold's output column, not a missing feature.
            pass
        else:
            print(
                f"⚠️ Unknown architecture={architecture!r} — falling back to "
                f"text-only normalization (no architecture-specific target)."
            )

        # FIXED (OI-24): if the raw/source dataset carries its own
        # "sample_rate" metadata column, dataset.map() below merges new keys
        # into each row rather than replacing it — so that column would
        # otherwise survive unchanged into Gold, still showing whatever rate
        # the ORIGINAL recording had, not the rate audio was actually
        # resampled to in silver() (target_sample_rate). Cosmetic (the audio
        # itself is correctly resampled either way), but a real, confirmed
        # stale label — explicitly overwrite it here so Gold's own metadata
        # matches reality.
        target_sr = self.dataset_config.get("target_sample_rate", 22050)

        def normalize(example):
            text = str(example[self.col_text]).strip()
            if architecture == "chatterbox":
                # Exact name chatterbox_trainer.py's _prepare_batch() reads —
                # not configurable, since it's the trainer's own fixed
                # requirement, not a pipeline preference.
                return {"tgt_text_without_diacritization": text, "sample_rate": target_sr}
            return {"tts_normalized_text": text, "sample_rate": target_sr}
        return dataset.map(normalize)

    def _gold_speecht5(self, dataset):
        """
        Real log-mel spectrogram + x-vector speaker embedding extraction —
        matching the exact shape src/trainers/speecht5_trainer.py's
        SpeechT5DataCollator expects (input_ids/labels/speaker_embeddings).

        Grounded in HF's own official SpeechT5 fine-tuning guide and a real
        GitHub issue quoting the exact collator this feeds — confirmed via
        direct search before writing this, not reconstructed from memory.
        One piece flagged as somewhat lower-confidence than the rest:
        the exact `audio_target=` keyword name below is from general
        knowledge of the processor's API, not a directly-quoted snippet the
        way the collator and speaker-embedding calls were — if this raises
        a TypeError on the real processor version installed, that kwarg
        name is the first thing to check against the installed
        transformers version's actual SpeechT5Processor signature.

        Speaker embeddings via speechbrain/spkrec-xvect-voxceleb — an
        English-trained model. The official SpeechT5 team has confirmed
        this same setup for Chinese: it works, with degraded quality, not
        a guess specific to this project — worth listening for at the
        smoke-test stage, not assumed either way.
        """
        import torch
        from transformers import SpeechT5Processor

        model_id = self.config.get("model", {}).get("model_id", "microsoft/speecht5_tts")
        processor = SpeechT5Processor.from_pretrained(model_id)

        # Shared with speecht5_trainer.py's load_model() via
        # extend_tokenizer_for_arabic() (src/base/text_utils.py) — both
        # MUST produce identical token ids for the same characters, or the
        # ids computed here won't align with the model's actual embedding
        # matrix once training starts. Extracted to one shared function so
        # that's structural, not just documented in two places (§9).
        from src.base.text_utils import extend_tokenizer_for_arabic
        extend_tokenizer_for_arabic(processor.tokenizer)

        # BasePipeline has no self.device (confirmed from its real
        # __init__ — unlike BaseTrainer, which does) — detected directly
        # here rather than assumed.
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # FIXED (2026-08-16, confirmed via a real WinError 1314 crash): the
        # hardcoded savedir below was already a Unix-style path assumption
        # ("/tmp/..." only resolves sensibly on Windows by accident, landing
        # under the current drive's root, e.g. C:\tmp\...) — now using
        # tempfile.gettempdir() properly. The actual crash cause was
        # separate: speechbrain's default fetch strategy (LocalStrategy.
        # SYMLINK) tries to symlink from the HF cache into savedir, which on
        # Windows requires Developer Mode or admin rights
        # (SeCreateSymbolicLinkPrivilege) — huggingface_hub's OWN caching
        # hit the exact same limitation one step earlier in the log and
        # degrades gracefully; speechbrain's separate fetch utility does
        # not. local_strategy=LocalStrategy.COPY avoids the symlink attempt
        # entirely (copies from the HF cache instead) while still reusing
        # that cache on repeat runs, rather than re-downloading every time
        # (LocalStrategy.COPY_SKIP_CACHE would do that instead). Confirmed
        # via direct inspection of the installed speechbrain 1.1.0 source
        # (speechbrain/utils/fetching.py, speechbrain/inference/
        # interfaces.py) that from_hparams()'s **kwargs really does forward
        # local_strategy through to the fetch() calls that create the
        # symlink — not assumed from the parameter name alone.
        # FIXED PROPERLY (2026-08-16): the k2_fsa-only stub from the first
        # attempt was confirmed working, but the real bug is systematic —
        # confirmed by a second crash on a DIFFERENT lazy module
        # (speechbrain.integrations.nlp) hitting the exact same mechanism.
        # Something (very likely PyTorch's own op-registration machinery,
        # per LazyModule's own docstring) walks inspect.py in a way that
        # enumerates ALL of speechbrain's lazily-redirected legacy module
        # names (pretrained, k2_integration, wordemb,
        # lobes.models.huggingface_transformers, and evidently more) —
        # each one hits LazyModule.ensure_module()'s safeguard check, which
        # is supposed to silently back off when triggered from inspect.py,
        # but is hardcoded to a forward slash
        # (`filename.endswith("/inspect.py")`) that never matches on
        # Windows. Rather than keep stubbing individual modules as each
        # new one surfaces, patching the actual check once here fixes it
        # for all of them — confirmed against the complete, real method
        # body (speechbrain/utils/importutils.py), not reconstructed from
        # memory. Safe to re-apply if this code path runs more than once
        # (train Gold then val Gold both call this) — plain reassignment
        # of an equivalent, correct function, not a wrap-the-original
        # pattern, so it can't compound or recurse on re-application (see
        # §9's DataParallel-patch caution — this is deliberately not that
        # shape). The k2_fsa stub below is kept anyway, as cheap
        # insurance, though this fix should make it redundant too.
        import sys
        import types
        if "speechbrain.integrations.k2_fsa" not in sys.modules:
            sys.modules["speechbrain.integrations.k2_fsa"] = types.ModuleType(
                "speechbrain.integrations.k2_fsa"
            )

        def _patched_ensure_module(self, stacklevel):
            import inspect as _inspect
            import importlib as _importlib
            import os as _os
            import warnings as _warnings

            importer_frame = None
            try:
                importer_frame = _inspect.getframeinfo(sys._getframe(stacklevel + 1))
            except AttributeError:
                _warnings.warn(
                    "Failed to inspect frame to check if we should ignore "
                    "importing a module lazily. This relies on a CPython "
                    "implementation detail, report an issue if you see this "
                    "with standard Python and include your version number."
                )
            # THE FIX: basename comparison instead of a forward-slash-only
            # suffix check — correct on every platform, same intent as the
            # original (silently back off when triggered from inspect.py).
            if importer_frame is not None and _os.path.basename(importer_frame.filename) == "inspect.py":
                raise AttributeError()
            if self.lazy_module is None:
                try:
                    if self.package is None:
                        self.lazy_module = _importlib.import_module(self.target)
                    else:
                        self.lazy_module = _importlib.import_module(f".{self.target}", self.package)
                except Exception as e:
                    raise ImportError(f"Lazy import of {repr(self)} failed") from e
            return self.lazy_module

        from speechbrain.utils.importutils import LazyModule
        LazyModule.ensure_module = _patched_ensure_module

        import os
        import tempfile
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        spk_model_name = "speechbrain/spkrec-xvect-voxceleb"
        speaker_model = EncoderClassifier.from_hparams(
            source=spk_model_name,
            run_opts={"device": device},
            savedir=os.path.join(tempfile.gettempdir(), spk_model_name.replace("/", "_")),
            local_strategy=LocalStrategy.COPY,
        )

        def create_speaker_embedding(waveform):
            with torch.no_grad():
                embeddings = speaker_model.encode_batch(torch.tensor(waveform).unsqueeze(0))
                embeddings = torch.nn.functional.normalize(embeddings, dim=2)
                embeddings = embeddings.squeeze().cpu().numpy()
            return embeddings

        def prepare_dataset(example):
            audio = example[self.col_audio]
            text = str(example[self.col_text]).strip()

            processed = processor(
                text=text,
                audio_target=audio["array"],
                sampling_rate=audio["sampling_rate"],
                return_attention_mask=False,
            )
            return {
                # FIXED (2026-08-17, confirmed real bug via a real training
                # crash, not a guess): was processed["input_ids"][0] —
                # wrong. Confirmed against SpeechT5Processor.__call__'s
                # real source: `text` here is a single string, and
                # self.tokenizer(text, **kwargs) does NOT add a batch
                # dimension for a plain-string input — input_ids comes
                # back already flat. [0] was silently taking just the
                # FIRST TOKEN of every row instead of the whole sequence.
                # audio_target, by contrast, IS wrapped with a batch
                # dimension by the feature extractor even for a single
                # example — which is exactly why labels[0] below is
                # correct and stays. Matches the official HF fine-tuning
                # reference (huggingface.co/learn/audio-course/en/
                # chapter6/fine-tuning) exactly: it strips labels[0] and
                # never touches input_ids. This is what produced the
                # ValueError in training — with every input_ids reduced
                # to a scalar, the collator's tokenizer.pad() had no real
                # per-token sequence to build a 2D attention_mask from,
                # producing a 1D mask that crashed deep inside the model's
                # forward pass instead of failing where the actual mistake
                # was made.
                "input_ids": processed["input_ids"],
                "labels": processed["labels"][0],
                "speaker_embeddings": create_speaker_embedding(audio["array"]),
            }

        print("🏆 Gold layer: Extracting mel-spectrograms + speaker embeddings (SpeechT5)...")
        return dataset.map(prepare_dataset, remove_columns=dataset.column_names)

    def split(self, dataset):
        """
        JDID: extracted mel run() (kant inline) bech TTSPipeline ykoun consistent
        m3a l'interface load/split/silver/gold (kifma STTPipeline.split()).

        JDID (OI-21, 2026-08-04): val_size tawa clamped — nafs el bug w nafs el
        fix mtaa llm_pipeline.split() (OI-2, §10 P4.5). TunArTTS sghira (~3h,
        single speaker) — val_size=300 (default el yaml) ya9dar ykoun akbar mel
        3adad total mtaa lignes disponibles, w train_test_split(test_size=)
        yat7ash ValueError direct. Nafs el garde-fou: int-or-percentage
        explicite, w fallback l 10% ken val_size >= n_train.
        """
        val_size = self.dataset_config.get("val_size", 300)
        n_train = len(dataset["train"])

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

        splits = dataset["train"].train_test_split(test_size=n_val, seed=42)
        return {"train": splits["train"], "val": splits["test"], "test": dataset.get("test")}

    def run(self):
        """
        Orchestrateur — appelle load()/split()/silver()/gold() dans l'ordre.
        JDID: gardé exprès bech app.py's process_tts_pipeline() (elli yeb3ath
        ken un appel pipeline.run()) ma yeb9ach besoin AY taghyir après le
        refactor BasePipeline.
        """
        raw_data = self.load()
        splits = self.split(raw_data)

        train_silver = self.silver(splits["train"])
        train_quality_report = self.quality_report

        val_silver = self.silver(splits["val"])
        val_quality_report = self.quality_report
        
        train_gold = self.gold(train_silver)
        val_gold = self.gold(val_silver)
        
        return {
            "raw": raw_data,
            "silver": {"train": train_silver, "val": val_silver},
            "gold": {"train": train_gold, "val": val_gold},
            "cols": {"text": self.col_text, "audio": self.col_audio},
            "quality_report": {"train": train_quality_report, "val": val_quality_report}
        }