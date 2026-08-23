import re
import hashlib
import yaml
from src.base.base_pipeline import BasePipeline
from src.base.data_sources import load_by_source
from src.base.text_utils import fix_encoding, find_empty_columns

class LLMPipeline(BasePipeline):
    """
    JDID (stretch goal §6/§4.7): tawa LLMPipeline y'extendi BasePipeline sa7i7,
    kifma STTPipeline déjà ta3mel. Interface publique (constructeur, run()) baqya
    identique bech app.py ma yeb9ach besoin ay taghyir — bark el internal method
    names tbadlou (load_data->load, process_silver->silver, process_gold->gold)
    bech ykounou consistent m3a STTPipeline w m3a l'ABC (load/split/silver/gold).

    NOTE (transparence): base_pipeline.py mahouch mbaeath liya direct — hetha
    l'refactor mbni 3la l'interface documented fi CLAUDE.md w 3la kifeh
    STTPipeline déjà yesta3milha b'najah (super().__init__(config) yesta na
    self.config). Ken BasePipeline.__init__() ya3mel 7aja okhra barra men
    hetha, khabbarni w n'adjustiw.
    """
    def __init__(self, config_path="configs/llm_config.yaml", advanced_config=None):
        print(f"⚙️ Initializing LLM Pipeline from {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if advanced_config:
            adv_dataset = advanced_config.get("dataset", {})
            adv_model = advanced_config.get("model", {})
            config.setdefault("dataset", {}).update(adv_dataset)
            config.setdefault("model", {}).update(adv_model)

        super().__init__(config)
        self.dataset_config = self.config.get("dataset", {})

    def detect_format(self, columns):
        """Fonction intelligente bech ta3ref l'format mtaa l'dataset wa7adha"""
        if "conversations" in columns:
            self.format_type = "sharegpt"
            self.col_prompt = "conversations"
        elif "messages" in columns:
            self.format_type = "openai"
            self.col_prompt = "messages"
        elif "instruction" in columns and "output" in columns:
            self.format_type = "alpaca"
            self.col_prompt, self.col_response = "instruction", "output"
        elif "prompt" in columns and "response" in columns:
            self.format_type = "standard"
            self.col_prompt, self.col_response = "prompt", "response"
        elif "question" in columns and "answer" in columns:
            self.format_type = "qa"
            self.col_prompt, self.col_response = "question", "answer"
        else:
            raise ValueError(
                f"Unrecognized dataset format — expected one of: conversations, messages, "
                f"instruction/output, prompt/response, question/answer. Got columns: {columns}"
            )
        
        print(f"🔍 Auto-detected Dataset Format: {self.format_type.upper()}")

    def load(self, dataset_path=None):
        # JDID: naqraw "source" mel config (huggingface/jsonl/csv/parquet) bech
        # ma nel9awech nheklou n7awlou ndecodiw JSONL kima huggingface repo id (§4.2)
        # JDID (renamed mel load_data() bech ykoun consistent m3a BasePipeline/STT)
        source = self.dataset_config.get("source", "huggingface")
        # JDID (BasePipeline refactor fix): "path" (override explicite, config-injected
        # OU passé en argument) DOIT gagner sur "huggingface" (fallback statique du yaml)
        # — l'ordre était inversé, ça ne cassait jamais app.py (qui passe toujours
        # dataset_path en argument explicite via run()) mais cassait silencieusement
        # process_full() (l'entrée générique héritée de BasePipeline, qui appelle
        # self.load() SANS argument — voir vérification ci-dessous).
        path = dataset_path or self.dataset_config.get("path") or self.dataset_config.get("huggingface")
        max_samples = self.dataset_config.get("max_samples")
        print(f"📥 Loading LLM dataset from {source.upper()}: {path}")
        if max_samples:
            print(f"🔢 max_samples={max_samples} — debug limit active, only a slice will be processed")

        train_split = self.dataset_config.get("train_split", "train")
        test_split = self.dataset_config.get("test_split", "test")

        raw = load_by_source(source, path, train_split=train_split, test_split=test_split,
                              max_samples=max_samples)
        ds_train, ds_test = raw["train"], raw["test"]

        # Ndetectiw l'format mel colonnes mtaa Train
        self.detect_format(ds_train.column_names)

        return {"train": ds_train, "test": ds_test}

    def extract_messages(self, example):
        """
        Renvoie une liste normalisée [{"role": ..., "content": ...}, ...] mahma
        ken self.format_type. C'est la base commune pour silver() (filtrage)
        w gold() (ChatML complet, multi-tour, avec system prompt inclus).

        JDID: qbal, "openai"/"sharegpt" kanou ye5dou conv[0]=prompt, conv[1]=response
        BEL POSITION mahich BEL ROLE — ken l'conversation fiha "system" f'position 0
        (kima el dataset mte3ek: system → user → assistant), el code kan ya5ou
        system=prompt w user=response, w el assistant answer el 7a9i9i ki etfaseh!
        Tawa na9raw "role" (openai) / "from" (sharegpt) sa7i7, w n support multi-tour.

        JDID (Point 4): fix_encoding() applied houni, mahich f'endroit séparé —
        kifkif silver() (filtrage) w gold() (ChatML) yesta3mlou hethi el fonction,
        kolla texte ykharej déjà corrigé mel mojibake.
        """
        fix_enc = self.dataset_config.get("fix_encoding", True)
        # FIXED (OI-7): remove_extra_spaces/lowercase were real dead keys —
        # present in llm_config.yaml, rendered by PIPELINE_SCHEMA, but never
        # read anywhere. Wired up now, in the same order fix_encoding()
        # already established (mojibake fixed first, since a regex or
        # .lower() call can behave oddly on still-broken encoding).
        # lowercase defaults to False deliberately, same as the yaml's own
        # default — turning it on is a real, explicit user choice, not
        # something this fix enables by default. (format_style is left
        # alone: gold()'s format_chatml() only ever implements ChatML, so
        # that key stays vestigial until a second real format exists to
        # branch on — a bigger feature, not a quick wiring fix.)
        remove_spaces = self.dataset_config.get("remove_extra_spaces", False)
        do_lowercase = self.dataset_config.get("lowercase", False)

        def _clean(t: str) -> str:
            if fix_enc:
                t = fix_encoding(t)
            if remove_spaces:
                t = re.sub(r"\s+", " ", t).strip()
            if do_lowercase:
                t = t.lower()
            return t

        if self.format_type == "openai":
            conv = example.get(self.col_prompt, [])
            return [
                {"role": m.get("role", "user"), "content": _clean(str(m.get("content", "")))}
                for m in conv if isinstance(m, dict)
            ]
        elif self.format_type == "sharegpt":
            conv = example.get(self.col_prompt, [])
            role_map = {"human": "user", "gpt": "assistant", "system": "system", "assistant": "assistant"}
            return [
                {"role": role_map.get(m.get("from", "human"), "user"), "content": _clean(str(m.get("value", "")))}
                for m in conv if isinstance(m, dict)
            ]
        else:
            # Alpaca / Standard / QA: dima tour wa7ed user -> assistant, ma3andhomch system
            prompt = example.get(self.col_prompt, "")
            if self.format_type == "alpaca" and example.get("input"):
                prompt = str(prompt) + "\n" + str(example.get("input"))
            response = example.get(self.col_response, "")
            return [
                {"role": "user", "content": _clean(str(prompt))},
                {"role": "assistant", "content": _clean(str(response))},
            ]

    def extract_prompt_response(self, example):
        """
        Tkharej l'premier tour User + premier tour Assistant (yesta3melha l'API
        preview houni fi app.py bech tban bubble prompt/response simple, w
        silver() bech tfilter les exemples farghin). Le Gold layer el 7a9i9i
        (gold()) yesta3mel extract_messages() el kemla — system prompt w kol
        les tours, mahich ken el premier wa7ed.
        """
        messages = self.extract_messages(example)
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        assistant_msgs = [m["content"] for m in messages if m["role"] == "assistant"]
        prompt = user_msgs[0] if user_msgs else ""
        response = assistant_msgs[0] if assistant_msgs else ""
        return prompt, response

    def split(self, dataset):
        """
        JDID: extracted mel run() (kant inline) bech LLMPipeline ykoun consistent
        m3a l'interface load/split/silver/gold (kifma STTPipeline.split()).

        JDID (Phase 4.5 / OI-2, 2026-08-03): val_size tawa clamped 3la 3adad les
        lignes el mawjoudin fi3lan. Qbal kanet tetba3ath direct l
        train_test_split(test_size=...) bla ay verification:
            max_samples=200 -> load_by_source() ya3mel auto-split 10% -> 180 lignes
            train -> train_test_split(test_size=300) 3la 180 ligne -> ValueError.
        W collectAdvancedConfig() DIMA yeb3ath val_size (default 300 fel
        PIPELINE_SCHEMA), donc el crash kan garanti mahouch conditionnel 3la kol
        smoke test local (§12.1 y'recommandi max_samples sghir).

        Zid: el commentaire fi llm_config.yaml kan y'wa3ed b'support "nombre (300)
        wela pourcentage (0.1)". El float kan yekhdem bel sodfa (HF yforwardih),
        el int ma3andouch ay garde-fou. Tawa el zouz mdaman explicitement — nafs
        el famille mtaa bugs "config yqoul 7aja, code ya3mel okhra" (§6.1).
        """
        val_size = self.dataset_config.get("val_size", 300)
        n_train = len(dataset["train"])

        # Fail loud (§9): ma najmouch na9smou dataset b'ligne wa7da.
        if n_train < 2:
            raise ValueError(
                f"Cannot split a dataset with {n_train} row(s) — need at least 2 "
                f"(1 train + 1 val). Check max_samples and your Silver filters."
            )

        # Pourcentage (0.0 < x < 1.0) wela nombre absolu — el zouz mdaman tawa.
        if isinstance(val_size, float) and 0.0 < val_size < 1.0:
            n_val = max(1, int(n_train * val_size))
        else:
            n_val = int(val_size)

        # Clamp: yelzem yeb9a 3al a9al ligne wa7da fi train w wa7da fi val.
        if n_val >= n_train:
            n_val = max(1, int(n_train * 0.1))
            print(
                f"⚠️ val_size={val_size} >= {n_train} rows available "
                f"(max_samples active?) — falling back to 10% ({n_val} row(s))"
            )

        splits = dataset["train"].train_test_split(test_size=n_val, seed=42)
        return {"train": splits["train"], "val": splits["test"], "test": dataset.get("test")}

    def silver(self, dataset):
        """
        JDID: renamed mel process_silver(). Qbal, kanet ken tfilter les exemples
        farghin. Tawa tzid:
        - length constraints (response qsira barcha)
        - "wall of text" (response twila barcha bla ponctuation — souvent signe
          d'un generation artifact mahich réponse naturelle)
        - repetition heuristic (mots yet3awdou barcha — spam/bot-like pattern)
        - exact deduplication (nafs l'prompt+response mkarrar, mohem bech l'LLM
          ma yaamelch mémorisation/overfitting)
        Kolla catégorie tet3add fi self.quality_report bech el user yeshouf
        chneya etfaseh w 3lech, mahich ken un count global.
        """
        print("🧼 Silver layer: Cleaning Text & Filtering empty/low-quality prompts...")

        cfg = self.dataset_config

        if cfg.get("drop_empty_columns", False):
            if self.dropped_empty_columns is None:
                protected = {self.col_prompt}
                if hasattr(self, "col_response"):
                    protected.add(self.col_response)
                self.dropped_empty_columns = find_empty_columns(dataset, protected_columns=protected)
                if self.dropped_empty_columns:
                    print(f"🗑️ Dropping empty column(s): {self.dropped_empty_columns}")
            if self.dropped_empty_columns:
                to_drop = [c for c in self.dropped_empty_columns if c in dataset.column_names]
                if to_drop:
                    dataset = dataset.remove_columns(to_drop)
                    
        min_words = int(cfg.get("min_response_words", 2))
        max_words_no_punct = int(cfg.get("max_words_without_punctuation", 150))
        min_unique_ratio = float(cfg.get("min_unique_word_ratio", 0.3))
        deduplicate = cfg.get("deduplicate", True)

        report = {"empty": 0, "too_short": 0, "wall_of_text": 0, "repetitive": 0, "duplicate": 0}
        seen_hashes = set()
        sentence_end_re = re.compile(r'[.!?؟۔]')

        # NOTE: dedup ta3tmed 3la seen_hashes partagé bin les appels — hetha ma
        # yekhdemch sa7i7 ken .filter() yesta3mel num_proc>1 (multiprocessing).
        # Tawa .filter() séquentiel (default), khaliha hakka ken tzid num_proc.
        def filter_row(example):
            prompt, response = self.extract_prompt_response(example)
            prompt, response = str(prompt).strip(), str(response).strip()

            if not prompt or not response:
                report["empty"] += 1
                return False

            words = response.split()

            if len(words) < min_words:
                report["too_short"] += 1
                return False

            if len(words) > max_words_no_punct and not sentence_end_re.search(response):
                report["wall_of_text"] += 1
                return False

            if len(words) >= 6:
                unique_ratio = len(set(w.lower() for w in words)) / len(words)
                if unique_ratio < min_unique_ratio:
                    report["repetitive"] += 1
                    return False

            if deduplicate:
                dedup_key = hashlib.md5((prompt.lower() + "||" + response.lower()).encode("utf-8")).hexdigest()
                if dedup_key in seen_hashes:
                    report["duplicate"] += 1
                    return False
                seen_hashes.add(dedup_key)

            return True

        result = dataset.filter(filter_row)
        self.quality_report = report
        dropped = sum(report.values())
        if dropped:
            print(f"⚠️ Silver filtering dropped {dropped} row(s): {report}")
        return result

    def gold(self, dataset):
        """JDID: renamed mel process_gold()."""
        print("🏆 Gold layer: Formatting to ChatML...")
        
        def format_chatml(example):
            # JDID: kolla message (system/user/assistant, mahma ken 3adad les tours)
            # tetba3ath, mahich ken user+assistant kifma ken qbal. Hakka el system
            # prompt (kima "أنت مساعد صوتي ذكي...") ma yetfaseh, w conversations
            # multi-tour ma yetqas9uch 3la premier échange.
            messages = self.extract_messages(example)
            parts = []
            for m in messages:
                role = m["role"] if m["role"] in ("system", "user", "assistant") else "user"
                parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>")
            formatted_text = "\n".join(parts)
            return {"text_formatted": formatted_text}
            
        cols_to_remove = [c for c in dataset.column_names if c != "text_formatted"]
        return dataset.map(format_chatml, remove_columns=cols_to_remove)
        
    def run(self, dataset_path=None):
        """
        Orchestrateur — appelle load()/split()/silver()/gold() dans l'ordre.
        JDID: gardé (mahich enlevé) exprès bech app.py's process_llm_pipeline()
        (elli yeb3ath ken un appel pipeline.run(dataset_path=...)) ma yeb9ach
        besoin AY taghyir après le refactor BasePipeline.
        """
        raw_data = self.load(dataset_path)
        splits = self.split(raw_data)

        train_silver = self.silver(splits["train"])
        train_quality_report = self.quality_report

        val_silver = self.silver(splits["val"])
        val_quality_report = self.quality_report
        
        train_gold = self.gold(train_silver)
        val_gold = self.gold(val_silver)
        
        return {
            "raw": {"train": raw_data["train"], "test": raw_data["test"]},
            "silver": {"train": train_silver, "val": val_silver},
            "gold": {"train": train_gold, "val": val_gold},
            "quality_report": {"train": train_quality_report, "val": val_quality_report}
        }