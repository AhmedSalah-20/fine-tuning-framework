import yaml
from src.base.data_sources import load_by_source

class LLMPipeline:
    def __init__(self, config_path="configs/llm_config.yaml", advanced_config=None):
        print(f"⚙️ Initializing LLM Pipeline from {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        if advanced_config:
            adv_dataset = advanced_config.get("dataset", {})
            adv_model = advanced_config.get("model", {})
            self.config.setdefault("dataset", {}).update(adv_dataset)
            self.config.setdefault("model", {}).update(adv_model)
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

    def load_data(self, dataset_path=None):
        # JDID: naqraw "source" mel config (huggingface/jsonl/csv/parquet) bech
        # ma nel9awech nheklou n7awlou ndecodiw JSONL kima huggingface repo id (§4.2)
        source = self.dataset_config.get("source", "huggingface")
        path = dataset_path or self.dataset_config.get("huggingface") or self.dataset_config.get("path")
        print(f"📥 Loading LLM dataset from {source.upper()}: {path}")

        train_split = self.dataset_config.get("train_split", "train")
        test_split = self.dataset_config.get("test_split", "test")

        raw = load_by_source(source, path, train_split=train_split, test_split=test_split)
        ds_train, ds_test = raw["train"], raw["test"]

        # Ndetectiw l'format mel colonnes mtaa Train
        self.detect_format(ds_train.column_names)

        return {"train": ds_train, "test": ds_test}

    def extract_messages(self, example):
        """
        Renvoie une liste normalisée [{"role": ..., "content": ...}, ...] mahma
        ken self.format_type. C'est la base commune pour process_silver() (filtrage)
        w process_gold() (ChatML complet, multi-tour, avec system prompt inclus).

        JDID: qbal, "openai"/"sharegpt" kanou ye5dou conv[0]=prompt, conv[1]=response
        BEL POSITION mahich BEL ROLE — ken l'conversation fiha "system" f'position 0
        (kima el dataset mte3ek: system → user → assistant), el code kan ya5ou
        system=prompt w user=response, w el assistant answer el 7a9i9i ki etfaseh!
        Tawa na9raw "role" (openai) / "from" (sharegpt) sa7i7, w n support multi-tour.
        """
        if self.format_type == "openai":
            conv = example.get(self.col_prompt, [])
            return [
                {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                for m in conv if isinstance(m, dict)
            ]
        elif self.format_type == "sharegpt":
            conv = example.get(self.col_prompt, [])
            role_map = {"human": "user", "gpt": "assistant", "system": "system", "assistant": "assistant"}
            return [
                {"role": role_map.get(m.get("from", "human"), "user"), "content": str(m.get("value", ""))}
                for m in conv if isinstance(m, dict)
            ]
        else:
            # Alpaca / Standard / QA: dima tour wa7ed user -> assistant, ma3andhomch system
            prompt = example.get(self.col_prompt, "")
            if self.format_type == "alpaca" and example.get("input"):
                prompt = str(prompt) + "\n" + str(example.get("input"))
            response = example.get(self.col_response, "")
            return [
                {"role": "user", "content": str(prompt)},
                {"role": "assistant", "content": str(response)},
            ]

    def extract_prompt_response(self, example):
        """
        Tkharej l'premier tour User + premier tour Assistant (yesta3melha l'API
        preview houni fi app.py bech tban bubble prompt/response simple, w
        process_silver() bech tfilter les exemples farghin). Le Gold layer el
        7a9i9i (process_gold) yesta3mel extract_messages() el kemla — system
        prompt w kol les tours, mahich ken el premier wa7ed.
        """
        messages = self.extract_messages(example)
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        assistant_msgs = [m["content"] for m in messages if m["role"] == "assistant"]
        prompt = user_msgs[0] if user_msgs else ""
        response = assistant_msgs[0] if assistant_msgs else ""
        return prompt, response

    def process_silver(self, dataset):
        print("🧼 Silver layer: Cleaning Text & Filtering empty prompts...")
        
        def filter_empty(example):
            prompt, response = self.extract_prompt_response(example)
            return bool(prompt and str(prompt).strip() and response and str(response).strip())
            
        return dataset.filter(filter_empty)

    def process_gold(self, dataset):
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
        raw_data = self.load_data(dataset_path)
        val_size = self.dataset_config.get("val_size", 300)
        
        splits = raw_data["train"].train_test_split(test_size=val_size, seed=42)
        train_data = splits["train"]
        val_data = splits["test"]
        
        train_silver = self.process_silver(train_data)
        val_silver = self.process_silver(val_data)
        
        train_gold = self.process_gold(train_silver)
        val_gold = self.process_gold(val_silver)
        
        return {
            "raw": {"train": raw_data["train"], "test": raw_data["test"]},
            "silver": {"train": train_silver, "val": val_silver},
            "gold": {"train": train_gold, "val": val_gold}
        }