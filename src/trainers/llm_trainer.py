# src/trainers/llm_trainer.py
#
# Phase 2 diff against your real uploaded file — the important fix first:
#
# YOUR ORIGINAL CODE READ CONFIG KEYS THAT DON'T EXIST IN llm_config.yaml.
#   self.config['lora']                  -> llm_config.yaml has 'peft', not 'lora'
#   lora_cfg['r'] / ['alpha'] / ['dropout']  -> yaml has 'lora_r' / 'lora_alpha' / 'lora_dropout'
#   train_cfg['batch_size']              -> yaml has 'per_device_train_batch_size'
#   train_cfg['epochs']                  -> yaml has 'num_train_epochs'
# If LLMTrainer(llm_config) were ever called with the actual yaml-loaded dict
# (as opposed to a hand-built test dict with different key names), _get_lora_config()
# would KeyError('lora') the instant train() ran. This is fixed below by reading
# the real keys, and by moving the construction into BaseTrainer's shared
# build_lora_config()/build_quantization_config() (also used by STTTrainer now)
# so this class of bug can't reappear independently in each trainer.

from src.base.base_trainer import BaseTrainer
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from peft import TaskType


class LLMTrainer(BaseTrainer):
    """Fine-tuning engine pour LLM - hérite de BaseTrainer"""

    def __init__(self, config):
        super().__init__(config)
        self.tokenizer = None

    def _lora_task_type(self):
        return TaskType.CAUSAL_LM

    def _setup_environment(self):
        """🔥 Configure l'environnement GPU"""
        # CHANGED (2026-08-11): CUDA_VISIBLE_DEVICES="0" only forced when NOT
        # using a distributed strategy. Real, concrete reason: leaving this
        # hardcoded unconditionally would silently restrict DeepSpeed/FSDP to
        # 1 GPU even on real multi-GPU hardware (e.g. Kaggle's 2x T4),
        # defeating the entire point of adding them — a "multi-GPU ready"
        # claim that's quietly false the moment someone actually tries it.
        distributed_cfg = self.config.get("distributed") or {}
        if not distributed_cfg.get("strategy"):
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        torch.cuda.empty_cache()
        print(f"✅ GPU: {torch.cuda.get_device_name(0) if self.device == 'cuda' else 'CPU'}")

    def load_model(self):
        """📥 Charge le modèle en 4-bit (économe en RAM)"""
        self._setup_environment()

        model_cfg = self.config["model"]
        print(f"📥 Chargement: {model_cfg['model_id']}")

        # CHANGED: was a private _load_quantization_config() with a hardcoded
        # nf4/float16 recipe, applied unconditionally. Now shared with
        # STTTrainer via BaseTrainer.build_quantization_config(), and actually
        # driven by peft.use_4bit — if you ever flip that off (e.g. testing
        # full fp16 fine-tuning), this now correctly returns None instead of
        # quantizing anyway.
        bnb_config = self.build_quantization_config()

        # FIXED 2026-07-28 — même correctif défensif que stt_trainer.py: on ne
        # construit le kwarg attn_implementation QUE s'il est demandé, au lieu
        # de le passer explicitement à None. Sur Whisper ce motif provoquait un
        # TypeError dur; AutoModelForCausalLM le tolère aujourd'hui, mais ça
        # dépend de la version de transformers (jamais pinnée, CLAUDE.md §2) —
        # autant ne pas laisser une deuxième occurrence de la même mine.
        from_pretrained_kwargs = {
            "quantization_config": bnb_config,
            "torch_dtype": torch.float16,
            "trust_remote_code": model_cfg.get("trust_remote_code", True),
        }
        # CHANGED (2026-08-11): device_map={"": 0} only set when NOT using a
        # distributed strategy — same reasoning as _setup_environment() above.
        # DeepSpeed (ZeRO-3 in particular) and FSDP manage device placement
        # themselves during initialization; an explicit device_map here would
        # pin the whole model to GPU 0 regardless, silently defeating sharding.
        distributed_cfg = self.config.get("distributed") or {}
        if not distributed_cfg.get("strategy"):
            from_pretrained_kwargs["device_map"] = {"": 0}
        if model_cfg.get("use_flash_attention_2"):
            from_pretrained_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_cfg["model_id"],
            **from_pretrained_kwargs,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_id"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"✅ Modèle chargé")

    def _get_training_arguments(self):
        """📊 Configure les arguments de training"""
        train_cfg = self.config["training"]

        return TrainingArguments(
            output_dir=train_cfg["output_dir"],
            learning_rate=float(train_cfg["learning_rate"]),
            # FIXED: were train_cfg['batch_size'] / train_cfg['epochs'] — real
            # KeyError against llm_config.yaml, see file header.
            per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
            num_train_epochs=int(train_cfg["num_train_epochs"]),
            save_steps=int(train_cfg["save_steps"]),
            eval_steps=int(train_cfg.get("eval_steps", train_cfg["save_steps"])),
            logging_steps=int(train_cfg["logging_steps"]),
            optim="paged_adamw_32bit",
            # CHANGED: was hardcoded fp16=False, bf16=False regardless of what
            # llm_config.yaml says (it currently says fp16: true). This is a
            # REAL BEHAVIOR CHANGE from what was running before, not just a
            # wiring cleanup — confirm you want fp16 on before your next real
            # run. 4-bit + fp16 loss-scaling issues are a known QLoRA footgun;
            # bf16 is usually the safer choice on Ampere+ (RTX 3000-series or
            # newer) if your GPU supports it — flip fp16: false / bf16: true
            # in the yaml if so.
            fp16=bool(train_cfg.get("fp16", True)),
            bf16=bool(train_cfg.get("bf16", False)),
            # FIXED 2026-07-28 — était `eval_strategy="steps"`, en dur, ET sous
            # un nom différent de stt_trainer.py. `eval_strategy` n'existe
            # qu'à partir de transformers 4.41; `evaluation_strategy` marche
            # avant ET après (déprécié seulement). stt_trainer.py utilise
            # `evaluation_strategy` et a tourné pour de vrai sur ta version
            # installée — donc c'est la seule des deux orthographes qui est
            # PROUVÉE ici. On s'aligne dessus, et on lit la valeur du yaml au
            # lieu de la figer.
            evaluation_strategy=train_cfg.get("evaluation_strategy", "steps"),
            # FIXED 2026-07-28 — les 7 clés ci-dessous existent toutes dans
            # llm_config.yaml ET sont exposées par TRAINING_SCHEMA dans l'UI,
            # mais aucune n'était lue: les modifier depuis l'onglet LoRA &
            # Quantization n'avait strictement aucun effet sur l'entraînement.
            # Même famille de bug que le clobber d'apply_environment() —
            # config présente, snapshot correct, trainer qui l'ignore.
            per_device_eval_batch_size=int(train_cfg.get(
                "per_device_eval_batch_size", train_cfg["per_device_train_batch_size"])),
            warmup_ratio=float(train_cfg.get("warmup_ratio", 0.0)),
            lr_scheduler_type=train_cfg.get("lr_scheduler_type", "linear"),
            save_total_limit=int(train_cfg["save_total_limit"]) if train_cfg.get("save_total_limit") else None,
            load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", False)),
            metric_for_best_model=train_cfg.get("metric_for_best_model", "eval_loss"),
            greater_is_better=bool(train_cfg.get("greater_is_better", False)),
            report_to="none",
            remove_unused_columns=True,
            dataloader_pin_memory=True,
            max_grad_norm=1.0,
            # CHANGED: was hardcoded True unconditionally — now the actual
            # toggle from the LoRA & Quantization tab / llm_config.yaml.
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
            # FIXED 2026-07-28 — cause du warning "None of the inputs have
            # requires_grad=True. Gradients will be None" vu pendant le run STT.
            # Avec le checkpointing REENTRANT (le défaut), PyTorch exige qu'au
            # moins UNE entrée du segment checkpointé ait requires_grad=True,
            # sinon il saute purement et simplement le backward de ce segment —
            # les params LoRA À L'INTÉRIEUR ne reçoivent AUCUN gradient.
            # prepare_model_for_kbit_training() appelle bien
            # enable_input_require_grads(), mais ça n'accroche que
            # get_input_embeddings() — donc l'ENCODEUR Whisper (qui prend
            # input_features via un stack conv, pas des embeddings) reste
            # non couvert. use_reentrant=False n'a pas cette contrainte.
            gradient_checkpointing_kwargs={"use_reentrant": False},
            # NEW (Phase 6, 2026-08-11): {} unless self.config['distributed']
            # sets a strategy — zero effect on existing behaviour by default.
            # See distributed_training.py's header for the honest scope of
            # what this actually proves vs. what still needs real multi-GPU
            # hardware to validate.
            **self.build_distributed_kwargs(),
        )

    def train(self, train_dataset, eval_dataset):
        """🚀 Lance le fine-tuning"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("❌ engine.load_model() d'abord!")

        print("=" * 70)
        print("🔥 LANCEMENT DU FINE-TUNING")
        print("=" * 70)

        training_args = self._get_training_arguments()
        # FIXED: was self.config['lora'] via a bespoke _get_lora_config() —
        # 'lora' doesn't exist in llm_config.yaml, it's 'peft'. Now shared
        # with STTTrainer via BaseTrainer.build_lora_config().
        #
        # NOTE: SFTTrainer wraps the model with this LoraConfig INTERNALLY via
        # peft_config= below. Do NOT also call self.apply_lora(self.model)
        # here — that would wrap it twice.
        lora_config = self.build_lora_config()

        print("🔥 SFTTrainer...")

        # FIXED 2026-07-28 — SFTTrainer était construit SANS dataset_text_field
        # ni max_seq_length. Sans l'un des deux (dataset_text_field ou
        # formatting_func), TRL ne peut pas savoir quelle colonne contient le
        # texte et lève "You need to pass a `dataset_text_field` or
        # `formatting_func`" — le Gold LLM est du TEXTE (ChatML), pas des
        # tokens (CLAUDE.md §5), donc ce chemin n'est pas contournable.
        # max_seq_length: 2048 était lui aussi une clé morte dans le yaml.
        text_field = self.config["dataset"].get("text_field", "text_formatted")
        if hasattr(train_dataset, "column_names") and text_field not in train_dataset.column_names:
            # Erreur explicite plutôt qu'un message TRL cryptique — même style
            # de validation que celle que stt_pipeline.py fait déjà sur ses
            # colonnes configurées.
            raise ValueError(
                f"dataset.text_field='{text_field}' introuvable dans le Gold dataset. "
                f"Colonnes réelles: {list(train_dataset.column_names)}. "
                f"Corrige `dataset.text_field` dans llm_config.yaml."
            )

        trainer = SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=lora_config,
            args=training_args,
            dataset_text_field=text_field,
            max_seq_length=int(self.config["dataset"].get("max_seq_length", 2048)),
            callbacks=getattr(self, "callbacks", None) or None,   # <-- Phase 3
        )

        print("🚀 Training...")
        trainer.train()

        print("=" * 70)
        print("✅ FINE-TUNING TERMINÉ!")
        print("=" * 70)

        return trainer

    def save_model(self, output_path):
        """💾 Sauvegarde le modèle et tokenizer"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("❌ Modèle pas chargé")

        print(f"💾 Saving: {output_path}")
        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        print(f"✅ Done!")

    def inference(self, text):
        """💬 Inférence - génère du texte"""
        from transformers import pipeline

        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.device == "cuda" else -1,
        )

        result = pipe(text, max_length=100)
        return result[0]["generated_text"]