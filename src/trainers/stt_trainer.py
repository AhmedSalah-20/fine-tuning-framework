# src/trainers/stt_trainer.py
#
# Phase 2 diff against your real uploaded file — this is the refactor CLAUDE.md
# §2/§6 flagged as still outstanding: STTTrainer was a standalone class, not
# extending BaseTrainer. What had to change to make that work cleanly:
#
#   1. Model loading moved OUT of __init__ and INTO load_model(). Your original
#      __init__ downloaded/loaded the Whisper model the instant STTTrainer(config)
#      was constructed — before BaseTrainer's ABC contract expects any loading to
#      happen (load_model() is meant to be an explicit, separate step, matching
#      how LLMTrainer is actually used: trainer = LLMTrainer(cfg); trainer.load_model()).
#      This was also *why* it couldn't extend BaseTrainer before: __init__ doing
#      the loading bypassed the abstract load_model() entirely.
#   2. save_model(output_path) added — it didn't exist at all before. BaseTrainer
#      declares it @abstractmethod, so Python would refuse to instantiate
#      STTTrainer without it (TypeError: Can't instantiate abstract class...).
#   3. train()'s `processor` parameter dropped — it's now loaded in load_model()
#      as self.processor instead, so train(self, train_dataset, eval_dataset)
#      matches BaseTrainer's abstract signature exactly. If your Phase 3
#      orchestration already builds/reuses a processor elsewhere (e.g. from the
#      pipeline's feature-extraction step) and you'd rather inject it, flag it —
#      easy to revert.
#   4. Quantization: was passing load_in_4bit=<bool> directly to from_pretrained()
#      — the old/deprecated bitsandbytes integration style. Now uses
#      BaseTrainer.build_quantization_config() -> quantization_config=, matching
#      LLMTrainer and matching current transformers/bitsandbytes practice.
#   5. setup_peft() now delegates to the shared BaseTrainer.apply_lora() instead
#      of rebuilding LoraConfig + prepare_model_for_kbit_training + get_peft_model
#      inline — this was the exact logic LLMTrainer used to duplicate too, with
#      different (broken) config key names. One implementation now, in
#      config_manager.py, used by both.
#
# NOT changed, on purpose (out of scope for this pass, flagging instead of
# silently touching):
#   - evaluation_strategy=train_cfg["evaluation_strategy"]: newer transformers
#     versions renamed this to eval_strategy (with a deprecation path before
#     outright removal in some versions). Left as-is since it depends on your
#     installed transformers version and isn't part of the LoRA/config-wiring
#     task — if you hit a deprecation warning or TypeError here, that's the fix.
#   - task_type="SEQ_2_SEQ_LM" for the Whisper LoraConfig: your existing choice,
#     preserved. See BaseTrainer._lora_task_type()'s docstring for the caveat
#     that HF's own reference Whisper-LoRA example omits task_type entirely.

from src.base.base_trainer import BaseTrainer

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)

import evaluate

class STTTrainer(BaseTrainer):
    """Fine-tuning engine pour STT (Whisper) - hérite de BaseTrainer"""

    def __init__(self, config):
        super().__init__(config)
        self.processor = None

    def _lora_task_type(self):
        # Existing choice, kept as-is — see file header note.
        return "SEQ_2_SEQ_LM"

    # ===================================
    # load_model — NEW split out of __init__, see file header point 1
    # ===================================
    def load_model(self):
        model_cfg = self.config["model"]
        print(f"📥 Chargement: {model_cfg['model_id']}")

        quant_cfg = self.build_quantization_config()
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_cfg["model_id"],
            quantization_config=quant_cfg,
            # NEW: model.use_flash_attention_2 wasn't in stt_config.yaml at
            # all before this pass — see the yaml diff.
            attn_implementation="flash_attention_2" if model_cfg.get("use_flash_attention_2") else None,
        )

        self.processor = WhisperProcessor.from_pretrained(
            model_cfg["model_id"],
            language=model_cfg.get("language"),
            task=model_cfg.get("task"),
        )
        print(f"✅ Modèle + processor chargés")

    # ===================================
    # LoRA — CHANGED: delegates to the shared BaseTrainer.apply_lora()
    # ===================================
    def setup_peft(self):
        peft_cfg = self.config["peft"]
        if peft_cfg.get("use_lora", False):
            self.model = self.apply_lora(self.model)

    # ===================================
    # Metrics — unchanged
    # ===================================
    def compute_metrics(self, pred):
        wer_metric = evaluate.load("wer")
        predictions = pred.predictions
        labels = pred.label_ids

        decoded_preds = self.processor.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.processor.batch_decode(labels, skip_special_tokens=True)

        wer = wer_metric.compute(predictions=decoded_preds, references=decoded_labels)
        return {"wer": wer}

    # ===================================
    # TRAIN — CHANGED: dropped `processor` param, see file header point 3
    # ===================================
    def train(self, train_dataset, eval_dataset):
        if self.model is None:
            raise ValueError("❌ self.load_model() d'abord!")

        self.setup_peft()

        train_cfg = self.config["training"]

        args = Seq2SeqTrainingArguments(
            output_dir=train_cfg["output_dir"],
            num_train_epochs=train_cfg["num_train_epochs"],
            per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
            gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
            learning_rate=train_cfg["learning_rate"],
            warmup_steps=train_cfg["warmup_steps"],
            fp16=train_cfg["fp16"],
            # NEW: bf16 wasn't read at all before (the key didn't exist in
            # stt_config.yaml yet either — see the yaml diff). .get() with a
            # False fallback since older snapshots/configs won't have it.
            bf16=bool(train_cfg.get("bf16", False)),
            evaluation_strategy=train_cfg["evaluation_strategy"],
            eval_steps=train_cfg["eval_steps"],
            save_steps=train_cfg["save_steps"],
            logging_steps=train_cfg["logging_steps"],
            predict_with_generate=True,
            load_best_model_at_end=True,
            metric_for_best_model="wer",
            greater_is_better=False,
            # NEW: wasn't set at all before — training.gradient_checkpointing
            # wasn't in stt_config.yaml either, see the yaml diff.
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        )

        data_collator = DataCollatorForSeq2Seq(tokenizer=self.processor.tokenizer, model=self.model)

        trainer = Seq2SeqTrainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )

        trainer.train()
        return trainer

    # ===================================
    # save_model — NEW, see file header point 2. Required now that
    # STTTrainer extends BaseTrainer (save_model is @abstractmethod);
    # didn't exist at all before since the standalone class never needed it.
    # ===================================
    def save_model(self, output_path):
        if self.model is None or self.processor is None:
            raise ValueError("❌ Modèle pas chargé")
        print(f"💾 Saving: {output_path}")
        self.model.save_pretrained(output_path)
        self.processor.save_pretrained(output_path)
        print("✅ Done!")