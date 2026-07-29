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

import os
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

import evaluate


# =============================================================================
# FIXED — crash réel: "You should supply an encoding... that includes
# input_ids, but you provided ['labels']". DataCollatorForSeq2Seq est conçu
# pour du texte->texte (attend input_ids) — il ne sait pas gérer
# input_features (spectrogramme audio) + labels séparément, ce que Whisper
# exige. Motif standard vérifié contre le blog officiel HF "Fine-Tune
# Whisper For Multilingual ASR" (huggingface.co/blog/fine-tune-whisper) —
# pas improvisé.
# =============================================================================
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], "torch.Tensor"]]]) -> Dict[str, "torch.Tensor"]:
        # input_features: déjà à taille fixe (log-mel, 30s) — juste besoin
        # d'être convertis en tenseurs batchés, pas de vrai padding ici.
        # C'est le feature extractor qui gère ça, PAS le tokenizer.
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        # labels: longueur variable — vrai padding nécessaire, via le
        # tokenizer. Le wrap en {"input_ids": ...} est OBLIGATOIRE: c'est
        # précisément le nom de clé que tokenizer.pad() exige — l'ancien
        # DataCollatorForSeq2Seq ne faisait jamais ce wrap.
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # -100 = ignoré par la cross-entropy sur les positions de padding.
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # Le decoder_start_token_id est déjà réinjecté automatiquement au
        # forward pass — s'il a AUSSI été tokenizé en amont dans labels, on
        # le retire ici pour éviter un double bos token.
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


class STTTrainer(BaseTrainer):
    """Fine-tuning engine pour STT (Whisper) - hérite de BaseTrainer"""

    def __init__(self, config):
        super().__init__(config)
        self.processor = None

    def _lora_task_type(self):
        # FIXED — cause réelle du TypeError "WhisperForConditionalGeneration.
        # forward() got an unexpected keyword argument 'input_ids'".
        #
        # Avec task_type="SEQ_2_SEQ_LM", PEFT wrappe le modèle dans
        # PeftModelForSeq2SeqLM, dont le forward() fait littéralement:
        #     return self.base_model(input_ids=input_ids, attention_mask=..., ...)
        # Il passe donc input_ids= EXPLICITEMENT (même à None) — c'est correct
        # pour du texte->texte (T5/BART: l'encodeur prend des input_ids), mais
        # Whisper est speech->texte: son encodeur prend input_features
        # (spectrogramme log-mel), et son forward() n'accepte pas input_ids
        # du tout. D'où le TypeError.
        #
        # task_type=None -> PEFT utilise le PeftModel générique, dont le
        # forward() est un simple passthrough (*args, **kwargs): seul ce qu'on
        # envoie vraiment arrive au modèle. C'est ce que fait le notebook de
        # référence PEFT pour Whisper (LoraConfig sans task_type) — caveat déjà
        # documenté dans config_manager.py's LORA_TASK_TYPE, confirmé ici.
        #
        # ⚠️ Miroir nécessaire: LORA_TASK_TYPE["stt"] dans
        # src/base/config_manager.py doit passer à None aussi, sinon la
        # validation côté API et l'entraînement construisent deux LoraConfig
        # différentes (exactement la classe de drift que §9 interdit).
        return None

    # ===================================
    # NEW — même pattern que LLMTrainer._setup_environment(), qui n'avait
    # jamais d'équivalent ici. expandable_segments:True aide l'allocateur CUDA
    # à éviter les échecs d'allocation par fragmentation — plus sensible sur
    # une carte 3 Go que sur une carte avec de la marge.
    # ===================================
    def _setup_environment(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        torch.cuda.empty_cache()
        print(f"✅ GPU: {torch.cuda.get_device_name(0) if self.device == 'cuda' else 'CPU'}")

    # ===================================
    # load_model — NEW split out of __init__, see file header point 1
    # ===================================
    def load_model(self):
        self._setup_environment()
        model_cfg = self.config["model"]
        print(f"📥 Chargement: {model_cfg['model_id']}")

        quant_cfg = self.build_quantization_config()

        # FIXED — crash réel confirmé par le traceback: passer
        # attn_implementation=None EXPLICITEMENT (l'ancien ternaire) fait
        # planter WhisperForConditionalGeneration.__init__() sur ta version de
        # transformers — "unexpected keyword argument 'attn_implementation'".
        # Motif connu, pas spécifique à ce projet (mêmes symptômes sur
        # LlamaForCausalLM/LlavaLlamaForCausalLM selon la version installée —
        # cf. CLAUDE.md §2: transformers/peft/trl jamais pinnés). Le kwarg
        # n'est problématique QUE quand il est présent, valeur None comprise
        # — donc on ne le construit plus du tout si Flash Attention n'est pas
        # demandé, au lieu de le passer explicitement à None.
        from_pretrained_kwargs = {"quantization_config": quant_cfg}
        if model_cfg.get("use_flash_attention_2"):
            from_pretrained_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_cfg["model_id"],
            **from_pretrained_kwargs,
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
            # FIXED — vraie cause du KeyError: 'input_features'. Le dataset
            # Gold est correct (vérifié: input_features + labels bien présents
            # sur disque). Mais Trainer, avec remove_unused_columns=True (le
            # défaut, jamais désactivé ici — contrairement à llm_trainer.py
            # qui l'a déjà), inspecte la signature forward() du modèle pour
            # décider quelles colonnes garder. Une fois le modèle wrappé LoRA
            # (PeftModel), cette introspection ne voit plus une signature
            # nommée proprement — donc Trainer ne peut plus confirmer que
            # input_features est utilisé, et le retire AVANT même que le
            # collator le voie. Motif confirmé par le forum HF officiel
            # (RemoveColumnsCollator), pas une supposition isolée.
            remove_unused_columns=False,
            # NEW: wasn't set at all before — training.gradient_checkpointing
            # wasn't in stt_config.yaml either, see the yaml diff.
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
        )

        data_collator = DataCollatorSpeechSeq2SeqWithPadding(
            processor=self.processor,
            decoder_start_token_id=self.model.config.decoder_start_token_id,
        )

        trainer = Seq2SeqTrainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=getattr(self, "callbacks", None) or None,   # <-- Phase 3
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