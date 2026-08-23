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

import jiwer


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

        # FIXED (2026-08-22) — real, reproduced-locally crash, found while
        # verifying stt_pipeline.py's new on-disk fp16 cast for
        # input_features (real disk-space fix for whisper-large-v3's 128 mel
        # channels, see that file's own comment): `RuntimeError: Input type
        # (struct c10::Half) and bias type (float) should be the same,
        # thrown inside Whisper's conv1 during Seq2SeqTrainer's eval-time
        # .generate() call specifically — predict_with_generate=True's
        # generation path is NOT wrapped in the same autocast context as the
        # normal train() forward/backward, so a model loaded in fp32 (OI-35)
        # fed fp16 input_features straight from a fp16-on-disk Gold dataset
        # hits a hard, unmanaged dtype mismatch at the very first conv layer.
        # Training steps themselves never hit this (Trainer's own forward
        # pass IS autocast-wrapped) — only eval did, confirmed by the crash
        # landing exactly on the first eval step. Real fix: decouple on-disk
        # storage dtype from what the model actually receives — always cast
        # up to fp32 here, after padding, regardless of whether the Gold
        # dataset stored fp16 (new, disk-efficient) or fp32 (older runs,
        # still supported) input_features. Keeps the real disk-space win from
        # the Gold-side fix while never trusting storage dtype to already
        # match what the model needs.
        batch["input_features"] = batch["input_features"].float()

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
        # CHANGED (2026-08-11): CUDA_VISIBLE_DEVICES="0" only forced when NOT
        # using a distributed strategy — same fix, same reasoning as
        # llm_trainer.py's _setup_environment(). Left unconditional, this
        # would silently restrict DeepSpeed/FSDP to 1 GPU even on real
        # multi-GPU hardware, defeating the entire point of enabling them.
        distributed_cfg = self.config.get("distributed") or {}
        if not distributed_cfg.get("strategy"):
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
        # FIXED (2026-08-22, OI-35) — real, confirmed Kaggle crash, previously
        # only patched at the notebook level (`.float()` after load), never in
        # this file. torch_dtype was never set explicitly here, so the model
        # loaded in whatever dtype its own Hub checkpoint happens to be —
        # worked by luck on whisper-small (an fp32 checkpoint), but
        # whisper-large-v3's checkpoint is natively fp16, and input_features
        # always arrives fp32 through DataCollatorSpeechSeq2SeqWithPadding
        # above — a deterministic crash on the very first conv layer,
        # regardless of hyperparameters. Explicit fp32 here (matching HF's own
        # standard fine-tuning practice: load full-precision weights, let
        # Seq2SeqTrainingArguments(fp16=train_cfg["fp16"]) below handle actual
        # mixed-precision casting during training via autocast) fixes this for
        # every Whisper size, not just the ones that happened to already ship
        # fp32 weights. See CLAUDE.md §9's "Explicit is safer than relying on
        # a checkpoint's own default" convention — this was the exact gap it
        # was written to prevent.
        from_pretrained_kwargs = {"quantization_config": quant_cfg, "torch_dtype": torch.float32}
        if model_cfg.get("use_flash_attention_2"):
            from_pretrained_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_cfg["model_id"],
            **from_pretrained_kwargs,
        )

        # FIXED (2026-08-12) — real gap found reading a completed Kaggle
        # run's own eval warnings, not guessed: "Transcription using a
        # multilingual Whisper will default to language detection... instead
        # of translation to English." The processor below already gets the
        # right language/task from config — but that only controls decoding,
        # not what .generate() itself does during Seq2SeqTrainer's own eval
        # loop. Without this, eval generation auto-detects language per
        # clip — for Tunisian Darija specifically (a dialect, not standard
        # Arabic), a misdetected clip comes back in the wrong language
        # entirely, not just slightly wrong, which inflates WER far more
        # than a genuine transcription error would. Matches the same
        # forcing STTEngine.transcribe() already does correctly for real
        # chatbot inference — this was the one place it was missing.
        self.model.generation_config.language = model_cfg.get("language")
        self.model.generation_config.task = model_cfg.get("task")
        self.model.generation_config.forced_decoder_ids = None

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
        # FIXED (2026-08-11) — real Kaggle crash at step 500:
        # AttributeError: 'DownloadConfig' object has no attribute
        # 'use_auth_token'. evaluate.load("wer") tries to download the
        # metric's loading script via huggingface_hub's cached_path(),
        # which internally references DownloadConfig.use_auth_token — a
        # parameter the pinned evaluate==0.4.1 expects, but Kaggle's own
        # newer, unpinned huggingface_hub already renamed to `token`. Same
        # underlying pattern as the evaluation_strategy and tokenizer
        # crashes before this one. evaluate's "wer" metric is itself just a
        # thin wrapper around jiwer — already a pinned dependency — so
        # calling it directly gives the identical result with no network
        # download and no cross-package version dependency at all, not
        # just a version-pin workaround for yet another package.
        predictions = pred.predictions
        labels = pred.label_ids

        # FIXED (2026-08-11) — real Kaggle crash at step 500 of a later run:
        # OverflowError: out of range integral type conversion attempted.
        # labels still has -100 at every padded position — the standard
        # loss-ignore sentinel DataCollatorSpeechSeq2SeqWithPadding sets
        # above — but -100 isn't a real token id. The underlying Rust
        # tokenizer overflows trying to convert it to an unsigned integer
        # internally. Never hit locally: every earlier test used batches
        # too small/homogeneous to ever need padding in an eval batch: the
        # real, diverse full dataset guarantees different-length
        # transcripts, guaranteeing -100 shows up. Standard fix, same
        # source the data collator above already cites (HF's official
        # Whisper fine-tuning blog): replace -100 back with the real pad
        # token before decoding — -100 was only ever meant for the loss
        # function, never for decoding.
        import numpy as np
        labels = np.where(labels != -100, labels, self.processor.tokenizer.pad_token_id)

        decoded_preds = self.processor.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.processor.batch_decode(labels, skip_special_tokens=True)

        wer = jiwer.wer(decoded_labels, decoded_preds)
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
            # FIXED (2026-08-12) — proactive: llm_trainer.py hit this exact
            # gap for real (KeyError: 'num_train_epochs') the moment a
            # caller tried to use max_steps instead of epochs — same fix
            # applied here before an STT sweep hits it identically.
            num_train_epochs=train_cfg.get("num_train_epochs", 3),
            max_steps=int(train_cfg["max_steps"]) if train_cfg.get("max_steps") else -1,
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
            eval_steps=train_cfg["eval_steps"],
            save_steps=train_cfg["save_steps"],
            logging_steps=train_cfg["logging_steps"],
            predict_with_generate=True,
            # FIXED (2026-08-22) — real, live Kaggle bug: this project never
            # sets report_to here (llm_trainer.py already does, correctly).
            # transformers.Trainer defaults report_to to "all" when unset,
            # auto-detecting every installed reporting integration —
            # including wandb, preinstalled on Kaggle. With no WANDB_API_KEY
            # set, it blocks training entirely on an interactive
            # "wandb: Enter your choice:" prompt. Harmless (if annoying)
            # for an interactive session someone can type an answer into,
            # but fatal for a real `Save & Run All (Commit)` batch run —
            # nobody is there to answer it, so the whole job just hangs
            # until Kaggle kills it, burning the session's quota for
            # nothing. This project already has its own real, working SSE
            # event stream (TrainingProgressCallback/push()) for progress
            # reporting — no reporting integration is ever wanted here.
            report_to="none",
            # FIXED (OI-10): these three were hardcoded Python literals,
            # ignoring whatever TRAINING_SCHEMA's own UI fields sent —
            # changing them from the LoRA & Quantization tab had zero real
            # effect, same dead-key family as §6.1. Defaults below match
            # exactly what was hardcoded before, so behavior is unchanged
            # unless someone actually overrides them. Real, pre-existing
            # constraint this doesn't change either way: HF's Trainer still
            # requires save_steps == eval_steps whenever
            # load_best_model_at_end is True, regardless of where the value
            # came from.
            load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", True)),
            metric_for_best_model=train_cfg.get("metric_for_best_model", "wer"),
            greater_is_better=bool(train_cfg.get("greater_is_better", False)),
            # FIXED (2026-08-11) — real gap found preparing the Kaggle scale-up
            # script: stt_config.yaml has had save_total_limit: 2 the whole
            # time, but this call never read it — every checkpoint was kept
            # forever, unbounded. Same pattern llm_trainer.py already uses
            # correctly for this exact parameter. Matters most on a long
            # Kaggle run specifically: unbounded checkpoints on a 20GB working
            # disk risk killing a session partway through a 12-hour budget.
            save_total_limit=int(train_cfg["save_total_limit"]) if train_cfg.get("save_total_limit") else None,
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
            # NEW (Phase 6, 2026-08-11): {} unless self.config['distributed']
            # sets a strategy — zero effect on existing behaviour by default.
            # Same shared BaseTrainer method LLMTrainer already uses — see
            # distributed_training.py's header for the honest scope of what
            # this proves vs. what still needs real multi-GPU hardware.
            **self.build_distributed_kwargs(),
            # FIXED (2026-08-11) — real Kaggle crash: TypeError:
            # Seq2SeqTrainingArguments.__init__() got an unexpected keyword
            # argument 'evaluation_strategy'. transformers 4.46+ (Kaggle's
            # pre-installed version) removed that name entirely, keeping
            # only eval_strategy. Was a hardcoded evaluation_strategy=...
            # kwarg above this comment — now version-detected instead.
            **self.eval_strategy_kwarg(Seq2SeqTrainingArguments, train_cfg["evaluation_strategy"]),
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

        # FIXED (2026-08-22, OI-32) — same real, confirmed Kaggle bug
        # llm_trainer.py's train() already patches around (see that file's own
        # long comment for the full mechanism): Kaggle's "GPU T4 x2" makes 2
        # real physical GPUs visible, and something in accelerate's own device
        # counting wraps the model in torch.nn.DataParallel at training time
        # regardless of CUDA_VISIBLE_DEVICES/WORLD_SIZE/RANK restrictions set
        # at the top of the notebook — confirmed for STT specifically via a
        # real sweep hitting "ReduceAddCoalesced"/"gather along dimension 0"
        # in its own traceback. Previously only patched at the notebook level,
        # never in this file — ported verbatim (modifying DataParallel's own
        # methods in place, not reassigning torch.nn's reference to the class,
        # since some importers already hold their own reference by the time
        # this runs). This project never wants DataParallel anywhere — real
        # multi-GPU support already exists via distributed_training.py's
        # DeepSpeed/FSDP path — so blocking it unconditionally is safe here
        # exactly as it is in llm_trainer.py.
        def _no_op_dp_init(dp_self, module, device_ids=None, output_device=None, dim=0):
            torch.nn.Module.__init__(dp_self)
            dp_self.module = module

        def _no_op_dp_forward(dp_self, *args, **kwargs):
            return dp_self.module(*args, **kwargs)

        torch.nn.DataParallel.__init__ = _no_op_dp_init
        torch.nn.DataParallel.forward = _no_op_dp_forward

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