# src/trainers/speecht5_trainer.py
#
# REAL IMPLEMENTATION (2026-08-12) — replaces the NotImplementedError
# placeholder. Every design choice below is grounded in HuggingFace's own
# official sources, confirmed via direct search before writing any code,
# not assumed from general training-data knowledge:
#   - "you can currently fine-tune SpeechT5 only" (official transformers
#     TTS task docs) — confirms this is the right, well-supported
#     architecture to build first, ahead of Qwen3-TTS.
#   - Fine-tuning uses Seq2SeqTrainer (HF's own audio course, and an
#     academic paper doing exactly this) — same trainer family STT already
#     proves works, matching this file's own earlier research notes.
#   - The collator pattern below (processor.pad(), -100 masking,
#     reduction_factor truncation) is the exact, real implementation from
#     a HuggingFace GitHub issue discussing this specific collator — not
#     reconstructed from memory.
#   - Confirmed model defaults: num_mel_bins=80, reduction_factor=2,
#     pad_token_id=1, bos_token_id=0, eos_token_id=2,
#     decoder_start_token_id=2 (official model docs).
#
# ⚠️ HONEST, UNTESTED ASSUMPTIONS — flagged here, not hidden:
#   - Vocabulary extension adds the WHOLE Arabic Unicode block (0x0600-
#     0x06FF, ~256 chars) unconditionally at load_model() time, not just
#     the characters that actually appear in the training data. Real
#     reason: train_dataset isn't available yet at this point in the
#     established load_model()-then-train() lifecycle. The ~256-row
#     embedding overhead this adds is tiny relative to the model's overall
#     size — a reasonable trade, not a correctness risk.
#   - Whether English-pretrained x-vector speaker embeddings transfer
#     reasonably to Darija speakers is genuinely untested — HF's own guide
#     flags this same concern for Dutch. Something to listen for at the
#     smoke-test stage, not something to assume either way here.
#   - requires the `speechbrain` package for x-vector extraction (Gold
#     layer, not this file) — not yet in requirements.txt, add:
#     pip install speechbrain

from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch

from src.base.base_trainer import BaseTrainer


@dataclass
class SpeechT5DataCollator:
    """Exact pattern confirmed from a real HuggingFace GitHub issue
    discussing this specific collator (transformers#28189) — not
    reconstructed from memory. processor.pad() is the processor's own
    built-in padding, not manual padding — same -100 masking convention
    STT's own collator already uses, for the same reason (loss-ignore
    sentinel for padded decoder positions)."""
    processor: Any
    model: Any  # needed for model.config.reduction_factor at collate time

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_ids = [{"input_ids": feature["input_ids"]} for feature in features]
        label_features = [{"input_values": feature["labels"]} for feature in features]

        batch = self.processor.pad(input_ids=input_ids, labels=label_features, return_tensors="pt")

        # -100 = ignored by the loss on padded decoder positions — same
        # convention as STT's own collator, confirmed correct there too.
        batch["labels"] = batch["labels"].masked_fill(
            batch["decoder_attention_mask"].unsqueeze(-1).ne(1), -100
        )
        del batch["decoder_attention_mask"]

        # reduction_factor=2 by default (confirmed model default) — the
        # decoder predicts 2 mel frames per step, so target length must be
        # a multiple of it. Confirmed real pattern, not a guess.
        reduction_factor = getattr(self.model.config, "reduction_factor", 1)
        if reduction_factor > 1:
            target_lengths = torch.tensor([len(f["input_values"]) for f in label_features])
            target_lengths = target_lengths.new(
                [length - length % reduction_factor for length in target_lengths]
            )
            max_length = max(target_lengths)
            batch["labels"] = batch["labels"][:, :max_length]

        batch["speaker_embeddings"] = torch.tensor(
            [feature["speaker_embeddings"] for feature in features]
        )
        return batch


class SpeechT5Trainer(BaseTrainer):
    """Real SpeechT5 fine-tuning via Seq2SeqTrainer — same trainer family
    STT already proves works, confirmed as the correct choice for SpeechT5
    specifically (HF's own audio course, an academic paper doing this
    exact fine-tune)."""

    def __init__(self, config):
        super().__init__(config)
        self.processor = None
        self.vocoder = None

    def _lora_task_type(self):
        # Same reasoning as STTTrainer's Whisper case: SpeechT5 isn't a
        # standard PEFT task type (not text-only causal/seq2seq) — None
        # means PEFT uses the generic PeftModel, a plain passthrough
        # forward() rather than one that assumes text-only inputs.
        return None

    def _setup_environment(self):
        import os
        distributed_cfg = self.config.get("distributed") or {}
        if not distributed_cfg.get("strategy"):
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        torch.cuda.empty_cache()
        print(f"✅ GPU: {torch.cuda.get_device_name(0) if self.device == 'cuda' else 'CPU'}")

    def load_model(self):
        from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan

        self._setup_environment()
        model_cfg = self.config["model"]
        model_id = model_cfg.get("model_id", "microsoft/speecht5_tts")
        vocoder_id = model_cfg.get("vocoder_id", "microsoft/speecht5_hifigan")
        print(f"📥 Chargement: {model_id}")

        self.processor = SpeechT5Processor.from_pretrained(model_id)

        quant_cfg = self.build_quantization_config()
        from_pretrained_kwargs = {}
        if quant_cfg is not None:
            from_pretrained_kwargs["quantization_config"] = quant_cfg
        self.model = SpeechT5ForTextToSpeech.from_pretrained(model_id, **from_pretrained_kwargs)

        # FIXED (2026-08-18, confirmed real crash, quantization-only):
        # RuntimeError: weight (FloatTensor) != running_mean (HalfTensor)
        # inside speech_decoder_postnet's BatchNorm, "while checking
        # arguments for cudnn_batch_norm". Only ever hit with use_4bit=True
        # — this model has trained successfully many times unquantized on
        # this same card, never hitting it there. Mechanism: BatchNorm's
        # weight/bias (real nn.Parameters) stayed fp32 — the conventional,
        # numerically-safer choice even under mixed precision — but its
        # running_mean/running_var (buffers, not parameters) got cast down
        # to fp16 somewhere in the quantized-loading path (the
        # low_cpu_mem_usage=True + accelerate dispatch-hook machinery that
        # `quantization_config` triggers — confirmed via accelerate.hooks.
        # new_forward appearing throughout the real traceback). Fix makes
        # the buffers match the parameters, not the reverse — casting
        # BatchNorm down to fp16 would be the numerically worse direction.
        # .float() on the specific submodule only touches that module's own
        # parameters+buffers uniformly; the quantized Linear layers
        # elsewhere in the model are untouched. Applied unconditionally
        # (not gated on use_4bit) since it's a harmless no-op when
        # everything's already fp32-consistent, which is simpler and safer
        # than adding a second conditional path to get subtly out of sync
        # with this one later.
        import torch.nn as nn
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.float()

        # Vocabulary extension for Arabic — confirmed standard pattern for
        # non-English SpeechT5 fine-tunes (this file's own earlier research
        # notes). Whole Arabic Unicode block, unconditionally — see file
        # header for why (train_dataset isn't available yet at this point
        # in the lifecycle). Shared with tts_pipeline.py's _gold_speecht5()
        # via extend_tokenizer_for_arabic() (src/base/text_utils.py) — both
        # MUST produce identical token ids for the same characters (§9).
        from src.base.text_utils import extend_tokenizer_for_arabic
        num_added = extend_tokenizer_for_arabic(self.processor.tokenizer)
        if num_added > 0:
            self.model.resize_token_embeddings(len(self.processor.tokenizer))
            print(f"✅ Extended tokenizer vocabulary with {num_added} Arabic character(s)")

        # use_cache incompatible with gradient checkpointing — confirmed
        # from HF's own official fine-tuning guide, same pattern STT/LLM
        # already apply via gradient_checkpointing_kwargs.
        self.model.config.use_cache = False

        self.model = self.apply_lora(self.model)

        # ⚠️ FIX (review, before first run): apply_lora() freezes everything
        # except target_modules by default. The Arabic vocab extension above
        # added ~256 new rows to embed_tokens (SpeechT5TextEncoderPrenet,
        # confirmed via direct inspection of transformers' own
        # modeling_speecht5.py) that are still randomly initialized. Without
        # this, those rows never get a gradient — training completes with
        # no error, but the model never actually learns the new characters,
        # which is the one thing this fine-tune exists to teach it.
        # Unfreezes the WHOLE embed_tokens tensor (plain autograd can't
        # unfreeze just the new rows), not only the added ones — harmless
        # here: the model isn't being asked to keep synthesizing English,
        # and the layer is tiny next to the LoRA-adapted attention stack.
        unfrozen = 0
        for name, param in self.model.named_parameters():
            if "embed_tokens" in name:
                param.requires_grad = True
                unfrozen += param.numel()
        print(f"✅ Unfroze embed_tokens ({unfrozen} params) so the new Arabic rows can actually train")

        # Vocoder is NOT trained — it's a separate, frozen component that
        # converts mel-spectrogram -> waveform, only needed for inference
        # after training, not for the training loop itself. Loaded here so
        # it's available immediately after load_model() without a second
        # download step at inference time.
        self.vocoder = SpeechT5HifiGan.from_pretrained(vocoder_id)

        print(f"✅ Modèle + processor + vocoder chargés")

    def _get_training_arguments(self):
        from transformers import Seq2SeqTrainingArguments

        train_cfg = self.config["training"]

        return Seq2SeqTrainingArguments(
            output_dir=train_cfg["output_dir"],
            num_train_epochs=train_cfg["num_train_epochs"],
            per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
            per_device_eval_batch_size=train_cfg.get(
                "per_device_eval_batch_size", train_cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
            learning_rate=train_cfg["learning_rate"],
            warmup_steps=train_cfg.get("warmup_steps", 0),
            fp16=bool(train_cfg.get("fp16", True)) and self.device == "cuda",
            bf16=bool(train_cfg.get("bf16", False)),
            eval_steps=train_cfg["eval_steps"],
            save_steps=train_cfg["save_steps"],
            logging_steps=train_cfg["logging_steps"],
            save_total_limit=int(train_cfg["save_total_limit"]) if train_cfg.get("save_total_limit") else None,
            # Confirmed from HF's own official guide: SpeechT5 fine-tuning
            # tracks loss only, no compute_metrics/predict_with_generate —
            # genuinely simpler than STT's WER computation, not a
            # corner cut here.
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            remove_unused_columns=False,  # same real reason as STT: Trainer's
                                           # column introspection breaks once
                                           # the model is LoRA-wrapped
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            # FIXED (2026-08-18, confirmed via a real 10-trial Optuna
            # sweep): this was never set, so Seq2SeqTrainingArguments fell
            # back to transformers' own hardcoded default (seed=42, every
            # single time — confirmed directly against the real installed
            # source). Trainer.__init__ calls set_seed(self.args.seed)
            # before training starts, fixing data-shuffling order, every
            # dropout mask, and LoRA's own random A-matrix init identically
            # across every sequential launch in a sweep. Combined with
            # LoRA's B-matrix being conventionally zero-init (correct, not
            # a bug), this made step 1 bit-identical across all 10 trials
            # regardless of lora_r/alpha/dropout/learning_rate — real
            # evidence, not theoretical: eval_loss matched to the full 16
            # digits shown across 8+ of 10 trials with learning_rate
            # spanning ~150x. Now reads train_cfg["seed"] if the caller set
            # one (see optuna_runner.py's per-trial injection), falling
            # back to the same 42 as before when it's absent — a single
            # launch or Grid Search cell behaves exactly as it did before
            # this fix; only a caller that explicitly wants variation
            # across sequential launches (Optuna) needs to supply one.
            seed=int(train_cfg.get("seed", 42)),
            **self.build_distributed_kwargs(),
            **self.eval_strategy_kwarg(Seq2SeqTrainingArguments, train_cfg.get("evaluation_strategy", "steps")),
        )

    def train(self, train_dataset, eval_dataset):
        if self.model is None or self.processor is None:
            raise ValueError("❌ self.load_model() d'abord!")

        from transformers import Seq2SeqTrainer

        print("=" * 70)
        print("🔥 LANCEMENT DU FINE-TUNING (SpeechT5)")
        print("=" * 70)

        args = self._get_training_arguments()
        data_collator = SpeechT5DataCollator(processor=self.processor, model=self.model)

        trainer = Seq2SeqTrainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            callbacks=getattr(self, "callbacks", None) or None,
        )

        # FIXED (2026-08-17, confirmed known transformers+peft bug, not a
        # mistake in this file): metric_for_best_model="eval_loss" crashed
        # at the first checkpoint save with KeyError: 'eval_loss' — the
        # eval pass ran for real (eval_runtime/eval_samples_per_second both
        # present) but never produced a loss value, even though training
        # loss computed correctly on the steps just before it. Root cause,
        # confirmed via a real, widely-reported issue
        # (huggingface/peft#1881, cross-referenced by huggingface/
        # transformers#33420 and #38130 — spans transformers 4.38 through
        # 4.51+, including our pinned 4.44.2): Trainer inspects
        # model.forward()'s signature to decide self.can_return_loss, but
        # a PEFT-wrapped model's forward() is a generic
        # def forward(self, *args, **kwargs) passthrough — the real
        # return_loss parameter lives on the wrapped base model, invisible
        # to that inspection, so Trainer silently decides the model can't
        # return a loss during eval and skips computing one entirely.
        # compute_loss() during training doesn't depend on this same
        # introspection, which is exactly why train loss worked while eval
        # loss silently never appeared. Fix is the reporter's own confirmed
        # workaround from that issue, not invented here: force the flag
        # back on after construction, before train() runs.
        trainer.can_return_loss = True

        print("🚀 Training...")
        trainer.train()

        print("=" * 70)
        print("✅ FINE-TUNING TERMINÉ!")
        print("=" * 70)

        return trainer

    def save_model(self, output_path):
        if self.model is None or self.processor is None:
            raise ValueError("❌ Modèle pas chargé")
        print(f"💾 Saving: {output_path}")
        self.model.save_pretrained(output_path)
        self.processor.save_pretrained(output_path)

        # FIXED (OI-46, 2026-08-20): records which TTS architecture this
        # adapter was actually trained for, as a real, explicit fact — not
        # left for tts_service to guess from the adapter's own shape.
        # Same pattern already proven for Gold datasets (gold_metadata.json,
        # §7.12) — a written record, checked before use, not inferred.
        import json
        import os
        with open(os.path.join(output_path, "architecture.json"), "w", encoding="utf-8") as f:
            json.dump({"architecture": "speecht5"}, f)

        print("✅ Done!")

    def inference(self, text: str, speaker_embeddings):
        """Not wired into any route yet — a standalone building block for
        when TTS inference gets extended beyond Chatterbox, matching how
        this file's own placeholder never claimed inference either."""
        if self.model is None or self.processor is None or self.vocoder is None:
            raise ValueError("❌ Modèle pas chargé")
        inputs = self.processor(text=text, return_tensors="pt")
        with torch.no_grad():
            speech = self.model.generate(
                inputs["input_ids"], speaker_embeddings=speaker_embeddings, vocoder=self.vocoder
            )
        return speech