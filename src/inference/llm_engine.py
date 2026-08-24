# src/inference/llm_engine.py
#
# NEW (§5.6, 2026-08-XX) — real LLM inference, backing the new /api/llm/chat
# route in app.py (nothing existed there before, not even a stub, unlike
# STT/TTS). Grounded in llm_trainer.py's real, uploaded source — NOT
# llm_pipeline.py's gold() method, which actually builds the training text
# and which this project doesn't have in this session. See generate_reply()'s
# docstring for exactly what that means for how much to trust this.
#
# ⚠️ model_id / use_4bit are OVERRIDABLE, not just read from llm_config.yaml
# — CONFIRMED, not guessed: llm_config.yaml's real model_id is
# Qwen/Qwen2.5-7B-Instruct, the Kaggle-scale default, same category of
# problem Chatterbox already taught this project about. app.py passes an
# explicit small model_id for local inference instead of trusting the
# training-scale config blindly. Real, honest consequence of that override:
# if the actual trained LLM adapter was fine-tuned against the 7B model, it
# will NOT load onto a small local stand-in — LoRA shapes are tied to a
# specific base model's architecture. Check the real adapter's
# adapter_config.json -> base_model_name_or_path once its path is known;
# that's the authoritative answer, not a guess.
#
# ⚠️ adapter_path is NOT filled in with a real value here — same situation as
# STTEngine. load() warns loudly every time this is still None, on purpose.

from pathlib import Path
from typing import Optional

from src.inference.base_engine import BaseEngine


class LLMEngine(BaseEngine):
    """Wraps the LLM for chat-style generation. Reuses
    config_manager.py's build_quantization_config_from_dict() directly (a
    standalone function, not BaseTrainer itself — see base_engine.py's
    header for why this class tree stays separate from BaseTrainer) IF
    peft.use_4bit is set — matters if this project's real model_id turns
    out to be a Kaggle-scale one rather than a small local one; see the
    warning about this in the chat this file shipped with."""

    def __init__(
        self,
        config: dict,
        model_id: Optional[str] = None,
        use_4bit: Optional[bool] = None,
        adapter_path: Optional[str] = None,
        device: str = "auto",
    ):
        super().__init__(device=device)
        self.config = config
        self.model_id_override = model_id
        self.use_4bit_override = use_4bit  # None = "read from config, same as training"
        self.adapter_path = adapter_path
        self.tokenizer = None

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_cfg = self.config.get("model", {})
        model_id = self.model_id_override or model_cfg.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct")
        print(f"Loading LLM base model: {model_id} (device={self.device})", flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        peft_cfg = self.config.get("peft", {})
        if self.use_4bit_override is not None:
            use_4bit = self.use_4bit_override and self.device == "cuda"
        else:
            use_4bit = bool(peft_cfg.get("use_4bit")) and self.device == "cuda"

        if use_4bit:
            from src.base.config_manager import build_quantization_config_from_dict
            # FIXED (2026-08-24): build_quantization_config_from_dict() does
            # its OWN separate peft_cfg.get("use_4bit") check internally --
            # redundant with, and silently overridden by, the resolved
            # `use_4bit` above whenever self.use_4bit_override was used with
            # an otherwise-empty/self.config-less peft_cfg (e.g. a bare
            # LLMEngine({}, use_4bit=True, device="cuda") call). Real,
            # confirmed crash: the inner check saw peft_cfg.get("use_4bit")
            # as falsy, returned bnb_config=None, and the 7B model loaded in
            # full fp16 (~14GB) instead of 4-bit (~5.5GB) -- a real CUDA OOM
            # on a 16GB T4, not a capacity problem. Passing the ALREADY-
            # resolved use_4bit through explicitly keeps the two checks from
            # disagreeing, regardless of what peft_cfg itself contains.
            bnb_config = build_quantization_config_from_dict(
                {**peft_cfg, "use_4bit": True},
                bf16=bool(self.config.get("training", {}).get("bf16")),
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb_config, device_map={"": 0},
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)

        if self.adapter_path and Path(self.adapter_path).exists():
            from peft import PeftModel
            print(f"Loading trained LLM adapter from {self.adapter_path}", flush=True)
            model = PeftModel.from_pretrained(model, self.adapter_path)
        elif self.adapter_path:
            print(f"⚠️ adapter_path={self.adapter_path!r} given but doesn't exist on disk — "
                  f"using the UNTRAINED base model. Check the path.", flush=True)
        else:
            print("⚠️ No adapter_path given — using the UNTRAINED base LLM, "
                  "not Phase 3's trained one. Pass the real saved adapter path once confirmed.",
                  flush=True)

        model.eval()
        self.model = model
        print(f"✅ LLM model ready (device={self.device})", flush=True)

    def generate_reply(
        self,
        user_text: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        ⚠️ HIGH CONFIDENCE, NOT DIRECTLY CONFIRMED — see the file header.
        llm_trainer.py's own comments confirm training used a single
        ChatML-formatted text column; apply_chat_template() is the standard
        way that gets built for a Qwen-family model, and it's what this
        does. The exact template construction lives in llm_pipeline.py's
        gold() method, which this project doesn't have in this session —
        that's the real source of truth if replies come back oddly
        formatted, not a guess to keep iterating on blind. Every call
        prints the exact prompt sent, specifically so a mismatch is
        immediately visible in the server log rather than silently wrong.
        """
        self.ensure_loaded()
        import torch

        messages = [{"role": "user", "content": user_text}]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        print(f"[LLM prompt sent]: {prompt!r}", flush=True)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                # ADDED (2026-08-XX) — the original call had no repetition
                # guard at all. Real, observed failure mode on a real run:
                # coherent opening, then degenerating into one token
                # repeated dozens of times for the rest of the generation.
                # Classic missing-repetition-penalty symptom on a small
                # model sampling for a long stretch, not a training issue.
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Slice off the input prompt tokens — otherwise the reply includes
        # the whole prompt echoed back, not just the new generation.
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return reply.strip()