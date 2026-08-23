# src/trainers/chatterbox_trainer.py
#
# REAL IMPLEMENTATION — CONFIRMED (CLAUDE.md §10 P5.0 step 3, 2026-08-XX).
# Both gaps flagged in the first-pass version are now closed — not by
# guessing, by reading the actual installed chatterbox-tts==0.1.7 source via
# two rounds of inspect.getsource() run in venv-chatterbox. Every attribute
# name, method signature, and dataclass field referenced below is copied
# from real output, not invented. Where something is still an assumption
# rather than a confirmed fact, it's marked ASSUMPTION below, not silently
# folded in as if it were equally certain.
#
# ⚠️ STILL CANNOT BE PROVEN LOCALLY. Community VRAM figures for fine-tuning
# Chatterbox — LoRA included — converge on ~16-18GB minimum, at/above a
# single Kaggle T4/P100 (16GB) and nowhere near the local GTX 1050 (3GB),
# which already OOM'd on pure inference for this model. Decision unchanged
# from the last pass: this is structured and ready, but the actual proof
# run happens on Kaggle, not here.
#
# --- What got confirmed by direct inspection --------------------------------
# model.t3       -> chatterbox.models.t3.t3.T3            (plain nn.Module,
#                    NOT a transformers.PreTrainedModel — MRO is
#                    (T3, torch.nn.Module, object))
# model.s3gen    -> chatterbox.models.s3gen.s3gen.S3Token2Wav  (frozen)
# model.ve       -> chatterbox.models.voice_encoder.voice_encoder.VoiceEncoder (frozen)
# model.tokenizer -> chatterbox.models.tokenizers.tokenizer.MTLTokenizer
# model.s3gen.tokenizer -> chatterbox.models.s3tokenizer.s3tokenizer.S3Tokenizer
#   (a SEPARATE tokenizer from model.tokenizer — this one turns AUDIO into
#   discrete speech tokens; model.tokenizer turns TEXT into text tokens)
#
# T3.forward() confirmed signature (read directly from t3.py):
#   forward(*, t3_cond: T3Cond, text_tokens: LongTensor, text_token_lens:
#           LongTensor, speech_tokens: LongTensor, speech_token_lens:
#           LongTensor, training=False)
#   -> AttrDict(text_logits, text_latents, speech_logits, speech_latents,
#               hidden_states)
# It's a teacher-forced forward pass: text_tokens AND speech_tokens both go
# IN as full sequences; speech_logits[i] is the model's prediction for
# POSITION i+1, same shape as any autoregressive LM training step (same
# shape llm_trainer.py already proves end-to-end, §7.4). Positions beyond
# each row's real length come back as zeros internally (T3 pre-allocates
# `torch.zeros(...)` and only fills in `[:real_len]`) — loss MUST be sliced
# to `speech_token_lens`, not computed over the full padded width, or it's
# partly loss-on-zeros noise.
#
# model.prepare_conditionals(wav_fpath, exaggeration=0.5) confirmed source:
# loads a reference wav, builds a speaker embedding (via model.ve) and
# optional short "prompt" speech tokens (via model.s3gen.tokenizer), packs
# them into a T3Cond, and stores it as model.conds.t3. Takes NO text
# argument — it's purely "whose voice", independent of what's being said.
# CONFIRMS this only needs to run ONCE per training run, not once per
# example: TunArTTS is a single speaker (CLAUDE.md §11), so one reference
# clip conditions the whole run. See _build_reference_conditioning() below —
# this REUSES Resemble's own method directly rather than reimplementing it,
# deliberately: less surface area for a subtly-wrong reimplementation to
# hide in.
#
# --- What's still an assumption, not a confirmed fact ----------------------
# CONFIRMED (OI-26, 2026-08-23) — max_speech_tokens / S3Tokenizer.forward()'s
# max_len semantics, previously unconfirmed. Read the real installed
# chatterbox-tts source directly (inspect.getsource(S3Tokenizer.forward)):
# its own docstring says "max_len max length to truncate the output
# sequence to", and the actual implementation is a plain silent slice
# (`mel = mel[..., :max_len * 4]`) — no error, no exception, just a quiet
# truncation past the cap. This confirms _prepare_batch()'s existing
# defensive warning below (fires when a clip's real length lands exactly at
# the cap) is the correct, necessary mitigation for a real behavior, not
# overcautious guessing against an unconfirmed one. No code change needed —
# the original mitigation was already right.
# CONFIRMED (OI-26, 2026-08-23) — text_logits WAS a real gap, not a safe
# scope choice. T3's own bundled loss() method (inspect.getsource(T3.loss))
# computes real cross-entropy over BOTH text_logits and speech_logits — the
# upstream authors' own design trains on both. Fixed in _t3_training_step()
# below: both losses now computed and summed (equal weight), using this
# project's own next-token-shift convention rather than T3.loss()'s own
# unshifted alignment (see that method's own docstring/comment for why the
# unshifted version looks like a separate real bug in the upstream package,
# not something to copy).
# ASSUMPTION 3 — S3GEN_SR/S3_SR values. Imported directly from
# chatterbox.mtl_tts where possible (real values, not guessed); falls back
# to 24000/16000 (matching earlier community-research findings, §5.8) ONLY
# if that import path is wrong, with a loud warning either way it happens —
# see the import block below.
#
# --- Why LoRA, and only T3 (unchanged from the first pass) -----------------
# Real, on-topic precedent: a public fine-tune of this exact base model for
# Egyptian Arabic dialect found LoRA alone insufficient for dialect
# adaptation (voice-cloning quality only) and needed deeper unfreezing to
# get real dialect features. Starting with LoRA anyway, deliberately — same
# "prove plumbing before judging quality" order this project already used
# for LLM/STT (§7.1, §7.4). If Darija quality disappoints on a real Kaggle
# run, that precedent's partial-fine-tune unfreeze pattern is the documented
# next move — not implemented here.
#
# target_modules, now REAL (read from t3.named_modules(), not guessed):
# T3's transformer is Llama-style — each layer has self_attn.{q,k,v,o}_proj
# and mlp.{gate,up,down}_proj. Starting scope: attention projections only
# (q_proj/k_proj/v_proj/o_proj) — matches this project's own STT LoRA
# precedent (whisper-small trained on q_proj/v_proj only, §7.1), a proven,
# moderate starting scope. The mlp.*_proj names are confirmed real too, and
# are there to ADD if attention-only LoRA underfits — not included by
# default, to keep the first real attempt small and cheap to iterate on.
#
# --- SSE / TrainingRunner integration (unchanged from the first pass) ------
# chatterbox-tts is its own package, not a transformers model — no
# Seq2SeqTrainer/SFTTrainer here, so training_runner.py's
# TrainingProgressCallback hooks never get called by anything. This class
# reads self.callbacks[0] (set unconditionally by TrainingRunner._attach_
# callback() before train() runs — confirmed by reading _run() directly) and
# calls its .push(event, data) / polls its .stop_event directly, matching
# the exact payload shape _progress()/_numeric() already produce, so the
# existing SSE frontend and metrics_history.jsonl / Benchmarking need ZERO
# changes. Same reason "params" gets pushed manually below — on_train_begin
# never fires here either.
#
# --- Gold-layer scope decision (unchanged from the first pass) -------------
# tts_pipeline.gold() is still NOT touched. This class extracts what T3
# needs lazily, per batch, straight from the raw Gold columns that already
# exist (`audio`, `tgt_text_without_diacritization`) — CLAUDE.md §7.6. No
# caching across epochs. Fine for proving plumbing on a ~3h dataset; revisit
# as a real Gold-layer stage once this runs for real and epoch time matters.
#
# --- Config keys this expects — ADD to tts_config.yaml ---------------------
# peft:
#   use_lora: true
#   use_4bit: false            # unverified for T3, leave off
#   lora_r: 16
#   lora_alpha: 32
#   lora_dropout: 0.05
#   target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]   # NOW REAL
# training:
#   learning_rate: 1.0e-5
#   num_train_epochs: 3
#   per_device_train_batch_size: 1   # _prepare_batch() below only handles
#                                     #   batch_size=1 — see its docstring
#   gradient_accumulation_steps: 8
#   eval_steps: 50
#   logging_steps: 5
#   max_grad_norm: 0.5
#   max_speech_tokens: 750      # NEW — see ASSUMPTION 1 above
#
# --- What save_model() writes (unchanged) -----------------------------------
# A PEFT adapter only (self.t3.save_pretrained(output_path)) — same shape
# STTTrainer already produces, benchmark_service.py needs no changes.
#
# --- Follow-up this file still creates, not yet done ------------------------
# config_manager.py's LORA_TASK_TYPE dict needs a "tts"/chatterbox entry set
# to None, matching _lora_task_type() below (§9's "keep in sync" rule).
# config_manager.py wasn't available to edit directly — small new Open Item
# until it is.

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from src.base.base_trainer import BaseTrainer

try:
    # Real constants from the installed package, not guessed.
    from chatterbox.mtl_tts import S3GEN_SR, S3_SR
except ImportError:
    # Only reached if that import path is wrong for some future version —
    # falls back to the community-research figures (§5.8: 16kHz T3 input,
    # 24kHz vocoder output), not a blind guess. Loud on purpose (see
    # load_model() below, which warns if this branch is hit).
    S3GEN_SR, S3_SR = 24000, 16000
    _SR_IMPORT_FAILED = True
else:
    _SR_IMPORT_FAILED = False


_T3_ATTR_CANDIDATES = ("t3", "T3", "t3_model", "text_to_speech_model")
_S3GEN_ATTR_CANDIDATES = ("s3gen", "S3Gen", "s3gen_model")
_VOICE_ENCODER_ATTR_CANDIDATES = ("ve", "voice_encoder", "spkr_enc", "speaker_encoder")


class ChatterboxTrainer(BaseTrainer):
    """
    Real Chatterbox trainer — LoRA on T3 only, hand-rolled loop. See the
    file header for what's confirmed-via-source vs. still an assumption.
    """

    def __init__(self, config):
        super().__init__(config)
        self._chatterbox_model = None   # the full ChatterboxMultilingualTTS wrapper
        self.t3 = None                  # the specific nn.Module actually trained
        self._t3_cond = None            # built once in train(), reused every step
        self._push = None
        self._stop_event = None
        self._optimizer = None

    # -- BaseTrainer lifecycle -------------------------------------------------

    def load_model(self):
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        except ImportError as exc:
            raise ImportError(
                "chatterbox-tts isn't installed in this environment. It lives in "
                "its own venv-chatterbox (torch==2.6.0, conflicts with this "
                "project's pinned torch==2.5.1 — CLAUDE.md §10 P4.5 / §5.8 "
                "changelog). Run this trainer from venv-chatterbox, not the main "
                "project venv."
            ) from exc

        if _SR_IMPORT_FAILED:
            self._warn(
                "chatterbox.mtl_tts.S3GEN_SR/S3_SR couldn't be imported — using "
                "fallback values 24000/16000 (community-research figures, not "
                "read from your install). Audio resampling may be subtly wrong "
                "if your version differs. Worth a direct check if training "
                "quality looks off."
            )

        self._chatterbox_model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        self.t3 = self._locate_t3(self._chatterbox_model)

        peft_cfg = self.config.get("peft", {})
        if peft_cfg.get("use_lora", True):
            # Reuses BaseTrainer.apply_lora() — the SAME shared method
            # STTTrainer already proves works end-to-end (CLAUDE.md §7.1).
            # _lora_task_type() below returns None, the same fix Whisper
            # needed (PEFT issue #1988, §10 P3 bug 5) — T3 isn't a standard
            # PEFT task type either, and per this file's header, it's a
            # plain nn.Module, not a transformers.PreTrainedModel — the
            # generic (task_type=None) PeftModel path is the one that
            # doesn't assume the latter.
            self.t3 = self.apply_lora(self.t3)
        else:
            for p in self.t3.parameters():
                p.requires_grad = True

        # S3Gen + the voice encoder stay frozen — see file header, "Why
        # LoRA, and only T3."
        for attr_names in (_S3GEN_ATTR_CANDIDATES, _VOICE_ENCODER_ATTR_CANDIDATES):
            if not self._freeze_if_present(self._chatterbox_model, attr_names):
                self._warn(
                    f"couldn't find any of {attr_names} on the loaded model to "
                    f"freeze — verify manually before trusting VRAM numbers."
                )

        self.model = self._chatterbox_model  # BaseTrainer convention

    def train(self, train_dataset, eval_dataset, checkpoint_dir=None):
        """
        checkpoint_dir (OI-27, 2026-08-23): optional — when given, saves a
        REAL rolling checkpoint (overwritten in place at each save point, not
        accumulated as checkpoint-N/ subfolders — this model's adapter is
        small, but an unbounded pile of full checkpoints for a long Kaggle
        run isn't worth the disk cost when the whole point is "don't lose
        everything," not "keep every intermediate state"). Defaults to
        None — a caller that doesn't pass it gets the exact previous
        behavior (save only at the very end, via the caller's own
        save_model() call after train() returns), so this is fully
        backward-compatible. Real gap this closes: this hand-rolled loop
        (unlike HF's Trainer, which checkpoints via save_steps
        automatically) previously had NO save point until train() fully
        returned — a crash at step 900 of 1000 on a multi-hour Kaggle run
        lost the entire run, not just the last few minutes.
        """
        callback = (getattr(self, "callbacks", None) or [None])[0]
        if callback is None:
            raise RuntimeError(
                "ChatterboxTrainer.train() needs TrainingRunner to have attached "
                "a callback first (_attach_callback() in training_runner.py) — "
                "got none. This should never happen via the normal launch path."
            )
        self._push = callback.push
        self._stop_event = callback.stop_event

        train_cfg = self.config.get("training", {})
        lr = float(train_cfg.get("learning_rate", 1e-5))
        num_epochs = int(train_cfg.get("num_train_epochs", 3))
        grad_accum = max(1, int(train_cfg.get("gradient_accumulation_steps", 8)))
        batch_size = int(train_cfg.get("per_device_train_batch_size", 1))
        eval_steps = int(train_cfg.get("eval_steps", 50))
        logging_steps = int(train_cfg.get("logging_steps", 5))
        max_grad_norm = float(train_cfg.get("max_grad_norm", 0.5))
        # OI-27: matches eval_steps by default (same save_steps==eval_steps
        # convention this project already established for STT/LLM), not a
        # separate, easy-to-desync knob.
        save_steps = int(train_cfg.get("save_steps", eval_steps))

        if batch_size != 1:
            raise NotImplementedError(
                f"per_device_train_batch_size={batch_size}, but _prepare_batch() "
                f"below only handles batch_size=1 (no padding/collation across "
                f"multiple examples is implemented). Set it back to 1, or extend "
                f"_prepare_batch() to pad+stack multiple examples first."
            )

        # Bypass datasets' own audio decoding — see _resolve_wav_path()'s
        # docstring for why. Must happen before anything below touches the
        # "audio" column.
        from datasets import Audio
        train_dataset = train_dataset.cast_column("audio", Audio(decode=False))
        if eval_dataset is not None:
            eval_dataset = eval_dataset.cast_column("audio", Audio(decode=False))

        # ONE-TIME conditioning setup — see file header. Must happen before
        # anything below tries to call self.t3(...).
        try:
            self._t3_cond = self._build_reference_conditioning(train_dataset)
        except Exception as exc:
            raise RuntimeError(
                f"Failed building reference voice conditioning from the first "
                f"training row — {type(exc).__name__}: {exc}. This calls "
                f"model.prepare_conditionals() on the first row's audio; check "
                f"that train_dataset[0]['audio'] decodes correctly."
            ) from exc

        trainable_params = [p for p in self.t3.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "No trainable parameters on T3 after load_model() — LoRA or "
                "manual unfreezing didn't take. Check peft.use_lora and "
                "peft.target_modules in tts_config.yaml."
            )
        self._optimizer = torch.optim.AdamW(trainable_params, lr=lr)

        # Manual "params" push — on_train_begin's model=... hook never fires
        # for a hand-rolled loop (file header). Same Params4bit correction
        # training_runner.py's _push_param_counts() applies, kept here even
        # though use_4bit defaults off, so turning it on later doesn't
        # silently mis-report.
        total_params = 0
        trainable_count = 0
        for p in self.t3.parameters():
            n = p.numel()
            if p.__class__.__name__ == "Params4bit":
                n = n * 2
            total_params += n
            if p.requires_grad:
                trainable_count += n
        self._push("params", {
            "trainable_params": trainable_count,
            "all_params": total_params,
            "trainable_pct": round(100.0 * trainable_count / total_params, 4) if total_params else None,
        })

        steps_per_epoch = max(1, len(train_dataset) // (batch_size * grad_accum))
        max_steps = steps_per_epoch * num_epochs

        self._push("start", {
            "step": 0, "max_steps": max_steps, "epoch": 0.0, "pct": 0.0,
            "message": "training loop started (hand-rolled — Chatterbox has no HF Trainer)",
        })

        global_step = 0
        accum_loss_sum = 0.0
        for epoch in range(num_epochs):
            for micro_idx in range(0, len(train_dataset), batch_size):
                if self._stop_event.is_set():
                    self._push("stopping", {
                        "step": global_step, "max_steps": max_steps,
                        "epoch": round(epoch + micro_idx / len(train_dataset), 4),
                        "pct": round(100.0 * global_step / max_steps, 2) if max_steps else None,
                        "message": "stop requested — halting at current micro-batch",
                    })
                    return

                rows = train_dataset[micro_idx: micro_idx + batch_size]
                batch = self._prepare_batch(rows)
                raw_loss = self._t3_training_step(batch)
                (raw_loss / grad_accum).backward()
                accum_loss_sum += float(raw_loss.item())

                is_accum_boundary = (micro_idx // batch_size + 1) % grad_accum == 0
                if is_accum_boundary:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    self._optimizer.step()
                    self._optimizer.zero_grad()
                    global_step += 1
                    mean_loss = accum_loss_sum / grad_accum
                    accum_loss_sum = 0.0

                    progress = {
                        "step": global_step, "max_steps": max_steps,
                        "epoch": round(epoch + micro_idx / len(train_dataset), 4),
                        "pct": round(100.0 * global_step / max_steps, 2) if max_steps else None,
                    }

                    if global_step % logging_steps == 0:
                        self._push("log", {**progress, "loss": mean_loss, "learning_rate": lr, "raw": {}})

                    if eval_dataset is not None and global_step % eval_steps == 0:
                        eval_loss = self._run_eval(eval_dataset, batch_size)
                        self._push("eval", {**progress, "eval_loss": eval_loss, "raw": {}})

                    if checkpoint_dir is not None and global_step % save_steps == 0:
                        try:
                            self.save_model(checkpoint_dir)
                            self._push("saved", {**progress, "output_dir": str(checkpoint_dir), "checkpoint": True})
                        except Exception as exc:  # noqa: BLE001 — a failed
                            # periodic save must never kill an otherwise-
                            # healthy training run, same reasoning
                            # TrainingRunner._save_adapter()'s own final save
                            # already uses.
                            self._push("warning", {
                                **progress,
                                "message": f"periodic checkpoint save failed: {type(exc).__name__}: {exc}",
                            })

        self._push("train_end", {
            "step": global_step, "max_steps": max_steps,
            "epoch": float(num_epochs), "pct": 100.0,
            "best_metric": None,
        })

    def save_model(self, output_path):
        if self.t3 is None:
            raise RuntimeError("save_model() called before load_model() — nothing to save.")
        try:
            self.t3.save_pretrained(output_path)
        except AttributeError as exc:
            raise RuntimeError(
                f"self.t3.save_pretrained() failed — is peft.use_lora actually "
                f"on? A non-PEFT-wrapped nn.Module has no save_pretrained(). {exc}"
            ) from exc

        # FIXED (OI-46, 2026-08-20): records which TTS architecture this
        # adapter was actually trained for — the exact matching half of the
        # fix already applied to speecht5_trainer.py's save_model(). Placed
        # after save_pretrained() succeeds, not before: a failed save should
        # never leave behind an architecture.json claiming a real adapter
        # exists when it doesn't. tts_service/app.py checks this file before
        # loading, refusing loudly on a confirmed mismatch instead of the
        # silent "missing adapter keys" warning this bug was found from.
        import json
        with open(Path(output_path) / "architecture.json", "w", encoding="utf-8") as f:
            json.dump({"architecture": "chatterbox"}, f)

    def inference(self, input_data):
        raise NotImplementedError(
            "ChatterboxTrainer.inference() — out of scope for this pass (training "
            "only). Real inference is §5.6's job — now built and confirmed working "
            "via tts_service/app.py + tts_client.py, not tts_engine.py (that file "
            "was never needed; see CLAUDE.md §7.16 for why)."
        )

    # -- PEFT wiring -------------------------------------------------------------

    def _lora_task_type(self):
        return None  # see file header — T3 isn't a standard PEFT task type

    # -- Model introspection (attribute names now CONFIRMED, not guessed) -------

    def _locate_t3(self, model):
        for name in _T3_ATTR_CANDIDATES:
            t3 = getattr(model, name, None)
            if isinstance(t3, torch.nn.Module):
                return t3
        available = [n for n in dir(model) if not n.startswith("_")]
        raise AttributeError(
            f"Couldn't find T3 under any of {_T3_ATTR_CANDIDATES}. Real "
            f"attributes available: {available}. (This shouldn't fire — "
            f"'t3' was confirmed present by direct inspection. If it does, "
            f"the installed chatterbox-tts version has changed shape.)"
        )

    @staticmethod
    def _freeze_if_present(model, attr_names) -> bool:
        for name in attr_names:
            sub = getattr(model, name, None)
            if isinstance(sub, torch.nn.Module):
                for p in sub.parameters():
                    p.requires_grad = False
                return True
        return False

    def _warn(self, message: str) -> None:
        if self._push is not None:
            self._push("warning", {"message": message})
        else:
            print(f"⚠️ {message}")

    # -- Reference voice conditioning — built once, reused every step -----------

    def _build_reference_conditioning(self, train_dataset):
        """
        Calls model.prepare_conditionals() directly (real, confirmed source
        — see file header) rather than reimplementing it, using the first
        training row's audio as the reference clip. Correct for a
        single-speaker dataset (TunArTTS, CLAUDE.md §11) — one voice
        reference is enough for the whole run, since prepare_conditionals()
        takes no text argument at all (it's purely "whose voice", confirmed
        from its signature).
        """
        first_audio = train_dataset[0]["audio"]
        wav_path = self._resolve_wav_path(first_audio)
        with torch.no_grad():  # this is a fixed input, not something to backprop through
            self._chatterbox_model.prepare_conditionals(wav_path, exaggeration=0.5)
        return self._chatterbox_model.conds.t3

    @staticmethod
    def _resolve_wav_path(audio_feature: Dict[str, Any]) -> str:
        """
        prepare_conditionals() wants a file PATH (confirmed from its real
        source). Expects audio_feature in RAW form — {"path": ..., "bytes":
        ...} — because train()/_prepare_batch() deliberately cast the audio
        column with Audio(decode=False) before this ever runs. That's a
        real requirement, not a style choice: datasets>=5.0 hard-requires
        torchcodec to auto-decode audio, with no fallback, and torchcodec's
        compiled build doesn't match this environment's torch (same root
        cause as the torchvision/torchao fixes — Kaggle's stock torch vs.
        our deliberately-pinned older one). Bypassing datasets' own decode
        step and reading via librosa directly avoids that dependency
        entirely — librosa is already a hard chatterbox-tts dependency,
        already proven working elsewhere in this file (prepare_conditionals
        itself uses it).
        """
        path = audio_feature.get("path")
        if path and Path(path).exists():
            return path
        raw_bytes = audio_feature.get("bytes")
        if raw_bytes:
            tmp_path = Path(tempfile.gettempdir()) / "chatterbox_reference_clip.wav"
            tmp_path.write_bytes(raw_bytes)
            return str(tmp_path)
        raise RuntimeError(
            f"Audio row has neither a usable path nor embedded bytes — got "
            f"keys {list(audio_feature.keys())}. Was the audio column cast "
            f"with Audio(decode=False) before this ran?"
        )

    # -- Batch prep / forward pass — both now REAL -------------------------------

    def _prepare_batch(self, rows: Dict[str, List[Any]]) -> Dict[str, torch.Tensor]:
        """
        batch_size=1 ONLY — see train()'s guard above. Turns one Gold row
        (text column + `audio`) into the tensors T3.forward() needs, using
        the real, confirmed methods: model.tokenizer.text_to_tokens() for
        text, model.s3gen.tokenizer.forward() for speech tokens.

        Text column configurable via `dataset.text_column` (default
        "tgt_text_without_diacritization", unchanged behavior). CLAUDE.md §11
        flagged `tgt_text` (WITH diacritics) as an untested, real candidate
        for better pronunciation — confirmed viable before wiring this in:
        Chatterbox's own MTLTokenizer vocab genuinely contains distinct
        tokens for Arabic diacritics (fatha/kasra/sukun all present, zero
        UNK either way), so this isn't silently discarded information.
        """
        text_column = self.config.get("dataset", {}).get(
            "text_column", "tgt_text_without_diacritization"
        )
        text = rows[text_column][0]
        audio_feature = rows["audio"][0]

        text_tokens = (
            self._chatterbox_model.tokenizer
            .text_to_tokens(text, language_id="ar")
            .long()
            .to(self.device)
        )
        # T3.forward() asserts these are present (confirmed directly from a
        # real crash — _ensure_BOT_EOT() in chatterbox's own t3.py — not
        # guessed): text_to_tokens() has no add_special_tokens option, so
        # wrapping the sequence is on us.
        try:
            start_token = self.t3.hp.start_text_token
            stop_token = self.t3.hp.stop_text_token
        except AttributeError as exc:
            raise RuntimeError(
                f"Couldn't read start_text_token/stop_text_token off "
                f"self.t3.hp — PEFT's attribute forwarding to the base T3 "
                f"model may not be working as expected here. {exc}"
            ) from exc
        bot = torch.full((1, 1), start_token, dtype=torch.long, device=self.device)
        eot = torch.full((1, 1), stop_token, dtype=torch.long, device=self.device)
        text_tokens = torch.cat([bot, text_tokens, eot], dim=1)
        text_token_lens = torch.tensor([text_tokens.shape[1]], device=self.device).long()

        audio_16k = self._load_audio_at_16k(audio_feature)
        max_speech_tokens = int(self.config.get("training", {}).get("max_speech_tokens", 750))
        speech_tokens, speech_lens = self._chatterbox_model.s3gen.tokenizer.forward(
            [audio_16k], max_len=max_speech_tokens
        )
        speech_tokens = torch.atleast_2d(speech_tokens).long().to(self.device)
        speech_token_lens = torch.as_tensor(speech_lens).reshape(1).long().to(self.device)

        # ASSUMPTION 1 (file header): max_len's truncation behavior isn't
        # confirmed. This is the visible symptom if it's silently cutting
        # clips short.
        if int(speech_token_lens[0].item()) >= max_speech_tokens:
            self._warn(
                f"a clip's speech tokens hit max_speech_tokens={max_speech_tokens} "
                f"exactly — it may have been truncated. If this fires often, "
                f"raise training.max_speech_tokens in tts_config.yaml."
            )

        return {
            "text_tokens": text_tokens,
            "text_token_lens": text_token_lens,
            "speech_tokens": speech_tokens,
            "speech_token_lens": speech_token_lens,
        }

    @staticmethod
    def _load_audio_at_16k(audio_feature: Dict[str, Any]):
        """Same Audio(decode=False) bypass as _resolve_wav_path — see its
        docstring. librosa.load()'s own sr= argument handles the resample
        to S3_SR in the same call, so this needs no separate resample step."""
        import librosa
        path = audio_feature.get("path")
        if path and Path(path).exists():
            array, _ = librosa.load(path, sr=S3_SR)
            return array
        raw_bytes = audio_feature.get("bytes")
        if raw_bytes:
            import io
            array, _ = librosa.load(io.BytesIO(raw_bytes), sr=S3_SR)
            return array
        raise RuntimeError(
            f"Audio row has neither a usable path nor embedded bytes — got "
            f"keys {list(audio_feature.keys())}. Was the audio column cast "
            f"with Audio(decode=False) before this ran?"
        )

    def _t3_training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Real forward pass + loss — CONFIRMED (OI-26, 2026-08-23), no longer
        "ASSUMPTION 2": text_logits IS meant to be trained, not excluded.
        Read T3's own bundled `loss()` method directly
        (inspect.getsource(T3.loss)) — it computes real cross-entropy over
        BOTH text_logits and speech_logits, returned as a tuple for the
        caller to combine. This project's own hand-rolled loop previously
        only replicated the speech half; that was a real, confirmed gap,
        not a safe design choice.

        Deliberately NOT copying T3.loss()'s own alignment convention
        verbatim, though — its cross_entropy compares position i's logit
        directly to token i (no next-token shift), but
        prepare_input_embeds() (also read directly) feeds text_tokens/
        speech_tokens as input with no offset, and this project's own real,
        working generation code confirms standard next-token-autoregressive
        behavior — meaning T3's own bundled loss() looks like a real bug in
        the upstream package (same class of thing already found once before
        in this exact library, OI-47's token_repetition check). Using the
        SAME next-token-shift convention already proven correct for speech
        across every real training run this project has done, applied the
        same way to text, rather than trusting an unverified upstream
        method that contradicts this project's own confirmed generation
        behavior.

        Both losses sliced to each row's real (unpadded) length — T3
        zero-fills beyond that internally (confirmed from its forward()
        source), so including the padded tail would mean training against
        meaningless zeros. Combined with equal weighting — T3.loss() itself
        returns them separately with no documented weighting preference, so
        equal weight is the neutral, defensible default absent other
        guidance.
        """
        out = self.t3(
            t3_cond=self._t3_cond,
            text_tokens=batch["text_tokens"],
            text_token_lens=batch["text_token_lens"],
            speech_tokens=batch["speech_tokens"],
            speech_token_lens=batch["speech_token_lens"],
            training=True,
        )
        real_len = int(batch["speech_token_lens"][0].item())
        if real_len < 2:
            raise RuntimeError(
                f"speech_token_lens={real_len} — too short to compute a "
                f"next-token loss (need at least 2 tokens). Check this clip's "
                f"audio isn't empty/corrupted."
            )
        # next-token prediction: logit at position i predicts token at i+1
        speech_logits = out.speech_logits[0, : real_len - 1, :]
        speech_targets = batch["speech_tokens"][0, 1:real_len]
        loss_speech = F.cross_entropy(speech_logits, speech_targets)

        text_len = int(batch["text_token_lens"][0].item())
        if text_len >= 2:
            text_logits = out.text_logits[0, : text_len - 1, :]
            text_targets = batch["text_tokens"][0, 1:text_len]
            loss_text = F.cross_entropy(text_logits, text_targets)
        else:
            # A real, if rare, edge case (e.g. a single-BOT/EOT-token row) —
            # skip the text term rather than crash on a next-token loss
            # that needs at least 2 tokens, matching the speech-side guard
            # above's own reasoning.
            loss_text = torch.zeros((), device=speech_logits.device, dtype=speech_logits.dtype)

        return loss_speech + loss_text

    def _run_eval(self, eval_dataset, batch_size: int) -> float:
        self.t3.eval()
        total_loss, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(eval_dataset), batch_size):
                rows = eval_dataset[i: i + batch_size]
                batch = self._prepare_batch(rows)
                total_loss += float(self._t3_training_step(batch).item())
                n += 1
        self.t3.train()
        return total_loss / n if n else float("nan")