# src/trainers/speecht5_trainer.py
#
# ⚠️ PLACEHOLDER — NOT IMPLEMENTED YET (CLAUDE.md §10 P5.0/5.7).
#
# One of two architecture-specific TTS trainers (the other: mms_trainer.py).
# Split out of the old single `tts_trainer.py` placeholder on 2026-08-04 when
# Phase 5's strategy changed from "commit to MMS alone" to "build both, let
# Benchmarking pick the winner" — see CLAUDE.md §10 P5.0 for the full reasoning.
#
# ZERO SpeechT5/speechbrain dependency is imported here yet — same reasoning
# as tts_trainer.py's original header: an eager or deferred import here would
# pre-commit to library choices (e.g. exactly which x-vector model) before
# that's actually been decided, and would make this file fail to import on
# any machine that doesn't have those packages installed yet.
#
# --- What building this for real will need (§5.7, already researched) ------
# 1. TRAINER: a real `transformers.Seq2SeqTrainer`-based train() — per §5.7
#    this should be much closer to stt_trainer.py's shape than a hand-rolled
#    loop, since SpeechT5 trains through the SAME kind of trainer STT already
#    proves works. Must still wire `callbacks=getattr(self, "callbacks", None)
#    or None` (§9) or the SSE stream stays silent for TTS the same way it
#    would for any trainer that skips this line.
# 2. TOKENIZER: extend the vocabulary with Arabic characters and resize the
#    model's input embedding matrix to match — documented, standard pattern
#    for non-English SpeechT5 fine-tunes (§5.7), not a novel unknown.
# 3. SPEAKER EMBEDDINGS: a required additional model input (x-vectors), not
#    optional — generated via a separate pretrained model
#    (speechbrain/spkrec-xvect-voxceleb), itself trained on English speech.
#    Whether it transfers reasonably to Darija speakers is untested — flag
#    for the smoke-test stage, not something to assume either way here.
# 4. GOLD LAYER: needs a log-mel spectrogram target (via SpeechT5Processor),
#    not the tts_normalized_text text-only column tts_pipeline.gold()
#    currently produces (confirmed empty/not-trainable by direct inspection,
#    §7.6) and not the same target shape an MMS/VITS path would need either.
#
# --- Why these methods RAISE instead of doing nothing -----------------------
# Same reasoning as tts_trainer.py (§9 fail-loud): a no-op train() that
# returns without error would let TrainingRunner write a training_result.json
# marked "completed" with 0 real steps — Benchmarking's hard 0-step invariant
# (§10 P4) exists specifically to catch that, but the cleaner fix is to never
# produce the fake-success artifact in the first place.

from src.base.base_trainer import BaseTrainer


class SpeechT5Trainer(BaseTrainer):
    """
    Placeholder — SpeechT5-specific TTS trainer. Extends BaseTrainer to
    satisfy the ABC and be discoverable by resolve_trainer_class() when
    model.architecture == "speecht5" (§10 P5.0). Every lifecycle method
    raises NotImplementedError until §10 P5.7's real build happens.
    """

    _NOTE = (
        "SpeechT5Trainer is not implemented yet (CLAUDE.md §10 P5.0/5.7 — "
        "generic architecture routing is built, the real trainer isn't). "
        "TunArTTS is loadable and clean (§7.6) but its current Gold output "
        "has no log-mel spectrogram target or speaker embeddings yet. "
        "Use the LLM or STT pipelines in the meantime."
    )

    def load_model(self):
        raise NotImplementedError(f"SpeechT5Trainer.load_model(): {self._NOTE}")

    def train(self, train_dataset, eval_dataset):
        """NOT IMPLEMENTED — deliberately loud. Do not replace this raise
        with a no-op; see the file header for exactly why that's worse than
        this error, not just untidy."""
        raise NotImplementedError(f"SpeechT5Trainer.train(): {self._NOTE}")

    def save_model(self, output_path):
        raise NotImplementedError(
            f"SpeechT5Trainer.save_model(): nothing was written to {output_path}. "
            f"{self._NOTE}"
        )

    def inference(self, input_data):
        raise NotImplementedError(f"SpeechT5Trainer.inference(): {self._NOTE}")