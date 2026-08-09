# src/inference/stt_engine.py
#
# NEW (§5.6, 2026-08-XX) — real STT inference, replacing /api/stt/transcribe's
# hardcoded stub in app.py. Whisper, loaded once via ensure_loaded(), reused
# for every request after — not reloaded per call, which would be far too
# slow for anything resembling a live chatbot.
#
# ⚠️ adapter_path is NOT filled in with a real value here — confirm the real
# saved location of Phase 3's trained STT adapter before this is more than
# "the untrained base Whisper model." Passing None (the current default in
# app.py) works and won't crash — it just means the trained adapter isn't
# actually being used yet, and load() below prints a loud warning saying so
# every time, on purpose, so this can't be silently forgotten.

from pathlib import Path
from typing import Optional

from src.inference.base_engine import BaseEngine


class STTEngine(BaseEngine):
    """Wraps Whisper for transcription. STT/LLM are both small enough to
    plausibly share the local GPU (see base_engine.py's header) — this
    class defaults to "auto" device, unlike TTSEngine, which will need to
    force CPU."""

    def __init__(self, config: dict, adapter_path: Optional[str] = None, device: str = "auto"):
        super().__init__(device=device)
        self.config = config
        self.adapter_path = adapter_path
        self.processor = None

    def load(self):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        model_id = self.config.get("model", {}).get("model_id", "openai/whisper-small")
        print(f"Loading STT base model: {model_id} (device={self.device})", flush=True)
        self.processor = WhisperProcessor.from_pretrained(model_id)
        model = WhisperForConditionalGeneration.from_pretrained(model_id).to(self.device)

        if self.adapter_path and Path(self.adapter_path).exists():
            from peft import PeftModel
            print(f"Loading trained STT adapter from {self.adapter_path}", flush=True)
            model = PeftModel.from_pretrained(model, self.adapter_path)
        elif self.adapter_path:
            print(f"⚠️ adapter_path={self.adapter_path!r} given but doesn't exist on disk — "
                  f"using the UNTRAINED base model. Check the path.", flush=True)
        else:
            print("⚠️ No adapter_path given — using the UNTRAINED base Whisper model, "
                  "not Phase 3's trained one. Pass the real saved adapter path once confirmed.",
                  flush=True)

        model.eval()
        self.model = model
        print(f"✅ STT model ready (device={self.device})", flush=True)

    def transcribe(self, audio_array, sampling_rate: int) -> str:
        """audio_array: 1-D numpy float array. Resamples to Whisper's
        required 16kHz if the input isn't already there — the actual rate
        the frontend records at isn't confirmed yet (needs script.js), so
        this doesn't assume it matches."""
        self.ensure_loaded()
        import torch

        target_sr = 16000
        if sampling_rate != target_sr:
            import librosa
            audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=target_sr)
            sampling_rate = target_sr

        inputs = self.processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt")
        input_features = inputs.input_features.to(self.device)

        with torch.no_grad():
            predicted_ids = self.model.generate(input_features, language="ar")

        text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return text.strip()