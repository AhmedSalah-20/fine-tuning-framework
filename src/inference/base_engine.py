# src/inference/base_engine.py
#
# NEW (§5.6, 2026-08-XX) — shared lifecycle for inference-only model wrappers.
# Deliberately NOT built on top of BaseTrainer (src/base/base_trainer.py):
# that class's shared methods (build_lora_config, build_quantization_config,
# apply_lora) exist for TRAINING a model, which every inference engine here
# needs to load an ALREADY-trained one, not modify it further. Sharing
# BaseTrainer would mean every engine dragging in peft/config_manager
# imports it has no use for.
#
# Device is NOT auto-detected the way BaseTrainer's is. Confirmed reason:
# Chatterbox (TTS) doesn't fit this project's local GPU even for pure
# inference — the same finding that forced training onto Kaggle applies
# here too. STT/LLM are small enough to plausibly share the local GPU
# (whisper-small ~242M + Qwen2.5-0.5B ~500M, well under 3GB combined in
# fp16) — TTS specifically needs device="cpu" forced, not auto-detected,
# regardless of whether CUDA is available. Each engine subclass decides its
# own default; this base class just makes "auto" available for the two
# that can actually use it.

from abc import ABC, abstractmethod
import torch


class BaseEngine(ABC):
    """Shared lifecycle for a single inference-only model. Subclasses:
    STTEngine, LLMEngine, TTSEngine (src/inference/)."""

    def __init__(self, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = None
        self._loaded = False
        print(f"[Engine] {self.__class__.__name__} created (device={self.device}, not loaded yet)")

    @abstractmethod
    def load(self):
        """Load the model onto self.device. Subclasses should NOT set
        self._loaded here — ensure_loaded() below owns that transition, so
        there's exactly one place that decides "has this actually run"."""
        ...

    def ensure_loaded(self):
        """Callers use this, not load() directly — guarantees load() only
        ever runs once per engine instance, regardless of how many requests
        come in. First real request pays the load cost; every one after
        reuses the already-resident model."""
        if not self._loaded:
            self.load()
            self._loaded = True