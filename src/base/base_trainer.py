# src/base/base_trainer.py
#
# Phase 2 diff against your real uploaded file: the abstract lifecycle
# (__init__/load_model/train/save_model/inference) is UNCHANGED — same
# signatures, same self.device/self.model/self.config setup. Only NEW concrete
# methods were added at the bottom: build_lora_config(), build_quantization_config(),
# apply_lora(). LLMTrainer and STTTrainer now call these instead of each
# building their own LoraConfig/BitsAndBytesConfig inline (see their diffs).
#
# Config shape assumed by the new methods: self.config['peft'] with lora_r/
# lora_alpha/lora_dropout/target_modules/use_4bit/use_lora — this is the REAL
# stt_config.yaml/llm_config.yaml shape (peft:, not lora:) confirmed by
# reading both files.

from abc import ABC, abstractmethod
import torch

from src.base.config_manager import build_lora_config_from_dict, build_quantization_config_from_dict


class BaseTrainer(ABC):
    """Classe abstraite pour tous les trainers (STT, LLM, TTS)"""

    def __init__(self, config):
        self.config = config
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"✅ {self.__class__.__name__} initialized")

    @abstractmethod
    def load_model(self):
        """Load le modèle"""
        pass

    @abstractmethod
    def train(self, train_dataset, eval_dataset):
        """Lance l'entraînement"""
        pass

    @abstractmethod
    def save_model(self, output_path):
        """Sauvegarde le modèle"""
        pass

    def inference(self, input_data):
        """Méthode d'inférence (override dans subclasses)"""
        raise NotImplementedError()

    # =========================================================================
    # NEW (Phase 2) — concrete, shared. Subclasses call these instead of each
    # building their own LoraConfig/BitsAndBytesConfig inline. The actual
    # object-construction code lives in src/base/config_manager.py (shared
    # with ConfigManager, which builds the same objects again at the API layer
    # for validation before a trainer is ever instantiated — see that file's
    # docstring for why it's one implementation, not two).
    # =========================================================================
    def _lora_task_type(self):
        """Override in a subclass that needs a specific peft task_type.
        Default None (no task_type passed at all) — correct for architectures
        that aren't one of PEFT's standard task types. LLMTrainer overrides to
        return TaskType.CAUSAL_LM; STTTrainer overrides to return
        "SEQ_2_SEQ_LM" (see that file for the caveat about this specific
        choice for Whisper)."""
        return None

    def build_lora_config(self):
        """Returns a real peft.LoraConfig from self.config['peft']. Raises
        (bad rank/target_modules/etc.) here rather than failing later
        mid-training."""
        return build_lora_config_from_dict(self.config["peft"], task_type=self._lora_task_type())

    def build_quantization_config(self):
        """Returns a transformers.BitsAndBytesConfig, or None if
        self.config['peft']['use_4bit'] is falsy."""
        train_cfg = self.config.get("training", {})
        return build_quantization_config_from_dict(self.config["peft"], bf16=bool(train_cfg.get("bf16")))

    # NEW (Phase 6, 2026-08-11): shared with LLMTrainer and STTTrainer —
    # both use a real transformers.Trainer subclass, so the same
    # deepspeed=/fsdp= TrainingArguments kwargs apply to both identically.
    # Does NOT apply to ChatterboxTrainer (hand-rolled loop, no HF Trainer)
    # — see distributed_training.py's own header for why.
    def build_distributed_kwargs(self):
        """Returns extra kwargs to merge into TrainingArguments(...) for
        self.config['distributed'] — {} (no change to existing behaviour)
        if that section is absent or strategy is null, which is the
        default for every trainer run before this feature existed."""
        from src.base.distributed_training import build_distributed_kwargs
        return build_distributed_kwargs(self.config.get("distributed"))

    # NEW (2026-08-11): confirmed via a real Kaggle crash, not theoretical —
    # transformers renamed evaluation_strategy -> eval_strategy at 4.41, then
    # REMOVED the old name entirely at 4.46. Locally pinned to 4.44.2
    # specifically to stay in the safe window where both names still work —
    # but Kaggle's own pre-installed transformers is 4.46+, and Cell 1 of
    # both Kaggle scripts deliberately doesn't touch transformers at all, so
    # whatever version Kaggle ships with is what actually runs.
    # TypeError: Seq2SeqTrainingArguments.__init__() got an unexpected
    # keyword argument 'evaluation_strategy' was the real, live error this
    # was built to fix — same underlying break would hit llm_trainer.py's
    # TrainingArguments too, since it inherits the same renamed parameter.
    def eval_strategy_kwarg(self, args_class, value):
        """Returns {'eval_strategy': value} or {'evaluation_strategy': value}
        — whichever the installed transformers version's TrainingArguments-
        family class actually accepts, detected via real introspection of
        the live class, not a guess at which version is installed."""
        import inspect
        params = set(inspect.signature(args_class.__init__).parameters)
        key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
        return {key: value}

    def apply_lora(self, model):
        """Wraps an ALREADY-LOADED model with get_peft_model(), calling
        prepare_model_for_kbit_training() first if 4-bit is on. Use this when
        your Trainer class does NOT have built-in PEFT support — e.g.
        Seq2SeqTrainer (STTTrainer) needs the model wrapped before the
        Trainer is even constructed.

        Do NOT call this in LLMTrainer: trl.SFTTrainer takes peft_config=
        directly and wraps the model itself internally at train()-time —
        call self.build_lora_config() there and pass the LoraConfig straight
        into SFTTrainer instead, or you'll double-wrap the model."""
        from peft import get_peft_model, prepare_model_for_kbit_training

        peft_cfg = self.config["peft"]
        if peft_cfg.get("use_4bit"):
            model = prepare_model_for_kbit_training(model)
        if peft_cfg.get("use_lora", True):
            model = get_peft_model(model, self.build_lora_config())
            model.print_trainable_parameters()
        return model