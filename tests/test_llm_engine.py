# tests/test_llm_engine.py
#
# Covers a real bug found 2026-08-24: LLMEngine({}, use_4bit=True,
# device="cuda") silently loaded the base model in full fp16 instead of
# 4-bit, because build_quantization_config_from_dict()'s own internal
# peft_cfg.get("use_4bit") check disagreed with the already-resolved
# use_4bit override -- a real CUDA OOM on a 16GB T4 loading a 7B model in
# fp16 (~14GB) instead of 4-bit (~5.5GB), not a genuine capacity problem.

from unittest.mock import patch, MagicMock

from src.inference.llm_engine import LLMEngine


class TestUse4BitOverrideWithEmptyConfig:
    def test_quantization_config_is_built_when_use_4bit_override_is_true(self):
        """The exact real scenario that crashed: an empty config dict, an
        explicit use_4bit=True override, cuda device."""
        engine = LLMEngine({}, model_id="fake/model", use_4bit=True, device="cuda")

        with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_from_pretrained, \
             patch("transformers.AutoTokenizer.from_pretrained") as mock_tokenizer:
            mock_tokenizer.return_value = MagicMock(pad_token="x", eos_token="x")
            mock_from_pretrained.return_value = MagicMock()

            engine.load()

            _, kwargs = mock_from_pretrained.call_args
            assert kwargs.get("quantization_config") is not None, (
                "quantization_config was None -- the real bug: the model "
                "would load in full fp16 instead of 4-bit."
            )
            assert kwargs["quantization_config"].load_in_4bit is True

    def test_use_4bit_override_false_does_not_quantize(self):
        engine = LLMEngine({}, model_id="fake/model", use_4bit=False, device="cuda")

        with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_from_pretrained, \
             patch("transformers.AutoTokenizer.from_pretrained") as mock_tokenizer:
            mock_tokenizer.return_value = MagicMock(pad_token="x", eos_token="x")
            mock_from_pretrained.return_value = MagicMock()

            engine.load()

            _, kwargs = mock_from_pretrained.call_args
            assert "quantization_config" not in kwargs or kwargs.get("quantization_config") is None

    def test_use_4bit_override_ignored_on_cpu(self):
        """use_4bit is only meaningful on cuda -- matches the existing
        `and self.device == "cuda"` guard, unaffected by this fix."""
        engine = LLMEngine({}, model_id="fake/model", use_4bit=True, device="cpu")

        with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_from_pretrained, \
             patch("transformers.AutoTokenizer.from_pretrained") as mock_tokenizer:
            mock_tokenizer.return_value = MagicMock(pad_token="x", eos_token="x")
            mock_from_pretrained.return_value = MagicMock()

            engine.load()

            _, kwargs = mock_from_pretrained.call_args
            assert "quantization_config" not in kwargs
