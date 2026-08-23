# tests/test_inference_test_service.py
#
# Covers the real bug found 2026-08-23: a genuine 7B run's CPU-forced,
# fp32 load OOM-killed the whole backend process outright (not a catchable
# Python exception -- a hard OS-level kill). _check_cpu_memory_budget() is
# the pre-flight guard added to prevent this recurring. Mocked here
# (no real network/HF Hub call, no real psutil dependency on the test
# machine's actual free RAM) so this test is fast, deterministic, and
# doesn't depend on how much RAM happens to be free when it runs.

from unittest.mock import patch, MagicMock

from src.inference.inference_test_service import _check_cpu_memory_budget, InsufficientMemoryError


class TestCheckCpuMemoryBudget:
    def test_none_model_id_never_blocks(self):
        # No model_id at all (adapter's own adapter_config.json didn't
        # record one) -- must not raise, matches this project's own
        # "absent record = proceed" precedent (OI-46).
        _check_cpu_memory_budget(None)  # should not raise

    def test_refuses_when_model_is_larger_than_available_ram(self):
        fake_index = {"metadata": {"total_size": 14_000_000_000}}  # 14GB native (e.g. a 7B fp16 ckpt)
        with patch("huggingface_hub.hf_hub_download") as mock_download, \
             patch("builtins.open", _mock_open_json(fake_index)), \
             patch("psutil.virtual_memory") as mock_vmem:
            mock_download.return_value = "/fake/path/model.safetensors.index.json"
            mock_vmem.return_value = MagicMock(available=4_000_000_000)  # only 4GB free

            try:
                _check_cpu_memory_budget("some/large-model")
                assert False, "expected InsufficientMemoryError"
            except InsufficientMemoryError as e:
                assert "GB" in str(e)

    def test_proceeds_when_model_comfortably_fits(self):
        fake_index = {"metadata": {"total_size": 500_000_000}}  # 500MB native (e.g. a small model)
        with patch("huggingface_hub.hf_hub_download") as mock_download, \
             patch("builtins.open", _mock_open_json(fake_index)), \
             patch("psutil.virtual_memory") as mock_vmem:
            mock_download.return_value = "/fake/path/model.safetensors.index.json"
            mock_vmem.return_value = MagicMock(available=16_000_000_000)  # 16GB free

            _check_cpu_memory_budget("some/small-model")  # should not raise

    def test_fails_open_when_size_cannot_be_determined(self):
        """A model with no safetensors index (single-file checkpoint, or a
        network error) must NOT block -- an unconfirmed risk is not the
        same as a confirmed one, and false positives would break every
        test that doesn't actually hit this issue."""
        with patch("huggingface_hub.hf_hub_download", side_effect=Exception("404 not found")):
            _check_cpu_memory_budget("some/model-with-no-index")  # should not raise


def _mock_open_json(data: dict):
    import json
    from unittest.mock import mock_open
    return mock_open(read_data=json.dumps(data))
