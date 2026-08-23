# tests/test_kaggle_single_gpu_env.py
#
# Covers OI-36: real, reusable Kaggle env setup, closing the gap where this
# fix only ever lived in notes, never in the repo itself.

import os

from scripts.kaggle_single_gpu_env import setup_kaggle_single_gpu_env, kaggle_single_gpu_env_is_set


class TestSetupKaggleSingleGpuEnv:
    def test_sets_all_required_env_vars(self, monkeypatch):
        for name in ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
            monkeypatch.delenv(name, raising=False)

        assert kaggle_single_gpu_env_is_set() is False
        setup_kaggle_single_gpu_env()
        assert kaggle_single_gpu_env_is_set() is True

        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert os.environ["RANK"] == "0"
        assert os.environ["WORLD_SIZE"] == "1"
        assert os.environ["LOCAL_RANK"] == "0"
        assert os.environ["MASTER_ADDR"] == "localhost"
        assert os.environ["MASTER_PORT"] == "12355"

    def test_is_idempotent(self, monkeypatch):
        for name in ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
            monkeypatch.delenv(name, raising=False)

        setup_kaggle_single_gpu_env()
        setup_kaggle_single_gpu_env()  # must not raise or change anything
        assert os.environ["MASTER_PORT"] == "12355"

    def test_custom_gpu_index_and_port_are_respected(self, monkeypatch):
        for name in ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
            monkeypatch.delenv(name, raising=False)

        setup_kaggle_single_gpu_env(gpu_index="1", master_port="29500")
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
        assert os.environ["MASTER_PORT"] == "29500"
