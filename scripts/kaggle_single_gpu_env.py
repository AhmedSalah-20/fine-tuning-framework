"""
Real, reusable Kaggle single-GPU environment setup — closes OI-36.

Every Kaggle session this project has run needed the same two-part fix
re-explained and re-typed from memory each time, because it lived only in
CLAUDE.md's own notes, not in the repo itself:

1. Kaggle's "GPU T4 x2" option makes 2 real physical GPUs visible, and
   `Trainer` auto-wraps in `DataParallel` the moment it sees more than one —
   colliding with this project's explicit single-GPU `device_map`. Fixed by
   restricting `torch`'s own visibility to 1 GPU via CUDA_VISIBLE_DEVICES
   plus RANK/WORLD_SIZE/LOCAL_RANK (§2.1's own documented mitigation).
2. That restriction ALONE is enough to make `accelerate` attempt
   `torch.distributed.init_process_group()`, which then needs MASTER_ADDR —
   never set, crashing TrainingArguments construction itself (OI-36). Fixed
   by setting MASTER_ADDR/MASTER_PORT alongside the GPU restriction.

Usage, first cell of any Kaggle notebook, BEFORE importing torch/transformers:

    import sys
    sys.path.insert(0, "repo")  # wherever the cloned repo landed
    from scripts.kaggle_single_gpu_env import setup_kaggle_single_gpu_env
    setup_kaggle_single_gpu_env()

Or, if the repo isn't cloned yet in this cell, just paste the function body
directly — it's deliberately dependency-free (stdlib `os` only) so it works
standalone too.
"""
import os


def setup_kaggle_single_gpu_env(gpu_index: str = "0", master_port: str = "12355") -> None:
    """Sets the env vars BEFORE torch/transformers/accelerate are imported —
    order matters, this only works if called first. Idempotent: safe to
    call more than once (e.g. a notebook re-run), just re-asserts the same
    values rather than erroring."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = master_port


def kaggle_single_gpu_env_is_set() -> bool:
    """Real check, not a guess — confirms every var setup_kaggle_single_gpu_env()
    sets is actually present, for a notebook's own sanity-check cell."""
    required = ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    return all(name in os.environ for name in required)


if __name__ == "__main__":
    setup_kaggle_single_gpu_env()
    print("Kaggle single-GPU env set:")
    for name in ("CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        print(f"  {name}={os.environ[name]}")
