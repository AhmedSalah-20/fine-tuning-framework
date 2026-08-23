"""
Real backup for outputs/adapters/ and outputs/gold/ -- closes OI-45.

No backup discipline existed before this: outputs/ is gitignored (correctly --
it's large binary artifacts), and a real incident already wiped a full day of
TTS results (a suspected `git clean`/`git reset --hard` on the gitignored,
uncommitted tree), recovered only by re-running both sweeps from scratch.
This reuses the exact kagglehub upload mechanism already proven working this
session (the real Kaggle Dataset source, and the real LLM/TTS adapter
uploads used to test trained models on Kaggle) rather than building a new
backup path from nothing.

Usage:
    python scripts/backup_outputs.py                  # back up everything
    python scripts/backup_outputs.py --type tts        # just one modality
    python scripts/backup_outputs.py --dry-run         # preview only, no upload
    python scripts/backup_outputs.py --handle you/your-backup-name
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODEL_TYPES = ["llm", "stt", "tts"]


def _backup_files(run_dir: Path, root_name: str):
    """Which files inside a run_dir actually get backed up. For `adapters/`,
    everything -- real trained weights, genuinely irreplaceable without
    re-running expensive training. For `gold/`, only the small metadata
    (training_result.json, metrics_history.jsonl, lora_config.json) -- the
    large train/val Arrow dataset subdirectories are deliberately EXCLUDED:
    they're regenerable from the committed source data + pipeline code
    (data/llm/chatml_darja.json is tracked in git; STT/TTS sources are
    public Hub datasets), so backing them up would cost real bandwidth/
    storage protecting something that isn't actually at risk of permanent
    loss the way a trained adapter is."""
    if root_name == "adapters":
        return [f for f in run_dir.iterdir() if f.is_file()]
    return [f for f in run_dir.iterdir() if f.is_file() and f.suffix in (".json", ".jsonl")]


def _dir_size_bytes(run_dir: Path, root_name: str) -> int:
    return sum(f.stat().st_size for f in _backup_files(run_dir, root_name))


def _resolve_handle(explicit_handle: str | None) -> str | None:
    if explicit_handle:
        return explicit_handle
    # Same real credential file this project's own Kaggle data source
    # (data_sources.py's _download_kaggle_dataset) already depends on.
    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        return None
    with open(cred_path, encoding="utf-8") as f:
        username = json.load(f)["username"]
    return f"{username}/ooredoo-outputs-backup"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--type", choices=MODEL_TYPES, default=None,
                         help="Back up only this modality (default: all three)")
    parser.add_argument("--dry-run", action="store_true",
                         help="Show what would be backed up, without uploading")
    parser.add_argument("--handle", default=None,
                         help="Kaggle dataset handle, e.g. yourusername/ooredoo-outputs-backup "
                              "(default: inferred from ~/.kaggle/kaggle.json's username)")
    args = parser.parse_args()

    types_to_back_up = [args.type] if args.type else MODEL_TYPES

    real_dirs = []
    total_bytes = 0
    for model_type in types_to_back_up:
        for root_name in ("adapters", "gold"):
            root = PROJECT_ROOT / "outputs" / root_name / model_type
            if not root.is_dir():
                continue
            for run_dir in sorted(root.iterdir()):
                if run_dir.is_dir():
                    size = _dir_size_bytes(run_dir, root_name)
                    if size > 0:
                        real_dirs.append((root_name, model_type, run_dir, size))
                        total_bytes += size

    if not real_dirs:
        print("Nothing found under outputs/adapters/ or outputs/gold/ for the requested type(s).")
        return

    print(f"Found {len(real_dirs)} real run director{'y' if len(real_dirs) == 1 else 'ies'}, "
          f"{total_bytes / 1e9:.2f} GB total:")
    for root_name, model_type, run_dir, size in real_dirs:
        print(f"  [{root_name}/{model_type}] {run_dir.name}  ({size / 1e6:.1f} MB)")

    if args.dry_run:
        print("\n--dry-run: nothing uploaded.")
        return

    handle = _resolve_handle(args.handle)
    if not handle:
        print("\nNo --handle given and no ~/.kaggle/kaggle.json found to infer your "
              "username from. Pass --handle yourusername/ooredoo-outputs-backup explicitly.")
        return

    import kagglehub

    print(f"\nUploading to Kaggle Dataset: {handle}")
    staging = Path(tempfile.mkdtemp())
    try:
        for root_name, model_type, run_dir, _size in real_dirs:
            dest = staging / root_name / model_type / run_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for item in _backup_files(run_dir, root_name):
                shutil.copy2(item, dest / item.name)

        kagglehub.dataset_upload(
            handle, str(staging),
            version_notes=f"Backup of {len(real_dirs)} run(s), {total_bytes / 1e9:.2f} GB -- "
                           f"outputs/{{adapters,gold}}/{{{','.join(types_to_back_up)}}}",
        )
        print(f"\nBackup complete: {handle}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
