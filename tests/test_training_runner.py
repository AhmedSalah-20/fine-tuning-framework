# tests/test_training_runner.py
#
# Covers the real bug found and fixed 2026-08-23 (CLAUDE.md §7.25) on a
# genuine 7B Kaggle run: when load_best_model_at_end=True reloads a BETTER
# checkpoint than the last mid-loop eval, training_result.json's final_eval
# used to silently report the worse, stale number. This is a permanent
# regression test for that exact scenario (previously only a one-off
# manual verification script, run once and discarded).

import json
import tempfile
from pathlib import Path

from src.base.training_runner import TrainingRunner


def _make_runner(tmp_path):
    gold_dir = tmp_path / "gold"
    output_dir = tmp_path / "adapter"
    runner = TrainingRunner(
        model_type="llm", run_id="test_run", config={},
        gold_dir=str(gold_dir), output_dir=str(output_dir),
    )
    runner.started_at = 1000.0
    return runner


class TestFinalEvalPrefersTrainEndOverStaleLoopEval:
    def test_train_end_metric_overrides_a_worse_stale_eval(self, tmp_path):
        runner = _make_runner(tmp_path)

        # Real sequence from the actual crashed run: eval_steps=200 doesn't
        # divide max_steps=960, so the last on_evaluate() (step 800) is
        # WORSE than the step-600 checkpoint load_best_model_at_end actually
        # reloads right before train() returns.
        runner.push("eval", {"eval_loss": 1.5051, "step": 200})
        runner.push("eval", {"eval_loss": 1.3233, "step": 400})
        runner.push("eval", {"eval_loss": 1.2191, "step": 600})
        runner.push("eval", {"eval_loss": 1.2592, "step": 800})
        runner.push("train_end", {"best_metric": 1.2191, "best_metric_name": "eval_loss", "step": 960})

        runner._write_result_file("completed")

        with open(Path(runner.gold_dir) / "training_result.json", encoding="utf-8") as f:
            result = json.load(f)

        assert result["final_eval"]["eval_loss"] == 1.2191
        assert result["final_eval"]["corrected_from_final_train_end"] is True

    def test_no_correction_applied_when_train_end_has_no_best_metric(self, tmp_path):
        """A trainer that never sets load_best_model_at_end (or one where
        HF never populated state.best_metric) must NOT get a fabricated
        correction -- the original last-eval value should pass through
        untouched."""
        runner = _make_runner(tmp_path)
        runner.push("eval", {"eval_loss": 2.0, "step": 100})
        runner.push("train_end", {"best_metric": None, "best_metric_name": None, "step": 100})

        runner._write_result_file("completed")

        with open(Path(runner.gold_dir) / "training_result.json", encoding="utf-8") as f:
            result = json.load(f)

        assert result["final_eval"]["eval_loss"] == 2.0
        assert "corrected_from_final_train_end" not in result["final_eval"]

    def test_matching_final_eval_and_train_end_still_applies_the_flag(self, tmp_path):
        """When the last eval WAS already the best one (the common case --
        eval_steps evenly divides max_steps), the correction is a no-op on
        the value but should still run without raising."""
        runner = _make_runner(tmp_path)
        runner.push("eval", {"eval_loss": 0.5, "step": 100})
        runner.push("train_end", {"best_metric": 0.5, "best_metric_name": "eval_loss", "step": 100})

        runner._write_result_file("completed")

        with open(Path(runner.gold_dir) / "training_result.json", encoding="utf-8") as f:
            result = json.load(f)

        assert result["final_eval"]["eval_loss"] == 0.5
