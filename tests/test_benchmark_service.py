# tests/test_benchmark_service.py
#
# Covers the §10 Phase 4 HARD INVARIANT (validate_run()) -- the single
# gate that decides whether a training run is trustworthy enough to appear
# in Benchmarking, be deployed, or be tested via Inference Test. A
# regression here could silently let a broken/partial run through, or
# reject a genuinely good one.

from src.base import benchmark_service as bs


def _real_result(**overrides):
    """A minimal, otherwise-valid training_result.json payload -- each test
    overrides just the one field it's checking."""
    base = {
        "status": "completed",
        "duration_s": 120.0,
        "final_train": {"step": 100, "max_steps": 100},
        "final_eval": {"eval_loss": 1.23},
    }
    base.update(overrides)
    return base


def _detail(result, model_type="llm", run_id="test_run", series=None, snapshot=None):
    return {
        "model_type": model_type,
        "run_id": run_id,
        "result": result,
        "result_error": None,
        "series": series if series is not None else [{"step": 1}],
        "snapshot": snapshot if snapshot is not None else {"peft": {}},
    }


class TestValidateRunHardRejections:
    def test_missing_result_is_rejected(self):
        detail = _detail(None)
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "missing_result" in v["reasons"]

    def test_zero_steps_is_rejected(self):
        detail = _detail(_real_result(final_train={"step": 0, "max_steps": 100}))
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "zero_steps" in v["reasons"]

    def test_implausibly_short_duration_is_rejected(self):
        detail = _detail(_real_result(duration_s=0.5))
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "implausible_duration" in v["reasons"]

    def test_missing_final_eval_is_rejected(self):
        detail = _detail(_real_result(final_eval=None))
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "no_eval" in v["reasons"]

    def test_error_status_is_rejected(self):
        detail = _detail(_real_result(status="error"))
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "run_errored" in v["reasons"]

    def test_a_genuinely_valid_run_is_eligible(self, monkeypatch):
        monkeypatch.setattr(bs, "_adapter_present", lambda model_type, run_id: True)
        detail = _detail(_real_result())
        v = bs.validate_run(detail)
        assert v["eligible"] is True
        assert v["reasons"] == []


class TestValidateRunWarningsNotRejections:
    """CLAUDE.md is explicit: a stopped run or a missing metrics_history.jsonl
    are real, honest data points, not disqualifying -- rejecting them would
    throw away genuine early-project runs that predate Phase 4."""

    def test_stopped_status_is_a_warning_not_a_rejection(self, monkeypatch):
        monkeypatch.setattr(bs, "_adapter_present", lambda model_type, run_id: True)
        detail = _detail(_real_result(status="stopped"))
        v = bs.validate_run(detail)
        assert v["eligible"] is True
        assert "run_stopped" in v["warnings"]

    def test_missing_history_is_a_warning_not_a_rejection(self, monkeypatch):
        monkeypatch.setattr(bs, "_adapter_present", lambda model_type, run_id: True)
        detail = _detail(_real_result(), series=[])
        v = bs.validate_run(detail)
        assert v["eligible"] is True
        assert "no_history" in v["warnings"]

    def test_missing_adapter_dir_is_a_hard_rejection(self, monkeypatch):
        monkeypatch.setattr(bs, "_adapter_present", lambda model_type, run_id: False)
        detail = _detail(_real_result())
        v = bs.validate_run(detail)
        assert v["eligible"] is False
        assert "no_adapter" in v["reasons"]


class TestAdapterDirConvention:
    """adapter_dir() resolves BY CONVENTION (outputs/adapters/{type}/{run_id}/),
    not by reading training_result.json's own adapter_dir field -- CLAUDE.md
    §5 is explicit this is a deliberate, known limitation, not a bug to
    silently "fix" by switching to the recorded field."""

    def test_resolves_by_convention_not_by_recorded_field(self):
        path = bs.adapter_dir("llm", "some_run_id")
        assert path == bs.ADAPTER_ROOT / "llm" / "some_run_id"

    def test_gold_dir_and_adapter_dir_are_different_roots(self):
        assert bs.gold_dir("tts", "x") != bs.adapter_dir("tts", "x")
