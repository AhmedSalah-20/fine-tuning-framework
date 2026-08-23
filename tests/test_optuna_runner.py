# tests/test_optuna_runner.py
#
# Covers OI-37: an unrecognized metric name (e.g. "wer" instead of
# "eval_wer") used to be silently accepted at construction time, then
# silently fail every single trial one by one -- the whole sweep only
# discovered "failed" after real GPU time was spent. Now fails loud at
# construction, before any trial runs.

import pytest

from src.base.optuna_runner import OptunaRunner


def _minimal_kwargs(**overrides):
    kwargs = dict(
        model_type="stt",
        dataset_run_id="fake_dataset_run",
        base_config={},
        n_trials=1,
    )
    kwargs.update(overrides)
    return kwargs


class TestOptunaRunnerMetricValidation:
    def test_the_exact_oi37_mistake_is_rejected(self):
        # "wer" (the raw field name) instead of "eval_wer" -- the exact
        # real mistake OI-37 documents.
        with pytest.raises(ValueError, match="wer"):
            OptunaRunner(**_minimal_kwargs(metric="wer"))

    def test_recognized_metrics_are_all_accepted(self):
        for metric in OptunaRunner._METRIC_KEY_MAP.keys():
            runner = OptunaRunner(**_minimal_kwargs(metric=metric))
            assert runner.metric == metric

    def test_none_metric_is_still_allowed(self):
        # Optional[str] in the real signature -- None must not be rejected
        # by this new check.
        runner = OptunaRunner(**_minimal_kwargs(metric=None))
        assert runner.metric is None

    def test_error_message_names_the_real_valid_options(self):
        with pytest.raises(ValueError) as exc_info:
            OptunaRunner(**_minimal_kwargs(metric="totally_bogus"))
        message = str(exc_info.value)
        for real_metric in OptunaRunner._METRIC_KEY_MAP.keys():
            assert real_metric in message
