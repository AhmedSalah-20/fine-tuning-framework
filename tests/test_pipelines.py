# tests/test_pipelines.py
#
# Covers OI-18: drop_empty_columns had never been run against real data with
# a genuinely empty column before this -- only the underlying
# find_empty_columns() helper was unit-tested (test_text_utils.py). This
# tests the actual wiring through a real pipeline's silver() stage.

from datasets import Dataset

from src.pipelines.llm_pipeline import LLMPipeline


def _make_pipeline(drop_empty_columns: bool):
    pipeline = LLMPipeline(
        config_path="configs/llm_config.yaml",
        advanced_config={"dataset": {"drop_empty_columns": drop_empty_columns}},
    )
    return pipeline


class TestDropEmptyColumnsRealIntegration:
    def test_a_genuinely_empty_non_protected_column_is_dropped(self):
        ds = Dataset.from_dict({
            "prompt": ["شنو الوقت", "قداش الثمن"],
            "response": ["الوقت توا خمسة", "الثمن عشرين دينار"],
            "notes": ["", ""],  # genuinely empty everywhere -- the real case OI-18 covers
        })
        pipeline = _make_pipeline(drop_empty_columns=True)
        pipeline.detect_format(ds.column_names)

        result = pipeline.silver(ds)

        assert "notes" not in result.column_names
        assert "prompt" in result.column_names
        assert "response" in result.column_names

    def test_protected_columns_survive_even_if_flagged_empty(self):
        # A pathological but real-possible case: prompt/response themselves
        # empty on every row. They must NEVER be dropped -- that's the
        # whole point of protected_columns (base_pipeline.py's own
        # reasoning: an essential column being empty everywhere should be a
        # loud row-level filter failure, not a silently vanishing column).
        ds = Dataset.from_dict({
            "prompt": ["", ""],
            "response": ["", ""],
        })
        pipeline = _make_pipeline(drop_empty_columns=True)
        pipeline.detect_format(ds.column_names)

        result = pipeline.silver(ds)

        assert "prompt" in result.column_names
        assert "response" in result.column_names

    def test_disabled_flag_leaves_empty_columns_alone(self):
        ds = Dataset.from_dict({
            "prompt": ["شنو الوقت"],
            "response": ["الوقت توا خمسة"],
            "notes": [""],
        })
        pipeline = _make_pipeline(drop_empty_columns=False)
        pipeline.detect_format(ds.column_names)

        result = pipeline.silver(ds)

        assert "notes" in result.column_names

    def test_a_partially_filled_column_is_not_dropped(self):
        ds = Dataset.from_dict({
            "prompt": ["شنو الوقت", "قداش الثمن"],
            "response": ["الوقت توا خمسة", "الثمن عشرين دينار"],
            "notes": ["", "a real note"],
        })
        pipeline = _make_pipeline(drop_empty_columns=True)
        pipeline.detect_format(ds.column_names)

        result = pipeline.silver(ds)

        assert "notes" in result.column_names
