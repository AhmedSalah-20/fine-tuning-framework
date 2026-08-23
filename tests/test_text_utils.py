# tests/test_text_utils.py
#
# Pure, shared text utilities used across all three pipelines. Cheap to
# test, high value -- a regression here silently corrupts every modality's
# Silver stage at once.

from datasets import Dataset

from src.base.text_utils import fix_encoding, normalize_whitespace, find_empty_columns


class TestFixEncoding:
    def test_leaves_clean_text_unchanged(self):
        assert fix_encoding("مرحبا بيك") == "مرحبا بيك"

    def test_leaves_non_string_unchanged(self):
        assert fix_encoding(None) is None
        assert fix_encoding(42) == 42

    def test_leaves_empty_string_unchanged(self):
        assert fix_encoding("") == ""

    def test_fixes_real_mojibake(self):
        # A real, classic UTF-8-decoded-as-Latin-1 mojibake pattern.
        broken = "TÃ©lÃ©com"
        fixed = fix_encoding(broken)
        assert fixed == "Télécom"


class TestNormalizeWhitespace:
    def test_collapses_multiple_spaces(self):
        # Space before punctuation (including "?") is also stripped -- see
        # _SPACE_BEFORE_PUNCT_RE's own character class.
        assert normalize_whitespace("salut   ,  ça  va ?") == "salut, ça va?"

    def test_strips_leading_trailing_whitespace(self):
        assert normalize_whitespace("  hello  ") == "hello"

    def test_does_not_touch_punctuation_itself(self):
        # TTS needs punctuation preserved for prosody -- this is a
        # deliberate design choice (module docstring), not an oversight.
        assert normalize_whitespace("مرحبا، شنية؟") == "مرحبا، شنية؟"

    def test_leaves_non_string_unchanged(self):
        assert normalize_whitespace(None) is None

    def test_removes_space_before_arabic_punctuation(self):
        assert normalize_whitespace("شنو  ؟") == "شنو؟"


class TestFindEmptyColumns:
    def test_finds_a_genuinely_all_empty_column(self):
        ds = Dataset.from_dict({
            "text": ["hello", "world"],
            "empty_col": ["", "   "],
        })
        assert find_empty_columns(ds) == ["empty_col"]

    def test_does_not_flag_a_partially_filled_column(self):
        ds = Dataset.from_dict({
            "text": ["hello", ""],
        })
        assert find_empty_columns(ds) == []

    def test_protected_columns_never_returned_even_if_empty(self):
        ds = Dataset.from_dict({
            "text": ["", ""],
            "other": ["", ""],
        })
        result = find_empty_columns(ds, protected_columns=("text",))
        assert "text" not in result
        assert "other" in result

    def test_none_values_count_as_empty(self):
        ds = Dataset.from_dict({
            "col": [None, None],
            "text": ["a", "b"],
        })
        assert "col" in find_empty_columns(ds)

    def test_non_dataset_object_returns_empty_list(self):
        assert find_empty_columns(object()) == []

    def test_empty_dataset_returns_no_empty_columns(self):
        ds = Dataset.from_dict({"text": []})
        assert find_empty_columns(ds) == []
