# tests/test_data_sources.py
#
# Covers the new `kaggle` Data Pipeline source (CLAUDE.md §7.23, added
# 2026-08-23) -- specifically the path-parsing logic, mocked so this test
# doesn't need real network access or real Kaggle credentials to run.

import os
from unittest.mock import patch

import pytest

from src.base.data_sources import _download_kaggle_dataset


class TestDownloadKaggleDatasetPathParsing:
    def test_plain_owner_slug_resolves_to_the_download_root(self, tmp_path):
        with patch("kagglehub.dataset_download", return_value=str(tmp_path)):
            result = _download_kaggle_dataset("someowner/some-dataset")
            assert result == str(tmp_path)

    def test_subpath_is_appended_to_the_download_root(self, tmp_path):
        subdir = tmp_path / "run_id_folder"
        subdir.mkdir()
        with patch("kagglehub.dataset_download", return_value=str(tmp_path)):
            result = _download_kaggle_dataset("someowner/some-dataset/run_id_folder")
            assert result == str(subdir)

    def test_only_first_two_segments_are_used_as_the_dataset_id(self, tmp_path):
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)
        captured = {}

        def fake_download(dataset_id):
            captured["dataset_id"] = dataset_id
            return str(tmp_path)

        with patch("kagglehub.dataset_download", side_effect=fake_download):
            _download_kaggle_dataset("someowner/some-dataset/a/b")
            assert captured["dataset_id"] == "someowner/some-dataset"

    def test_a_single_segment_path_is_rejected(self):
        with pytest.raises(ValueError):
            _download_kaggle_dataset("just_one_segment")

    def test_nonexistent_subpath_raises_a_clear_error(self, tmp_path):
        with patch("kagglehub.dataset_download", return_value=str(tmp_path)):
            with pytest.raises(FileNotFoundError):
                _download_kaggle_dataset("someowner/some-dataset/does_not_exist")

    def test_leading_trailing_slashes_are_tolerated(self, tmp_path):
        with patch("kagglehub.dataset_download", return_value=str(tmp_path)):
            result = _download_kaggle_dataset("/someowner/some-dataset/")
            assert result == str(tmp_path)
