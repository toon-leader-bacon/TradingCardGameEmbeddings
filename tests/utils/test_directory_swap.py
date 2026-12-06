"""Tests for replace_directory: a directory written whole."""

from pathlib import Path

import pytest

from src.utils.directory_swap import replace_directory


class TestReplaceDirectory:
    def test_the_new_contents_replace_the_old(self, tmp_path: Path) -> None:
        target = tmp_path / "latest"
        target.mkdir()
        (target / "old.txt").write_text("old")

        replace_directory(
            target, lambda staging: (staging / "new.txt").write_text("new")
        )

        assert sorted(p.name for p in target.iterdir()) == ["new.txt"]
        assert not (tmp_path / "latest.tmp").exists()

    def test_a_failed_write_keeps_the_old_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "latest"
        target.mkdir()
        (target / "old.txt").write_text("old")

        def failing(staging: Path) -> None:
            (staging / "half.txt").write_text("half")
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            replace_directory(target, failing)

        assert sorted(p.name for p in target.iterdir()) == ["old.txt"]
        assert not (tmp_path / "latest.tmp").exists()

    def test_a_missing_directory_is_created(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "entry"

        replace_directory(target, lambda staging: (staging / "a.txt").write_text("a"))

        assert (target / "a.txt").read_text() == "a"
