"""Tests for TableStore: load on a matching stamp, rebuild otherwise."""

import dataclasses
import logging
from pathlib import Path
from typing import Self

import pytest

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.dojos.tensor_tables.table_store import TableStore
from src.schema.game_id import GameId

_STAMP = TableStamp(
    source_version="v1",
    card_snapshots={GameId.MTG: CardSnapshotStamp("binder", 1)},
    deck_snapshots={},
    holdout="{}",
    declaration="decl",
    builder_version=1,
)


@dataclasses.dataclass(frozen=True)
class _TextTable:
    """A StoredTable holding one line of text in one file."""

    text: str

    def save(self, path: Path) -> None:
        path.write_text(self.text, encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        text = path.read_text(encoding="utf-8")
        if not text:
            raise ValueError("empty table")
        return cls(text)


@dataclasses.dataclass(frozen=True)
class _OtherTable:
    def save(self, path: Path) -> None:
        path.write_text("other", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls()


class _CountingBuild:
    """A build callback that counts its calls."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def __call__(self) -> _TextTable:
        self.calls += 1
        return _TextTable(self.text)


class TestTablesFor:
    def test_a_miss_builds_and_stores(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path / "store")
        build = _CountingBuild("first")

        table = store.tables_for("card_average.mtg", _STAMP, _TextTable, build)

        assert table == _TextTable("first")
        assert build.calls == 1
        entry = tmp_path / "store" / "card_average.mtg"
        assert sorted(p.name for p in entry.iterdir()) == ["stamp.json", "table"]

    def test_a_matching_stamp_loads_without_building(self, tmp_path: Path) -> None:
        TableStore(tmp_path).tables_for(
            "t", _STAMP, _TextTable, _CountingBuild("first")
        )
        build = _CountingBuild("second")

        table = TableStore(tmp_path).tables_for("t", _STAMP, _TextTable, build)

        assert table == _TextTable("first")
        assert build.calls == 0

    def test_a_changed_stamp_rebuilds_and_logs_the_field(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = TableStore(tmp_path)
        store.tables_for("t", _STAMP, _TextTable, _CountingBuild("first"))
        changed = dataclasses.replace(_STAMP, builder_version=2)
        build = _CountingBuild("second")

        with caplog.at_level(logging.INFO):
            table = store.tables_for("t", changed, _TextTable, build)

        assert table == _TextTable("second")
        assert build.calls == 1
        assert "builder_version" in caplog.text
        assert (
            store.tables_for("t", changed, _TextTable, _CountingBuild("third")) == table
        )

    def test_names_are_separate_entries(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path)
        store.tables_for("a", _STAMP, _TextTable, _CountingBuild("a"))
        store.tables_for("b", _STAMP, _TextTable, _CountingBuild("b"))

        assert (
            store.tables_for("a", _STAMP, _TextTable, _CountingBuild("x")).text == "a"
        )
        assert (
            store.tables_for("b", _STAMP, _TextTable, _CountingBuild("x")).text == "b"
        )

    def test_an_unreadable_stamp_rebuilds(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path)
        store.tables_for("t", _STAMP, _TextTable, _CountingBuild("first"))
        (tmp_path / "t" / "stamp.json").write_text("{broken", encoding="utf-8")
        build = _CountingBuild("second")

        assert store.tables_for("t", _STAMP, _TextTable, build).text == "second"
        assert build.calls == 1

    def test_an_unloadable_table_rebuilds_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = TableStore(tmp_path)
        store.tables_for("t", _STAMP, _TextTable, _CountingBuild("first"))
        (tmp_path / "t" / "table").write_text("", encoding="utf-8")
        build = _CountingBuild("second")

        with caplog.at_level(logging.WARNING):
            table = store.tables_for("t", _STAMP, _TextTable, build)

        assert table.text == "second"
        assert "unreadable" in caplog.text

    def test_a_failed_build_keeps_the_stored_entry(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path)
        store.tables_for("t", _STAMP, _TextTable, _CountingBuild("first"))
        changed = dataclasses.replace(_STAMP, declaration="other")

        def failing() -> _TextTable:
            raise RuntimeError("build failed")

        with pytest.raises(RuntimeError, match="build failed"):
            store.tables_for("t", changed, _TextTable, failing)
        assert (
            store.tables_for("t", _STAMP, _TextTable, _CountingBuild("x")).text
            == "first"
        )

    def test_a_build_of_another_kind_is_refused(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path)
        with pytest.raises(TypeError, match="_OtherTable"):
            store.tables_for("t", _STAMP, _TextTable, _OtherTable)  # type: ignore[arg-type]
        assert not (tmp_path / "t").exists()

    def test_a_mistyped_stamp_rebuilds(self, tmp_path: Path) -> None:
        store = TableStore(tmp_path)
        store.tables_for("t", _STAMP, _TextTable, _CountingBuild("first"))
        (tmp_path / "t" / "stamp.json").write_text("[]", encoding="utf-8")
        build = _CountingBuild("second")

        assert store.tables_for("t", _STAMP, _TextTable, build).text == "second"

    @pytest.mark.parametrize(
        "name", ["", "../escape", "a/b", ".hidden", "a b", "card_average.tmp"]
    )
    def test_a_bad_name_is_refused(self, tmp_path: Path, name: str) -> None:
        with pytest.raises(ValueError, match="entry name"):
            TableStore(tmp_path).tables_for(
                name, _STAMP, _TextTable, _CountingBuild("x")
            )
