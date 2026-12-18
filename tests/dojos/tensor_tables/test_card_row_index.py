"""Tests for CardRowIndex (and CardSnapshot.uuid_bytes) over two_games'
snapshots."""

from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.tensor_tables.card_row_index import UNKNOWN_ROW, CardRowIndex
from src.schema.game_id import GameId
from tests.utils.chunk_inputs.chunk_input_fakes import two_games


@pytest.fixture
def snapshots(tmp_path: Path) -> dict[GameId, CardSnapshot]:
    return {game: files.card_snapshot for game, files in two_games(tmp_path).items()}


def _bytes_of(uuids: list[UUID]) -> np.ndarray:
    return np.frombuffer(b"".join(u.bytes for u in uuids), dtype=np.uint8).reshape(
        -1, 16
    )


class TestUuidBytes:
    def test_the_view_holds_each_rows_uuid(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        snapshot = snapshots[GameId.MTG]
        view = snapshot.uuid_bytes
        assert view.dtype == np.uint8
        assert view.shape == (snapshot.card_count, 16)
        assert [UUID(bytes=row.tobytes()) for row in view] == snapshot.card_uuids


class TestRowsOf:
    def test_every_card_finds_its_own_row(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        index = CardRowIndex.of(snapshots)
        for game, snapshot in snapshots.items():
            rows = index.rows_of(game, snapshot.uuid_bytes)
            expected = np.arange(snapshot.card_count, dtype=np.int32)
            expected[snapshot.unknown_index] = UNKNOWN_ROW
            np.testing.assert_array_equal(rows, expected)

    def test_the_rows_are_int32(self, snapshots: dict[GameId, CardSnapshot]) -> None:
        index = CardRowIndex.of(snapshots)
        rows = index.rows_of(GameId.MTG, snapshots[GameId.MTG].uuid_bytes[:2])
        assert rows.dtype == np.int32

    def test_unknown_uuids_are_unknown_rows(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        index = CardRowIndex.of(snapshots)
        mtg = snapshots[GameId.MTG]
        smallest, largest = UUID(int=0), UUID(int=2**128 - 1)
        uuids = [smallest, mtg.card_uuids[3], largest, mtg.card_uuids[0]]

        rows = index.rows_of(GameId.MTG, _bytes_of(uuids))

        expected_known = [mtg.card_uuids.index(mtg.card_uuids[3]), 0]
        expected_known = [
            r if r != mtg.unknown_index else UNKNOWN_ROW for r in expected_known
        ]
        np.testing.assert_array_equal(
            rows, [UNKNOWN_ROW, expected_known[0], UNKNOWN_ROW, expected_known[1]]
        )

    def test_another_games_card_is_unknown(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        index = CardRowIndex.of(snapshots)
        gundam = snapshots[GameId.GUNDAM]
        foreign = [
            u for i, u in enumerate(gundam.card_uuids) if i != gundam.unknown_index
        ]

        rows = index.rows_of(GameId.MTG, _bytes_of(foreign))

        assert (rows == UNKNOWN_ROW).all()

    def test_no_uuids_give_no_rows(self, snapshots: dict[GameId, CardSnapshot]) -> None:
        index = CardRowIndex.of(snapshots)
        rows = index.rows_of(GameId.MTG, np.empty((0, 16), dtype=np.uint8))
        assert rows.shape == (0,)

    def test_a_non_contiguous_input_is_read(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        index = CardRowIndex.of(snapshots)
        every_other = snapshots[GameId.MTG].uuid_bytes[::2]
        rows = index.rows_of(GameId.MTG, every_other)
        assert rows[0] == (
            0 if snapshots[GameId.MTG].unknown_index != 0 else UNKNOWN_ROW
        )
        assert len(rows) == len(every_other)

    def test_a_game_outside_the_index_is_refused(
        self, snapshots: dict[GameId, CardSnapshot]
    ) -> None:
        index = CardRowIndex.of({GameId.MTG: snapshots[GameId.MTG]})
        with pytest.raises(ValueError, match="gundam"):
            index.rows_of(GameId.GUNDAM, snapshots[GameId.GUNDAM].uuid_bytes)

    @pytest.mark.parametrize(
        "uuid_bytes",
        [
            np.zeros((2, 15), dtype=np.uint8),
            np.zeros((2, 16), dtype=np.int64),
            np.zeros(16, dtype=np.uint8),
            np.zeros((), dtype=np.uint8),
        ],
    )
    def test_bytes_of_another_shape_are_refused(
        self, snapshots: dict[GameId, CardSnapshot], uuid_bytes: np.ndarray
    ) -> None:
        index = CardRowIndex.of(snapshots)
        with pytest.raises(ValueError, match="uint8"):
            index.rows_of(GameId.MTG, uuid_bytes)


class TestOf:
    def test_unsorted_uuids_are_refused(
        self, snapshots: dict[GameId, CardSnapshot], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mtg = snapshots[GameId.MTG]
        reversed_bytes = np.ascontiguousarray(mtg.uuid_bytes[::-1])
        monkeypatch.setattr(
            CardSnapshot, "uuid_bytes", property(lambda _: reversed_bytes)
        )
        with pytest.raises(ValueError, match="mtg card snapshot"):
            CardRowIndex.of({GameId.MTG: mtg})
