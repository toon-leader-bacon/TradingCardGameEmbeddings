from dataclasses import replace

import numpy as np
import pytest

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.resident_training.card_rows import CardRows, card_rows_of
from tests.training.resident_fixtures import HOLDOUT, mtg_cards, snapshot_of

_CARDS = mtg_cards(60)


def _rows() -> CardRows:
    return card_rows_of(snapshot_of(_CARDS, sentinel_row=3), HOLDOUT)


class TestCardRowsOf:
    def test_each_mask_follows_the_split_view(self) -> None:
        rows = _rows()

        tiers = [HOLDOUT.tier_of(uuid, GameId.MTG) for uuid in rows.card_uuids]
        for split in Split:
            visible = HOLDOUT.visible_tiers(split)
            want = [tier in visible for tier in tiers]
            want[3] = False
            assert rows.visible[split].tolist() == want

    def test_train_sees_only_train_cards_and_test_sees_more(self) -> None:
        rows = _rows()

        train, test = rows.visible[Split.TRAIN], rows.visible[Split.TEST]
        assert not (train & ~test).any()
        assert test.sum() > train.sum() > 0
        assert rows.visible[Split.VALIDATION].sum() == rows.count - 1

    def test_the_sentinel_is_never_visible(self) -> None:
        rows = _rows()

        assert rows.unknown_row == 3
        assert rows.count == len(_CARDS) + 1
        assert not any(rows.visible[split][3] for split in Split)

    def test_the_masks_are_read_only(self) -> None:
        rows = _rows()

        with pytest.raises(ValueError):
            rows.visible[Split.TRAIN][0] = True
        with pytest.raises(TypeError):
            rows.visible[Split.TRAIN] = np.ones(rows.count, bool)  # type: ignore[index]


class TestCardRowsInvariants:
    def test_a_missing_split_is_refused(self) -> None:
        rows = _rows()
        partial = {split: rows.visible[split].copy() for split in (Split.TRAIN,)}
        with pytest.raises(ValueError, match="every split"):
            replace(rows, visible=partial)

    def test_a_wrong_length_mask_is_refused(self) -> None:
        rows = _rows()
        masks = {split: np.zeros(rows.count - 1, bool) for split in Split}
        with pytest.raises(ValueError, match="shape"):
            replace(rows, visible=masks)

    def test_a_visible_sentinel_is_refused(self) -> None:
        rows = _rows()
        masks = {split: np.ones(rows.count, bool) for split in Split}
        with pytest.raises(ValueError, match="sentinel"):
            replace(rows, visible=masks)

    def test_an_out_of_range_sentinel_is_refused(self) -> None:
        rows = _rows()
        with pytest.raises(ValueError, match="outside"):
            replace(rows, unknown_row=rows.count)


class TestRequireSameRows:
    def test_the_same_row_space_passes(self) -> None:
        _rows().require_same_rows(_rows(), "TRAIN deck groups")

    def test_another_snapshot_is_refused(self) -> None:
        other = replace(
            _rows(),
            snapshot_stamp=CardSnapshotStamp("binder-v2", 1),
            visible={s: m.copy() for s, m in _rows().visible.items()},
        )
        with pytest.raises(ValueError, match="TEST deck groups.*card snapshot"):
            _rows().require_same_rows(other, "TEST deck groups")

    def test_another_holdout_is_refused(self) -> None:
        other = replace(
            _rows(),
            holdout=replace(HOLDOUT, seed=9),
            visible={s: m.copy() for s, m in _rows().visible.items()},
        )
        with pytest.raises(ValueError, match="holdout"):
            _rows().require_same_rows(other, "targets")


class TestCardRowsOwnsItsMasks:
    def test_the_callers_arrays_are_copied_and_left_writeable(self) -> None:
        rows = _rows()
        masks = {split: rows.visible[split].copy() for split in Split}

        built = replace(rows, visible=masks)
        masks[Split.TRAIN][0] = not masks[Split.TRAIN][0]

        assert masks[Split.TRAIN].flags.writeable
        assert built.visible[Split.TRAIN][0] == rows.visible[Split.TRAIN][0]

    def test_a_views_base_cannot_change_the_mask(self) -> None:
        rows = _rows()
        base = np.stack([rows.visible[split] for split in Split])
        masks = {split: base[index] for index, split in enumerate(Split)}

        built = replace(rows, visible=masks)
        base[:] = False

        assert built.visible[Split.VALIDATION].any()

    def test_other_rows_under_the_same_stamp_are_refused(self) -> None:
        shorter = card_rows_of(snapshot_of(_CARDS[:-1], sentinel_row=3), HOLDOUT)
        with pytest.raises(ValueError, match="other mtg rows"):
            _rows().require_same_rows(shorter, "TRAIN deck groups")
