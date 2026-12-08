"""Tests for the option choice novelty baseline."""

import math

import numpy as np
import pytest

from src.dojos.resident.metric.option_novelty import option_novelty_of
from src.dojos.tensor_tables.input_tables import (
    CardInputTable,
    CardListInputTable,
    ExampleLabels,
)
from src.dojos.tensor_tables.split_tables import ExampleTable
from src.schema.game_id import GameId

# Rows 3 and 4 are VALIDATION or TEST tier; row 0 is the Unknown row
NOVEL = {GameId.MTG: np.array([False, False, False, True, True, False])}


def _table(lists: list[list[int]], picks: list[int]) -> ExampleTable:
    offsets = np.concatenate([[0], np.cumsum([len(o) for o in lists])]).astype(np.int64)
    rows = np.array([r for options in lists for r in options], dtype=np.int32)
    return ExampleTable(
        {"options": CardListInputTable(rows, offsets, None)},
        ExampleLabels(np.array(picks, dtype=np.int64), None),
        {GameId.MTG: (0, len(lists))},
    )


def test_the_baseline_covers_novel_answers_only() -> None:
    table = _table(
        [[1, 3, 4], [1, 2], [3], [4, -1, 2], []],
        # novel answer (k 2); TRAIN answer; skip; novel (k 1); skip
        [1, 0, 1, 0, 0],
    )

    novelty = option_novelty_of(table, "options", NOVEL)

    assert novelty is not None
    assert novelty.covered_count == 2
    assert novelty.share == pytest.approx(2 / 5)
    assert novelty.loss == pytest.approx(math.log(2) / 2)
    assert novelty.accuracy == pytest.approx(0.75)


def test_no_novel_answer_gives_none() -> None:
    assert option_novelty_of(_table([[1, 2], []], [0, 0]), "options", NOVEL) is None


def test_a_later_game_counts_from_its_own_start_with_its_own_mask() -> None:
    # MTG: examples 0-1; FaB: examples 2-5, its own mask (rows 1 and 2 novel)
    lists = [[3, 1], [1], [1, 0], [], [0, 2, 1], [2]]
    offsets = np.concatenate([[0], np.cumsum([len(o) for o in lists])]).astype(np.int64)
    rows = np.array([r for options in lists for r in options], dtype=np.int32)
    table = ExampleTable(
        {"options": CardListInputTable(rows, offsets, None)},
        # MTG: novel (k 1), TRAIN; FaB: novel (k 1), skip (empty), novel (k 2),
        # novel (k 1)
        ExampleLabels(np.array([0, 0, 0, 0, 1, 0], dtype=np.int64), None),
        {GameId.MTG: (0, 2), GameId.FLESH_AND_BLOOD: (2, 6)},
    )
    novel = {
        GameId.MTG: NOVEL[GameId.MTG],
        # Row 0 (the Unknown row) is never novel
        GameId.FLESH_AND_BLOOD: np.array([False, True, True]),
    }

    novelty = option_novelty_of(table, "options", novel)

    assert novelty is not None
    assert novelty.covered_count == 4
    assert novelty.share == pytest.approx(4 / 6)
    assert novelty.loss == pytest.approx(math.log(2) / 4)
    assert novelty.accuracy == pytest.approx((1 + 1 + 0.5 + 1) / 4)


def test_a_mask_shorter_than_the_rows_named_is_refused() -> None:
    with pytest.raises(ValueError, match="name row 5"):
        option_novelty_of(
            _table([[5]], [0]), "options", {GameId.MTG: NOVEL[GameId.MTG][:4]}
        )


def test_bad_inputs_are_refused() -> None:
    table = _table([[3]], [0])
    with pytest.raises(ValueError, match="no novel row mask"):
        option_novelty_of(table, "options", {})
    single = ExampleTable(
        {"card": CardInputTable(np.array([3], dtype=np.int32))},
        table.labels,
        table.game_ranges,
    )
    with pytest.raises(ValueError, match="not a card list"):
        option_novelty_of(single, "card", NOVEL)
