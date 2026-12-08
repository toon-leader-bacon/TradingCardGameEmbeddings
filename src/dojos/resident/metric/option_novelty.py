"""The option choice novelty baseline: how well an option pick is scored
by picking the unfamiliar option alone.

On VALIDATION (and TEST) a pick whose answer is split by its own tier is
always a never-trained card, while most decoys are TRAIN cards, so a
model can score by preferring options it never trained on. The baseline
predictor is uniform over an example's novel options; it is reported
beside the dojo's scoring loss (a model doing no better has learned
nothing past novelty).

An option is novel when its card is VALIDATION or TEST tier (never the
Unknown row, a fixed row TRAIN orders show too). option_novelty_of
covers the examples whose answer is a novel option: every example of a
pick anchored on its answer (share 1: the baseline then matches the
dojo's swept loss in expectation, and exactly when the sweep scores the
whole split), fewer for a pick split by a group column, whose answer may
be a TRAIN card or a skip. Data only: no model, computed once.
"""

from typing import Mapping, NamedTuple

import numpy as np

from src.dojos.tensor_tables.input_tables import CardListInputTable
from src.dojos.tensor_tables.split_tables import ExampleTable
from src.schema.game_id import GameId


class OptionNovelty(NamedTuple):
    """The baseline over one split's examples.

    covered_count: the examples whose answer is a novel option (the ones
        the baseline covers). share: their fraction of the split's.
    loss: their mean cross-entropy under the baseline, mean log(k) (k: an
        example's novel options). accuracy: their expected accuracy,
        mean 1/k.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    covered_count: int
    share: float
    loss: float
    accuracy: float


def option_novelty_of(
    table: ExampleTable, options: str, novel_rows: Mapping[GameId, np.ndarray]
) -> OptionNovelty | None:
    """The novelty baseline over table's examples.

    Inputs: table (one split's examples; labels are pick indexes into
        the options input, a skip index past the last option); options
        (the name of its options input, a CardListInputTable);
        novel_rows (per table game, bool over its card rows: VALIDATION
        or TEST tier, never the Unknown row: CardSnapshot.tier_mask).
    Output: OptionNovelty, or None when no example's answer is a novel
        option.
    Side effects: none.
    Exceptions: ValueError for options naming no card list input, or a
        table game without a novel_rows mask or with one shorter than a
        row its options name.

    Example:
        >>> option_novelty_of(validation, "candidates", novel_rows).loss
        1.79
    """
    lists = _options_of(table, options)
    whole = _ListParts(lists, lists.list_of_entries(), lists.lengths())
    covered: list[np.ndarray] = []

    # Each game's examples whose answer is novel, and their k
    for game, (start, stop) in table.game_ranges.items():
        novel = _novel_mask(novel_rows, game, lists, start, stop)
        covered.append(_covered_counts(whole, table.labels.values, start, stop, novel))

    # The baseline over the covered examples
    counts = np.concatenate(covered) if covered else np.zeros(0, dtype=np.int64)
    if len(counts) == 0:
        return None
    return OptionNovelty(
        covered_count=len(counts),
        share=len(counts) / table.count,
        loss=float(np.log(counts).mean()),
        accuracy=float((1.0 / counts).mean()),
    )


class _ListParts(NamedTuple):
    """The options' CSR with its per-entry example and per-example length,
    computed once for the whole table."""

    lists: CardListInputTable
    entry_examples: np.ndarray
    lengths: np.ndarray


def _options_of(table: ExampleTable, options: str) -> CardListInputTable:
    """table's options input.

    Private helper - single caller is option_novelty_of.
    Inputs: table, options. Output: CardListInputTable.
    Side effects: none.
    Exceptions: ValueError when options names no card list input.
    """
    result = table.inputs.get(options)
    if not isinstance(result, CardListInputTable):
        raise ValueError(f"{options!r} is not a card list input of the table")
    return result


def _novel_mask(
    novel_rows: Mapping[GameId, np.ndarray],
    game: GameId,
    lists: CardListInputTable,
    start: int,
    stop: int,
) -> np.ndarray:
    """game's novel row mask, checked to cover every row its examples'
    options name.

    Private helper - single caller is option_novelty_of.
    Inputs: novel_rows, game, lists, start, stop (game's examples).
    Output: bool [card rows]. Side effects: none.
    Exceptions: ValueError when absent or too short.
    """
    mask = novel_rows.get(game)
    if mask is None:
        raise ValueError(f"no novel row mask for {game.value}")
    rows = lists.card_rows[int(lists.offsets[start]) : int(lists.offsets[stop])]
    if len(rows) and int(rows.max()) >= len(mask):
        raise ValueError(
            f"{game.value}'s novel row mask has {len(mask)} rows; its options "
            f"name row {int(rows.max())}"
        )
    return mask


def _covered_counts(
    whole: _ListParts,
    picks: np.ndarray,
    start: int,
    stop: int,
    novel: np.ndarray,
) -> np.ndarray:
    """Of the examples in [start, stop), those whose answer is a novel
    option: each one's count of novel options (>= 1). A skip (a pick past
    the last option) and an answer that is not novel are not covered; a
    row < 0 is never novel.

    Private helper - single caller is option_novelty_of.
    Inputs: whole (every example's options), picks (int64 pick index per
        example), start, stop (one game's examples), novel (that game's
        novel row mask).
    Output: int64 [covered examples]. Side effects: none.
    Exceptions: none.
    """
    lists = whole.lists
    first, last = int(lists.offsets[start]), int(lists.offsets[stop])
    if first == last:
        return np.zeros(0, dtype=np.int64)
    rows = lists.card_rows[first:last].astype(np.int64)
    is_novel = (rows >= 0) & novel[np.maximum(rows, 0)]

    # Per example its novel options, then whether its answer is one
    entry_examples = whole.entry_examples[first:last] - start
    counts = np.bincount(entry_examples, weights=is_novel, minlength=stop - start)
    example_picks = picks[start:stop].astype(np.int64)
    answered = example_picks < whole.lengths[start:stop]
    answer_entries = lists.offsets[start:stop] + np.where(answered, example_picks, 0)
    last_entry = len(is_novel) - 1
    answer_novel = answered & is_novel[np.minimum(answer_entries - first, last_entry)]
    return counts[answer_novel].astype(np.int64)
