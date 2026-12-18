"""One game -> what the device scorer scores it on, at a split.

evaluation.device_scoring knows rows as integers; this module knows them
as a game's card snapshot rows under the run's holdout, its main deck
snapshot and split index, and its label parquets. Rows are the card
snapshot's (the row space of X); the scorer embeds only the rows the
set reads (GameScoringSet.scored_rows: at VALIDATION, no TEST-tier row).

- negative_pool: the rows the split sees (VALIDATION: TRAIN and
  VALIDATION tiers; TEST: every tier; never the sentinel); train_tier:
  TRAIN-tier rows; played: rows in some TRAIN-split deck.
- decks: up to spec.count of the split's decks, each keeping its
  visible members (sample_scoring_decks).
- population: every visible row (label recovery and effective rank).
- labels: each label source of the game, as codes over rows.

VALIDATION is scored per round (selection), a VALIDATION-tier held-out
game whole (its every deck a VALIDATION deck); TEST only by the final
check (final_check.py), a TEST-tier held-out game whole.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.evaluation.device_scoring.deck_sampling import (
    EvaluationDeckSpec,
    sample_scoring_decks,
)
from src.evaluation.device_scoring.scoring_sets import (
    GameScoringSet,
    LabelColumn,
    RowSpaceKey,
    ScoringRows,
)
from src.evaluation.intrinsic.card_row import CardRow
from src.evaluation.intrinsic.cluster_labels.metric_parquet_cluster_labels import (
    MetricParquetClusterLabels,
)
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.schema.splits import Split


@dataclass(frozen=True)
class LabelSource:
    """One grouping's labels for one game, read from metric parquets
    (MetricParquetClusterLabels: nocab_uuid -> label).

    game: whose cards. grouping: the scalar names' label part (non-empty).
    parquets: at least one.
    """

    game: GameId
    grouping: str
    parquets: tuple[Path, ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for an empty grouping or no parquet."""
        if not self.grouping:
            raise ValueError("a label source needs a grouping")
        if not self.parquets:
            raise ValueError(f"label source {self.grouping!r} names no parquet")


@dataclass(frozen=True)
class GameDecks:
    """A game's main deck snapshot and its split index, checked to be the
    split index of that snapshot."""

    snapshot: DeckSnapshot
    split_index: DeckSplitIndex

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError when the split index is another snapshot's."""
        if self.split_index.snapshot_stamp != self.snapshot.stamp:
            raise ValueError(
                f"{self.snapshot.source_game.value}'s deck split index is of another "
                "deck snapshot"
            )


def scoring_set_of(
    cards: CardSnapshot,
    holdout: HoldoutSpec,
    decks: GameDecks | None,
    labels: Sequence[LabelSource],
    spec: EvaluationDeckSpec,
    split: Split = Split.VALIDATION,
) -> GameScoringSet:
    """What cards' game is scored on at split (module docstring).

    Inputs: cards (the game's card snapshot: the row space); holdout (the
        run's); decks (None: the game has no deck snapshot, so no deck
        AUC); labels (this game's sources); spec (the deck sample);
        split (VALIDATION or TEST).
    Output: GameScoringSet on the CPU (decks None without deck snapshot or
        without a qualifying deck).
    Side effects: reads the label parquets.
    Exceptions: ValueError for a split the game is never scored on
        (HoldoutSpec.scored_splits: TRAIN, or a held-out game off its own
        tier's split), decks over another card snapshot or split under
        another holdout, or a label source of another game; whatever the
        parquets raise.

    Example:
        >>> scoring_set_of(cards, holdout, decks, (), EvaluationDeckSpec(512, 0))
    """
    game = cards.source_game

    # Validate inputs: a scored split; decks and labels of this game's row space
    _require_scored_split(split, game, holdout)
    _require_game_inputs(cards, holdout, decks, labels)

    # The row roles: what the split sees, the TRAIN tier, the played rows
    visible = cards.tier_mask(holdout, holdout.visible_tiers(split))
    train_tier = cards.tier_mask(holdout, frozenset({CardTier.TRAIN}))
    played = np.zeros(cards.card_count, dtype=bool)
    sampled = None
    if decks is not None:
        sampled = sample_scoring_decks(
            decks.snapshot, decks.split_index.rows_of(split), visible, spec
        )
        played = _played_rows(decks, cards.card_count)
    rows = ScoringRows(
        row_space_key_of(cards, holdout),
        torch.from_numpy(visible),
        torch.from_numpy(train_tier),
        torch.from_numpy(played),
    )

    # The label columns, over the same rows
    columns = tuple(
        label_column_of(cards, source) for source in labels if source.game is game
    )
    return GameScoringSet(rows, sampled, columns, torch.from_numpy(visible.copy()))


def label_column_of(cards: CardSnapshot, source: LabelSource) -> LabelColumn:
    """source's labels over cards' rows: each row's card looked up in the
    parquets, labels coded in sorted order, -1 for none (the sentinel
    included). The caller checks source is cards' game's.

    Inputs: cards, source.
    Output: LabelColumn on the CPU, grouping source.grouping.
    Side effects: reads the parquets.
    Exceptions: as MetricParquetClusterLabels.

    Example:
        >>> label_column_of(cards, LabelSource(GameId.HEARTHSTONE, "class", paths)).names[:2]
        ('death_knight', 'demon_hunter')
    """
    labels = MetricParquetClusterLabels(source.grouping, source.parquets)
    game = cards.source_game
    texts = [
        (
            None
            if row == cards.unknown_index
            else labels.cluster_label_of(CardRow(uuid, game))
        )
        for row, uuid in enumerate(cards.card_uuids)
    ]
    names = tuple(sorted({text for text in texts if text is not None}))
    code_of = {name: code for code, name in enumerate(names)}
    codes = [-1 if text is None else code_of[text] for text in texts]
    return LabelColumn(source.grouping, torch.tensor(codes, dtype=torch.int64), names)


def row_space_key_of(cards: CardSnapshot, holdout: HoldoutSpec) -> RowSpaceKey:
    """The scorer's key for cards' row space under holdout (scoring_set_of
    keys its rows with it; GameEmbeddingScorer checks X against it).

    Inputs: cards, holdout. Output: RowSpaceKey. Side effects: none.
    Exceptions: none.

    Example:
        >>> row_space_key_of(cards, holdout).row_count == cards.card_count
        True
    """
    return RowSpaceKey(cards.source_game, cards.stamp, holdout, cards.card_count)


def _require_scored_split(split: Split, game: GameId, holdout: HoldoutSpec) -> None:
    """Raise unless game may be scored on split (HoldoutSpec.scored_splits).

    Private helper - single caller is scoring_set_of.
    Inputs: split, game, holdout. Output: none. Side effects: none.
    Exceptions: ValueError naming the game, the split and its splits.
    """
    allowed = holdout.scored_splits(game)
    if split not in allowed:
        raise ValueError(
            f"{game.value} is never scored on {split.value}; its splits: "
            f"{sorted(s.value for s in allowed)}"
        )


def _require_game_inputs(
    cards: CardSnapshot,
    holdout: HoldoutSpec,
    decks: GameDecks | None,
    labels: Sequence[LabelSource],
) -> None:
    """Raise unless decks are over cards and split under holdout, and every
    label source is cards' game's.

    Private helper - single caller is scoring_set_of.
    Inputs: cards, holdout, decks, labels. Output: none.
    Side effects: none. Exceptions: ValueError naming the mismatch.
    """
    game = cards.source_game
    if decks is not None:
        if decks.snapshot.card_snapshot.stamp != cards.stamp:
            raise ValueError(
                f"{game.value}'s deck snapshot is over another card snapshot"
            )
        if decks.split_index.deck_split_key != holdout.deck_split_key(game):
            raise ValueError(f"{game.value}'s deck split index is of another holdout")
    for source in labels:
        if source.game is not game:
            raise ValueError(
                f"label source {source.grouping!r} is {source.game.value}'s, not {game.value}'s"
            )


def _played_rows(decks: GameDecks, card_count: int) -> np.ndarray:
    """Which rows appear in some TRAIN-split deck.

    Private helper - single caller is scoring_set_of.
    Inputs: decks, card_count (the snapshot's rows).
    Output: bool [card_count]. Side effects: none. Exceptions: none.
    """
    snapshot = decks.snapshot
    train_decks = np.zeros(snapshot.deck_count, dtype=bool)
    train_decks[decks.split_index.rows_of(Split.TRAIN)] = True

    # Each entry's deck's flag, then the cards of the flagged entries
    entries = np.repeat(train_decks, np.diff(snapshot.deck_offsets))
    result = np.zeros(card_count, dtype=bool)
    result[snapshot.card_indices[entries]] = True
    return result
