"""One game -> what the device scorer scores it on, and its embeddings.

The translation both scoring drivers share: the trainer's RoundScorer
(TEST, every round) and scripts/score_encoders.py (VALIDATION, offline).
evaluation.device_scoring knows rows as integers; this module knows them
as a game's CardRows, its deck snapshot and its label parquets.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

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
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.positive_groups import (
    deck_member_mask,
    require_deck_snapshot_of,
)
from src.training.resident_training.variants.variant_factory import TEST_SLOT

# Splits a scoring set may be built on: TEST in the trainer, VALIDATION
# offline. TRAIN would score the training decks themselves.
SCORED_SPLITS = frozenset({Split.TEST, Split.VALIDATION})

# Canonical rows pushed through the head per call: bounds the transient
# fp32 copy of X's slot
_EMBED_BLOCK_ROWS = 65536


@dataclass(frozen=True)
class LabelSource:
    """One grouping's labels for one game, read from metric parquets
    (MetricParquetClusterLabels: nocab_uuid -> label).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError for an empty grouping or no parquet.
    """

    game: GameId
    grouping: str
    parquets: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not self.grouping:
            raise ValueError("a label source needs a grouping")
        if not self.parquets:
            raise ValueError(f"label source {self.grouping!r} names no parquet")


def row_space_key_of(rows: CardRows) -> RowSpaceKey:
    """The scorer's key for rows' row space.

    Inputs: rows. Output: RowSpaceKey (game, snapshot stamp, holdout, n).
    Side effects: none. Exceptions: none.

    Example:
        >>> row_space_key_of(rows).row_count == rows.count
        True
    """
    return RowSpaceKey(rows.game, rows.snapshot_stamp, rows.holdout, rows.count)


def scoring_set_of(
    rows: CardRows,
    shelf: CardShelf,
    split: Split,
    deck_box_path: Path | None,
    labels: Sequence[LabelSource],
    spec: EvaluationDeckSpec,
) -> GameScoringSet:
    """What rows' game is scored on, for split.

    - negative_pool: rows.visible[split]; train_tier:
      rows.anchored[TRAIN]; played: rows in some TRAIN-split deck.
    - decks: up to spec.count of split's decks (sample_scoring_decks over
      rows.visible[split]), the deck snapshot and split index checked
      against rows first; None without a deck box or with no qualifying
      deck (the drivers log each set's decks).
    - population: TEST-tier rows for TEST; every visible row for
      VALIDATION.
    - labels: each source of this game, as codes over rows.

    Inputs: rows, shelf (opens the deck snapshot and split index),
        split (TEST or VALIDATION), deck_box_path (None: no deck metric),
        labels (any games; only rows.game's are read), spec.
    Output: GameScoringSet on the CPU.
    Side effects: opens the game's deck snapshot and split index through
        the shelf (cached there); reads the label parquets.
    Exceptions: ValueError for split TRAIN or a deck snapshot / split
        index of another row space or holdout; whatever the shelf raises
        for missing or stale data.

    Example:
        >>> scoring_set_of(rows, shelf, Split.TEST, box_path, (), EvaluationDeckSpec(512, 0))
    """
    # Validate inputs: a scored split
    _require_scored_split(split)
    key = row_space_key_of(rows)

    # The deck side: snapshot, split rows, sampled decks and played rows
    decks, played = None, np.zeros(rows.count, dtype=bool)
    if deck_box_path is not None:
        snapshot = shelf.deck_snapshot(rows.game, deck_box_path)
        split_index = shelf.deck_split_index(snapshot, rows.holdout)
        require_deck_snapshot_of(snapshot, split_index, rows)
        decks = sample_scoring_decks(
            snapshot, split_index.rows_of(split), rows.visible[split], spec
        )
        played = deck_member_mask(
            snapshot, split_index.rows_of(Split.TRAIN), rows.count
        )

    # The row roles, the population and the label columns
    scoring_rows = ScoringRows(
        key,
        torch.from_numpy(rows.visible[split].copy()),
        torch.from_numpy(rows.anchored[Split.TRAIN].copy()),
        torch.from_numpy(played),
    )
    columns = tuple(
        label_column_of(rows, source) for source in labels if source.game == rows.game
    )
    return GameScoringSet(scoring_rows, decks, columns, _population_of(rows, split))


def label_column_of(rows: CardRows, source: LabelSource) -> LabelColumn:
    """source's labels over rows: each row's card looked up in the
    parquets (MetricParquetClusterLabels), labels coded in sorted order,
    -1 for a row with none (the sentinel included).

    Inputs: rows, source (rows.game's).
    Output: LabelColumn on the CPU, grouping source.grouping.
    Side effects: reads the parquets.
    Exceptions: ValueError if source is another game's; whatever
        MetricParquetClusterLabels raises for bad parquets.

    Example:
        >>> label_column_of(rows, LabelSource(GameId.HEARTHSTONE, "class", paths)).names[:2]
        ('death_knight', 'demon_hunter')
    """
    if source.game != rows.game:
        raise ValueError(
            f"label source {source.grouping!r} is {source.game.value}'s, not "
            f"{rows.game.value}'s"
        )
    labels = MetricParquetClusterLabels(source.grouping, source.parquets)
    texts = [
        (
            None
            if row == rows.unknown_row
            else labels.cluster_label_of(CardRow(uuid, rows.game))
        )
        for row, uuid in enumerate(rows.card_uuids)
    ]
    names = tuple(sorted({text for text in texts if text is not None}))
    code_of = {name: code for code, name in enumerate(names)}
    codes = [-1 if text is None else code_of[text] for text in texts]
    return LabelColumn(source.grouping, torch.tensor(codes, dtype=torch.int64), names)


def canonical_embeddings(
    head: torch.nn.Module | None, inputs: CardInputs
) -> torch.Tensor:
    """Every row's embedding from its TEST-slot text (slot 0, the text
    TEST batches use): X[:, TEST_SLOT] cast to fp32 and passed through
    head in blocks, without autograd, in eval mode; the head's train/eval
    mode is restored after. head None: the slot itself (the frozen mean,
    the head-free control).

    Inputs: head (the model's embedding head, on X's device) or None,
        inputs (the game's X).
    Output: float32 [n, D] on X's device (D: the head's width, or X's).
    Side effects: none beyond the mode toggle, undone before returning.
    Exceptions: whatever the head raises.

    Example:
        >>> canonical_embeddings(model.card_pipeline.embedding_head, inputs).shape
        torch.Size([28412, 256])
    """
    canonical = inputs.features[:, TEST_SLOT]
    if head is None:
        return canonical.float()
    blocks: list[torch.Tensor] = []
    was_training = head.training
    head.eval()
    try:
        with torch.no_grad():
            for start in range(0, canonical.shape[0], _EMBED_BLOCK_ROWS):
                blocks.append(
                    head(canonical[start : start + _EMBED_BLOCK_ROWS].float())
                )
    finally:
        head.train(was_training)
    return torch.cat(blocks).float()


def _require_scored_split(split: Split) -> None:
    """Private helper - single consumer is scoring_set_of.
    Inputs: split. Output: none. Side effects: none.
    Exceptions: ValueError unless split is in SCORED_SPLITS."""
    if split not in SCORED_SPLITS:
        raise ValueError(
            f"scoring sets are built on test or validation, not {split.value}: "
            "scoring train would score the training decks themselves"
        )


def _population_of(rows: CardRows, split: Split) -> torch.Tensor:
    """Private helper - single consumer is scoring_set_of. TEST: the
    TEST-tier rows (rows.anchored[TEST]); VALIDATION: every visible row.
    Inputs: rows, split (scored). Output: bool [n] tensor on the CPU.
    Side effects: none. Exceptions: none."""
    mask = rows.anchored[split] if split == Split.TEST else rows.visible[split]
    return torch.from_numpy(mask.copy())
