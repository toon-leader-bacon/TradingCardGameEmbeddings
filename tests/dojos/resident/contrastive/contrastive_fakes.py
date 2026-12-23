"""A build context over two_games with a small MTG deck box, for the
contrastive dojo tests.

Under HOLDOUT (seed 10) the MTG rows' tiers are OWN_TIER_ROWS; row 5 is
the Unknown sentinel. With k = 2 the usable decks are TRAIN {0, 1}
(deck 4 shows one card), VALIDATION {3}, TEST {2}.
"""

from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_drafting import (
    ContrastiveDraft,
    ContrastiveDrafter,
    ContrastivePeek,
)
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.tensor_tables.deck_table import DeckTables
from src.dojos.tensor_tables.table_store import TableStore
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_slot_mods import ShuffleChunksSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.candidates import Candidates
from src.utils.step_planning.step_limits import StepLimits
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT, FakeShelf, deck_snapshot
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games
from src.utils.task_staging import DirectTaskCopier

_COPIES = DirectTaskCopier(torch.device("cpu"))

# The fake model's embedding width (metric heads read it)
EMBEDDING_DIM = 8

# A CPU generator for style calls that draw nothing from it
GENERATOR = torch.Generator().manual_seed(0)

DECKS = [[3, 9, 10, 11], [2, 3, 9], [0, 1, 4], [2, 3, 7, 8, 12], [5, 10]]
DECK_SPLITS = [Split.TRAIN, Split.TRAIN, Split.TEST, Split.VALIDATION, Split.TRAIN]
OWN_TIER_ROWS = {
    Split.TRAIN: [3, 9, 10, 11],
    Split.VALIDATION: [2, 7, 8, 12],
    Split.TEST: [0, 1, 4, 6],
}


def build_context(tmp_path: Path, device: torch.device = CPU) -> DojoBuildContext:
    """X over two_games on device, the decks above as MTG's main box, and
    two chains: jitter (draws randomly) and plain (empty)."""
    files = two_games(tmp_path)
    tables = ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()}, frozen_encoder(), device
    )
    snapshots = {game: f.card_snapshot for game, f in files.items()}
    shelf = FakeShelf(deck_snapshot(snapshots[GameId.MTG], DECKS), DECK_SPLITS)
    return DojoBuildContext(
        tables,
        snapshots,
        RegressionLossKind.MSE,
        HOLDOUT,
        ChunkModContext.of(tables, snapshots, HOLDOUT, None),
        {"jitter": (ShuffleChunksSpec(),), "plain": ()},
        DeckTables(shelf, snapshots, HOLDOUT, device),
        TableStore(tmp_path / "tables"),
        EMBEDDING_DIM,
    )


# Every split's MTG chain entry, for drafter_of
CHAINS = {(GameId.MTG, split): index for index, split in enumerate(Split)}


class ContrastiveStep(NamedTuple):
    """One drafted step: the peeked candidates, every one kept."""

    candidates: Candidates[ContrastivePeek]
    draft: ContrastiveDraft
    task: Any


def drafter_of(dojo: ContrastiveDojo[Any], seed: int = 0) -> ContrastiveDrafter:
    """dojo's drafter over CHAINS."""
    return dojo.drafter(CHAINS, seed)


def contrastive_step(
    dojo: ContrastiveDojo[Any],
    split: Split,
    examples: int,
    max_cards: int,
    seed: int = 0,
    pass_examples: int = 100,
) -> ContrastiveStep:
    """examples peeked from dojo's TRAIN cursor (window 0, drafter seed),
    or from a scoring pass of pass_examples on another split, all kept:
    the draft on a bay of max_cards cards and its device task (copied on
    the CPU)."""
    candidates, draft = contrastive_draft(
        dojo, split, examples, max_cards, seed, pass_examples
    )
    return ContrastiveStep(candidates, draft, dojo.device_task(draft, _COPIES))


def contrastive_draft(
    dojo: ContrastiveDojo[Any],
    split: Split,
    examples: int,
    max_cards: int,
    seed: int = 0,
    pass_examples: int = 100,
) -> tuple[Candidates[ContrastivePeek], ContrastiveDraft]:
    """contrastive_step's candidates and draft, no device task."""
    drafter = drafter_of(dojo, seed)
    view = dojo.drafter_view()
    if split is Split.TRAIN:
        cursor = drafter.training_cursor(view, 0)
    else:
        generator = np.random.default_rng(seed)
        cursor = drafter.scoring_pass(view, split, pass_examples, generator)
    candidates = cursor.peek(examples)
    limits = StepLimits(max_cards, max_cards * 8)
    draft = drafter.write_task(candidates, candidates.example_count, limits)
    return candidates, draft
