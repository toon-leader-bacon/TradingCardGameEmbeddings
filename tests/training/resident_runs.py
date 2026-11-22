"""A small, fully in-memory MTG resident run for the assembly, trainer and
script tests: 40 cards, 12 decks, a ring-shaped teacher, a fake text
encoder. Nothing is read from disk; the run directory is the test's."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

import pytest

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.dojos.file_managers.deck_split_index import DeckSplitIndex
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_settings import TeacherViews
from src.training.common import model_building
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.model_building import build_model
from src.training.resident_training import assembly
from src.training.resident_training.positive_kinds import teacher_neighbours
from src.training.resident_training.assembly import AssemblyContext
from src.training.resident_training.card_rows import card_rows_of
from src.training.resident_training.resident_config import (
    ResidentRunConfig,
    parse_resident_config,
)
from tests.encoder_model.fakes import FakeTextEncoder
from tests.training.resident_fixtures import lookup_of, mtg_cards, snapshot_of
from tests.training.resident_structures import (
    deck_snapshot_of,
    matching_stamp,
    split_index_of,
    teacher_of,
)

CARD_COUNT = 40
_NEIGHBOURS_PER_CARD = 6
_DECK_COUNT = 12
_DECK_SIZE = 8


def run_document(run_directory: Path, **overrides: Any) -> ConfigDocument:
    """A valid resident config over the fake MTG game, both source kinds;
    overrides replace top-level keys."""
    result: ConfigDocument = {
        "run_directory": str(run_directory),
        "device": "cpu",
        "seed": 5,
        "precision": "fp32",
        "holdout": {
            "seed": 0,
            "tier_ratios": [2, 1, 1],
            "deck_split_ratios": [8, 1, 1],
        },
        "model": {
            "embedding_head": "linear_projection",
            "checkpoint": "ckpt",
            "card_embedding_size": 8,
        },
        "teacher": {
            "games": ["mtg"],
            "method": {"kind": "ppmi_svd", "dim": 3},
            "neighbours": {"kind": "top_k", "k": _NEIGHBOURS_PER_CARD},
        },
        "sources": [
            {"game": "mtg", "positives": "teacher_neighbours", "weight": 1},
            {"game": "mtg", "positives": "decks", "weight": 3},
        ],
        "sampler": {"groups_per_batch": 4, "cards_per_group": 2},
        "loss": {"temperature": 0.1},
        "optimizer": {"head_lr": 1.0e-2, "weight_decay": 0.01, "max_grad_norm": None},
        "schedule": {"steps_per_round": 6, "max_rounds": 2, "warmup_steps": 2},
        "test": {"batches_per_source": 2},
        "recording": {"log_every": 4, "keep_round_encoders": True},
    }
    result.update(overrides)
    return result


class FakeShelf:
    """The four CardShelf methods assembly calls, over the fake game. MTG
    is the fake game; any other game (a held-out one) is the same cards
    and decks under that game's id, built once per game, and a held-out
    game's decks all take its tier's split, as HoldoutSpec deals them."""

    def __init__(self) -> None:
        self.cards = mtg_cards(CARD_COUNT)
        self.snapshot = snapshot_of(self.cards)
        self.decks = deck_snapshot_of(self.snapshot, _decks())
        self.deck_splits = [
            Split.TEST if deck % 3 == 0 else Split.TRAIN for deck in range(_DECK_COUNT)
        ]
        self._snapshots: dict[GameId, CardSnapshot] = {GameId.MTG: self.snapshot}
        self._deck_snapshots: dict[GameId, DeckSnapshot] = {GameId.MTG: self.decks}

    def card_snapshot(self, game: GameId) -> CardSnapshot:
        if game not in self._snapshots:
            self._snapshots[game] = snapshot_of(self.cards, game)
        return self._snapshots[game]

    def deck_snapshot(self, game: GameId, deck_box_path: Path) -> DeckSnapshot:
        if game not in self._deck_snapshots:
            self._deck_snapshots[game] = deck_snapshot_of(
                self.card_snapshot(game), _decks()
            )
        return self._deck_snapshots[game]

    def deck_split_index(
        self, snapshot: DeckSnapshot, holdout: HoldoutSpec
    ) -> DeckSplitIndex:
        tier = holdout.held_out_games.get(snapshot.source_game)
        splits = self.deck_splits if tier is None else [tier.deck_split] * _DECK_COUNT
        return split_index_of(snapshot, holdout, splits)

    def card_lookup(self, games: Sequence[GameId]) -> CardLookup:
        return lookup_of(self.cards)

    def decks_as_lists(self) -> list[list[int]]:
        """Each deck's card rows, as the deck snapshot holds them."""
        return _decks()


@dataclass
class BuildCounter:
    """How many times assembly built X."""

    calls: int = 0


def patch_run(monkeypatch: pytest.MonkeyPatch) -> BuildCounter:
    """Fake the text encoder and the teacher build; count X builds."""
    result = BuildCounter()
    monkeypatch.setattr(
        model_building, "load_text_encoder", lambda *_: FakeTextEncoder()
    )
    monkeypatch.setattr(teacher_neighbours, "teachers_for", _ring_teachers)
    real_build = assembly.build_card_inputs

    def counting_build(*args: Any, **kwargs: Any) -> Any:
        result.calls += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(assembly, "build_card_inputs", counting_build)
    return result


def run_context(document: ConfigDocument) -> AssemblyContext:
    """The run's AssemblyContext: config, model (seeded) and fake shelf."""
    config = parse_resident_config(document)
    return AssemblyContext(cast(CardShelf, FakeShelf()), config, model_of(config))


def model_of(config: ResidentRunConfig) -> CardEncoderModel:
    """build_model as the script calls it."""
    return build_model(
        config.model, seed=config.seed, compute_precision=config.precision
    ).to(config.device)


def _decks() -> list[list[int]]:
    """Each deck's card rows: 8 consecutive-ish cards (rows 1..40; row 0
    is the sentinel), distinct and ascending."""
    return [
        sorted({(deck * 3 + offset) % CARD_COUNT + 1 for offset in range(_DECK_SIZE)})
        for deck in range(_DECK_COUNT)
    ]


def _ring_teachers(
    game: GameId,
    shelf: CardShelf,
    holdout: HoldoutSpec,
    views: TeacherViews,
    deck_box_path: Path | None = None,
) -> Mapping[Split, Teacher]:
    """teachers_for's stand-in: one ring teacher per view (card r's
    neighbours are the next six cards), stamped for holdout."""
    fake = cast(FakeShelf, shelf)
    rows = card_rows_of(fake.snapshot, holdout)
    card_rows = list(range(1, CARD_COUNT + 1))
    vectors = [[math.cos(row), math.sin(row), 0.5] for row in range(CARD_COUNT)]
    neighbours = [
        [
            ((row + step) % CARD_COUNT, 0.9 - 0.1 * step)
            for step in range(1, _NEIGHBOURS_PER_CARD + 1)
        ]
        for row in range(CARD_COUNT)
    ]
    teacher = teacher_of(
        rows, card_rows, vectors, neighbours, stamp=matching_stamp(holdout)
    )
    return {split: teacher for split in views.by_split}
