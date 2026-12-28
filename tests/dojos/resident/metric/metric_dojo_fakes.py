"""Metric dojo fixtures: contrastive_fakes' build context (two_games, its
small MTG deck box) and metric files written over its card snapshots.

Decks (contrastive_fakes.DECKS): 0 TRAIN [3, 9, 10, 11]; 1 TRAIN
[2, 3, 9] (row 2 is VALIDATION tier: hidden on TRAIN); 2 TEST; 3
VALIDATION; 4 TRAIN [5, 10] (5 is the Unknown sentinel).
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from src.data_refinement.metrics.version_metadata import (
    MetricVersionMetadata,
    MultiGameVersionMetadata,
    write_dataframe_with_multi_game_versions,
    write_dataframe_with_version_metadata,
)
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.metric.example_shapes import (
    DeckShape,
    ExampleShape,
    GroupPairShape,
    LabelFlip,
    OptionsShape,
    SingleCardShape,
)
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_drafting import (
    MetricDraft,
    MetricDrafter,
    MetricDraw,
)
from src.dojos.resident.metric.metric_task import MetricTask
from src.dojos.resident.metric.metric_recipes import MetricKnobs, MetricRecipe
from src.dojos.resident.metric.metric_specs import MetricDojoSpec
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByGroupColumn,
    ByDeck,
    ByRow,
    CardColumn,
    CardListColumn,
    ClassLabel,
    DeckColumn,
    DistributionLabel,
    DropCard,
    DropExample,
    FloatLabel,
    InputColumn,
    LabelColumn,
    MaskedVectorLabel,
    MultiHotLabel,
    PickIndexLabel,
    Placeholder,
    SplitRule,
)
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.step_planning.candidates import Candidates
from src.utils.step_planning.step_limits import StepLimits
from tests.dojos.resident.contrastive.contrastive_fakes import (
    EMBEDDING_DIM,
    build_context,
)
from tests.dojos.tensor_tables.metric_fakes import deck_uuid
from src.utils.task_staging import DirectTaskCopier

_COPIES = DirectTaskCopier(torch.device("cpu"))

MTG = GameId.MTG


class MetricFixture:
    """A build context and a writer of MTG metric files over it."""

    def __init__(self, root: Path, device: torch.device = torch.device("cpu")) -> None:
        self.root = root
        self.context: DojoBuildContext = build_context(root, device)
        self.cards = self.context.card_snapshots[MTG]

    def uuid(self, row: int) -> str:
        """MTG row's card uuid."""
        return str(self.cards.card_uuids[row])

    def deck(self, deck: int) -> str:
        """The fake deck box's deck uuid."""
        return deck_uuid(deck)

    def declaration(
        self,
        name: str,
        frame: pd.DataFrame,
        inputs: tuple[InputColumn, ...],
        label: LabelColumn,
        split_rule: SplitRule,
        anchor: str | None,
        deck_box: str | None = None,
    ) -> MetricDeclaration:
        """frame written as an MTG metric file, declared."""
        path = self.root / f"{name}.parquet"
        metadata = MetricVersionMetadata(
            MTG,
            self.cards.stamp.card_binder_version,
            requires_deck_box=deck_box is not None,
            deck_box=deck_box,
        )
        write_dataframe_with_version_metadata(frame, path, metadata)
        return MetricDeclaration(
            name, MetricSourceSpec(path, MTG), inputs, label, split_rule, anchor
        )

    def two_game_source(self, name: str, frame: pd.DataFrame) -> MetricSourceSpec:
        """frame (its "game" column naming each row's game) written as an
        MTG and Gundam metric file."""
        path = self.root / f"{name}.parquet"
        versions = {
            game: snapshot.stamp.card_binder_version
            for game, snapshot in self.context.card_snapshots.items()
        }
        write_dataframe_with_multi_game_versions(
            frame, path, MultiGameVersionMetadata(versions)
        )
        return MetricSourceSpec(path, None, "game")

    def dojo(
        self,
        declaration: MetricDeclaration,
        shape: ExampleShape,
        games: frozenset[GameId] = frozenset({MTG}),
        masked: MaskedFields | None = None,
        **knobs: object,
    ) -> MetricDojo:
        """declaration read through shape on games (masking masked),
        built in the context."""
        spec = MetricDojoSpec(
            f"{declaration.name}.mtg",
            MetricRecipe(declaration, shape, masked),
            games,
            None,
            NeverReset(),
            MetricKnobs(**knobs),  # type: ignore[arg-type]
        )
        dojo = spec.built(self.context)
        assert isinstance(dojo, MetricDojo)
        return dojo


# A step's B_max and P_max for the drafted helper
DRAFTED_LIMITS = StepLimits(64, 512)


class Drafted(NamedTuple):
    """One drafted step: the peeked candidates, every one kept."""

    candidates: Candidates[MetricDraw]
    draft: MetricDraft
    task: MetricTask


def drafter_of(dojo: MetricDojo, seed: int = 0) -> MetricDrafter:
    """dojo's drafter, MTG then Gundam numbered 0 and 1 on every split."""
    games = (MTG, GameId.GUNDAM)
    return dojo.drafter(
        {(game, split): index for index, game in enumerate(games) for split in Split},
        seed,
    )


def drafted(
    dojo: MetricDojo,
    split: Split,
    examples: int,
    seed: int = 0,
    window: int = 0,
    pass_examples: int = 100,
) -> Drafted:
    """examples peeked from dojo's TRAIN cursor at window (drafter seed),
    or from a scoring pass of pass_examples on another split (draws(seed)),
    all kept: the draft on DRAFTED_LIMITS and its device task (copied on
    the CPU)."""
    candidates, draft = metric_draft(dojo, split, examples, seed, window, pass_examples)
    return Drafted(candidates, draft, dojo.device_task(draft, _COPIES))


def metric_draft(
    dojo: MetricDojo,
    split: Split,
    examples: int,
    seed: int = 0,
    window: int = 0,
    pass_examples: int = 100,
) -> tuple[Candidates[MetricDraw], MetricDraft]:
    """drafted's candidates and draft, no device task."""
    drafter = drafter_of(dojo, seed)
    view = dojo.drafter_view()
    if split is Split.TRAIN:
        cursor = drafter.training_cursor(view, window)
    else:
        generator = np.random.default_rng(seed)
        cursor = drafter.scoring_pass(view, split, pass_examples, generator)
    candidates = cursor.peek(examples)
    draft = drafter.write_task(candidates, candidates.example_count, DRAFTED_LIMITS)
    return candidates, draft


def loss_of(dojo: MetricDojo, step: Drafted) -> torch.Tensor:
    """dojo's loss on step over random embeddings of DRAFTED_LIMITS' cards."""
    return dojo.task_loss(embeddings(DRAFTED_LIMITS.max_cards), step.task).value


def embeddings(rows: int, seed: int = 0) -> torch.Tensor:
    """Random float32 [rows, EMBEDDING_DIM] that require grad."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, EMBEDDING_DIM, generator=generator).requires_grad_()


def card_dojo(
    fixture: MetricFixture, masked: MaskedFields | None = None, **knobs: object
) -> MetricDojo:
    """Each MTG card labelled with its row number."""
    frame = pd.DataFrame(
        {
            "uuid": [fixture.uuid(row) for row in range(13)],
            "v": [float(r) for r in range(13)],
        }
    )
    declaration = fixture.declaration(
        "card_value",
        frame,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        FloatLabel("v"),
        ByCardTier(),
        "card",
    )
    return fixture.dojo(
        declaration, SingleCardShape("card"), frozenset({MTG}), masked, **knobs
    )


def deck_dojo(fixture: MetricFixture, policy: object = Placeholder()) -> MetricDojo:
    """Each fake deck labelled with its index."""
    frame = pd.DataFrame(
        {"deck": [fixture.deck(d) for d in range(5)], "v": [0.0, 1.0, 2.0, 3.0, 4.0]}
    )
    declaration = fixture.declaration(
        "deck_value",
        frame,
        (InputColumn("deck", DeckColumn("deck", distinct=True), policy),),  # type: ignore[arg-type]
        FloatLabel("v"),
        ByDeck("deck"),
        None,
        deck_box="main",
    )
    return fixture.dojo(declaration, DeckShape("deck"))


def pair_dojo(fixture: MetricFixture) -> MetricDojo:
    """Deck pairs labelled with a win rate, split by the first deck."""
    pairs = [(0, 1), (1, 4), (4, 0), (3, 2), (2, 0)]
    frame = pd.DataFrame(
        {
            "a": [fixture.deck(a) for a, _ in pairs],
            "b": [fixture.deck(b) for _, b in pairs],
            "win": [0.2, 0.6, 0.9, 0.5, 0.4],
        }
    )
    declaration = fixture.declaration(
        "pair_win",
        frame,
        (
            InputColumn("first", DeckColumn("a"), Placeholder()),
            InputColumn("second", DeckColumn("b"), Placeholder()),
        ),
        FloatLabel("win"),
        ByDeck("first"),
        None,
        deck_box="main",
    )
    return fixture.dojo(
        declaration, GroupPairShape("first", "second", LabelFlip.COMPLEMENT)
    )


def two_game_dojo(fixture: MetricFixture) -> MetricDojo:
    """Pairs of same-game cards as lists, over MTG and Gundam, split by
    row (hidden cards dropped from each list)."""
    gundam = fixture.context.card_snapshots[GameId.GUNDAM].card_uuids
    rows = []
    for index in range(60):
        if index % 3 == 0:
            game, cards = "gundam", [
                str(gundam[index % 3]),
                str(gundam[(index + 1) % 3]),
            ]
        else:
            game, cards = "mtg", [
                fixture.uuid(index % 13),
                fixture.uuid((index + 5) % 13),
            ]
        rows.append({"game": game, "cards": cards, "v": float(index)})
    declaration = MetricDeclaration(
        "two_game_lists",
        fixture.two_game_source("two_game_lists", pd.DataFrame(rows)),
        (InputColumn("cards", CardListColumn("cards"), DropCard()),),
        FloatLabel("v"),
        ByRow(seed=3),
        None,
    )
    return fixture.dojo(
        declaration, DeckShape("cards"), frozenset({MTG, GameId.GUNDAM})
    )


def pick_dojo(
    fixture: MetricFixture, with_context: bool = False, empty_pools: bool = False
) -> MetricDojo:
    """Draft picks among TRAIN cards, many drafts (hashed splits); with a
    pool as context, every other one empty when empty_pools."""
    pack = [fixture.uuid(row) for row in (3, 9, 10)]
    count = 30
    frame = pd.DataFrame(
        {
            "pack": [pack] * count,
            "pick": [fixture.uuid(9)] * count,
            "pool": [
                [] if empty_pools and i % 2 else [fixture.uuid(11)]
                for i in range(count)
            ],
            "draft": [f"d{i}" for i in range(count)],
        }
    )
    inputs = [InputColumn("pack", CardListColumn("pack"), DropCard())]
    if with_context:
        inputs.append(
            InputColumn("pool", CardListColumn("pool"), DropCard(), min_cards=0)
        )
    declaration = fixture.declaration(
        "picks" + ("_pool" if with_context else "") + ("_empty" if empty_pools else ""),
        frame,
        tuple(inputs),
        PickIndexLabel("pick", "pack"),
        ByGroupColumn("draft"),
        "pack",
    )
    shape = OptionsShape("pack", "pool" if with_context else None)
    return fixture.dojo(declaration, shape)


def masked_vector_dojo(fixture: MetricFixture) -> MetricDojo:
    """Each MTG card with a 3-bucket vector, some buckets unobserved
    (fewer than 5 samples)."""
    rows = range(13)
    frame = pd.DataFrame(
        {
            "uuid": [fixture.uuid(row) for row in rows],
            "v": [[0.1 * row, 0.5, 1.0 - 0.05 * row] for row in rows],
            "n": [[9, 1 if row % 2 else 9, 9 if row % 3 else 2] for row in rows],
        }
    )
    declaration = fixture.declaration(
        "card_vector",
        frame,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        MaskedVectorLabel("v", "n", size=3, min_sample_count=5),
        ByCardTier(),
        "card",
    )
    return fixture.dojo(declaration, SingleCardShape("card"))


def distribution_dojo(fixture: MetricFixture) -> MetricDojo:
    """Each MTG card with a distribution over three colours."""
    rows = range(13)
    frame = pd.DataFrame(
        {
            "uuid": [fixture.uuid(row) for row in rows],
            "classes": [["w", "u", "b"] for _ in rows],
            "p": [[0.1 * (row % 5), 0.5, 1.0] for row in rows],
        }
    )
    declaration = fixture.declaration(
        "card_colours",
        frame,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        DistributionLabel("classes", "p", ("w", "u", "b")),
        ByCardTier(),
        "card",
    )
    return fixture.dojo(declaration, SingleCardShape("card"))


def multi_label_dojo(fixture: MetricFixture) -> MetricDojo:
    """Each MTG card with a set of keywords."""
    keywords = [["flying"], ["haste", "flying"], [], ["trample"]]
    rows = range(13)
    frame = pd.DataFrame(
        {
            "uuid": [fixture.uuid(row) for row in rows],
            "k": [keywords[row % 4] for row in rows],
        }
    )
    declaration = fixture.declaration(
        "card_keywords",
        frame,
        (InputColumn("card", CardColumn("uuid"), DropExample()),),
        MultiHotLabel("k", ("flying", "haste", "trample")),
        ByCardTier(),
        "card",
    )
    return fixture.dojo(declaration, SingleCardShape("card"))


def class_pair_dojo(fixture: MetricFixture) -> MetricDojo:
    """Deck pairs labelled with which side won, a two-class label whose
    swap exchanges the classes."""
    pairs = [(0, 1), (1, 4), (4, 0), (3, 2), (2, 0)]
    frame = pd.DataFrame(
        {
            "a": [fixture.deck(a) for a, _ in pairs],
            "b": [fixture.deck(b) for _, b in pairs],
            "won": ["first", "second", "first", "first", "second"],
        }
    )
    declaration = fixture.declaration(
        "pair_winner",
        frame,
        (
            InputColumn("first", DeckColumn("a"), Placeholder()),
            InputColumn("second", DeckColumn("b"), Placeholder()),
        ),
        ClassLabel("won", ("first", "second")),
        ByDeck("first"),
        None,
        deck_box="main",
    )
    return fixture.dojo(
        declaration, GroupPairShape("first", "second", LabelFlip.SWAP_CLASSES)
    )
