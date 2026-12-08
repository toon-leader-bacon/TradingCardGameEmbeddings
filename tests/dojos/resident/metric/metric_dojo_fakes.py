"""Metric dojo fixtures: contrastive_fakes' build context (two_games, its
small MTG deck box) and metric files written over its card snapshots.

Decks (contrastive_fakes.DECKS): 0 TRAIN [3, 9, 10, 11]; 1 TRAIN
[2, 3, 9] (row 2 is VALIDATION tier: hidden on TRAIN); 2 TEST; 3
VALIDATION; 4 TRAIN [5, 10] (5 is the Unknown sentinel).
"""

from pathlib import Path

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
from src.dojos.resident.metric.example_shapes import ExampleShape
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.metric_recipes import MetricKnobs, MetricRecipe
from src.dojos.resident.metric.metric_specs import MetricDojoSpec
from src.dojos.tensor_tables.columns import InputColumn, LabelColumn, SplitRule
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.schema.game_id import GameId
from tests.dojos.resident.contrastive.contrastive_fakes import (
    EMBEDDING_DIM,
    build_context,
)
from tests.dojos.tensor_tables.metric_fakes import deck_uuid

MTG = GameId.MTG


class MetricFixture:
    """A build context and a writer of MTG metric files over it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.context: DojoBuildContext = build_context(root)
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


def embeddings(rows: int, seed: int = 0) -> torch.Tensor:
    """Random float32 [rows, EMBEDDING_DIM] that require grad."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, EMBEDDING_DIM, generator=generator).requires_grad_()
