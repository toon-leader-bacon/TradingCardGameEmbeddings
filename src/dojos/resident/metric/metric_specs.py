"""MetricDojoSpec: a MetricRecipe plus the run config's knobs, a
ResidentDojoSpec; and recipes_by_name, recipes keyed by declaration name
(recipes/registered_recipes.py registers them). The config chooses a
recipe and sets its knobs, never its columns.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    FrontierDepth,
)
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.head_reset_policy import HeadResetPolicy
from src.dojos.resident.metric.example_shapes import HeadSpec
from src.dojos.resident.metric.metric_dojo import GameParts, MetricDojo
from src.dojos.resident.metric.metric_recipes import MetricKnobs, MetricRecipe
from src.dojos.resident.metric.readouts import TrainLabels, readout_family_of
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.label_encoding import label_encoding_of
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.game_id import GameId
from src.schema.splits import Split

# The table store's entry name of a declaration's tables: prefix + name
TABLE_PREFIX = "metric."


@dataclass(frozen=True)
class MetricDojoSpec:
    """Satisfies ResidentDojoSpec: one recipe on some games.

    games: the games it reads (a single-game source's own game; a subset
    of a multi-game source's).
    takes_shared_augmentations: False for `shared_augmentations: off`.
    base_depth: where its cards' pointers start (FIELD_DEPTH default).
    """

    name: str
    recipe: MetricRecipe
    games: frozenset[GameId]
    augmentation: str | None
    head_reset: HeadResetPolicy
    knobs: MetricKnobs = MetricKnobs()
    takes_shared_augmentations: bool = True
    base_depth: FrontierDepth = FIELD_DEPTH

    def __post_init__(self) -> None:
        """Refuse no games, games other than a single-game source's, and
        a game the recipe's masked fields do not cover.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the dojo.
        """
        if not self.games:
            raise ValueError(f"dojo {self.name!r} reads no game")
        source_game = self.recipe.declaration.source.game
        if source_game is not None and self.games != frozenset({source_game}):
            raise ValueError(
                f"dojo {self.name!r}: its metric is {source_game.value}'s, not "
                f"{sorted(game.value for game in self.games)}"
            )
        masked = self.recipe.masked
        if masked is not None:
            masked.require_covers(self.games, self.name)

    @property
    def derived(self) -> bool:
        """See ResidentDojoSpec: False."""
        return False

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any, Any]:
        """See ResidentDojoSpec: the declaration's tables (stored, under
        metric.<declaration name>) restricted to games, the deck tables
        they name, a head over context.embedding_dim (its knobs' head
        capacity, else the run's for its label's readout family), the
        dojo.

        Exceptions: ValueError for a chain that does not build (masked
            fields in a whole-card run), a game
            with no examples in any split, or as the readouts (a constant
            regression label).

        Example:
            >>> spec.built(context).name
            'card_average.mtg'
        """
        # The chains first: a bad chain fails before any data is read
        task = context.built_chain(self.name, self.recipe.task_specs())
        chains = context.dojo_chains(self, task)
        declaration = self.recipe.declaration

        # Its tables (stored), restricted to its games
        tensorizer = context.tensorizer
        stored = context.table_store.tables_for(
            TABLE_PREFIX + declaration.name,
            tensorizer.stamp_of(declaration),
            SplitTables,
            lambda: tensorizer.tables(declaration),
        )
        tables = stored.of_games(
            self.games, label_encoding_of(declaration.label).statistics
        )
        self._require_examples(tables)

        # Each game's parts, then the head over TRAIN's labels
        games = {game: _parts_of(game, tables, context) for game in self.games}
        train = TrainLabels(
            tables.splits[Split.TRAIN].labels,
            tables.statistics,
            context.regression_loss,
        )
        capacity = self.knobs.head
        if capacity is None:
            family = readout_family_of(declaration.label)
            capacity = context.metric_heads.capacity_of(family)
        head_spec = HeadSpec(
            context.embedding_dim,
            self.knobs.pooling,
            capacity,
            declaration.label,
            train,
        )
        head = self.recipe.shape.head(head_spec)
        return MetricDojo(
            self.name,
            context.holdout,
            self.recipe,
            tables,
            head,
            chains,
            games,
            self.knobs,
        )

    def _require_examples(self, tables: SplitTables) -> None:
        """Raise unless each of its games has examples in some split.

        Private helper - single caller is built.
        Inputs: tables. Output: none. Side effects: none.
        Exceptions: ValueError naming the dojo and the games.
        """
        present = {
            game for table in tables.splits.values() for game in table.game_ranges
        }
        missing = self.games - present
        if missing:
            raise ValueError(
                f"dojo {self.name!r}: no example of "
                f"{sorted(game.value for game in missing)} in any split"
            )


def _parts_of(
    game: GameId, tables: SplitTables, context: DojoBuildContext
) -> GameParts:
    """game's X and the deck tables its deck inputs read.

    Private helper - single caller is MetricDojoSpec.built.
    Inputs: game, tables, context. Output: GameParts.
    Side effects: builds deck tables on their first request.
    Exceptions: as DeckTables.table_of.
    """
    decks = {
        name: context.deck_tables.table_of(by_game[game])
        for name, by_game in tables.deck_sources.items()
        if game in by_game
    }
    return GameParts(context.tables.chunks_of(game), decks)


def recipes_by_name(recipes: tuple[MetricRecipe, ...]) -> Mapping[str, MetricRecipe]:
    """recipes keyed by their declaration names.

    Inputs: recipes. Output: read-only Mapping. Side effects: none.
    Exceptions: ValueError for a name two recipes share.

    Example:
        >>> list(recipes_by_name((recipe,)))
        ['card_average']
    """
    result: dict[str, MetricRecipe] = {}
    for recipe in recipes:
        name = recipe.declaration.name
        if name in result:
            raise ValueError(f"two metric recipes are named {name!r}")
        result[name] = recipe
    return MappingProxyType(result)
