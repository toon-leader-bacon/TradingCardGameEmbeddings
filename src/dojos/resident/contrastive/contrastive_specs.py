"""The contrastive dojos' specs: a ContrastiveDojoSpec (the keys every
contrastive kind shares) composing a positive source spec (decks or self
pairs). The style is single card, the first slice's only one.

Knobs: temperature (default 0.07) and per_group k (default 2, at least
2: a block row of one card has no positive pair, so its loss and
baseline would be 0 for ever; checked here, once, for every source). A
contrastive dojo has no head, so its head reset policy must be
NeverReset (the parser refuses any other). A self-pair dojo's task chain
is its variant mods (a named chunk_mods chain), refused at build when
no mod in it draws randomly: identical variants teach nothing.
"""

from dataclasses import dataclass
from typing import Any, Protocol

from src.dojos.loss.info_nce import require_temperature
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.positive_source import PositiveSource
from src.dojos.resident.contrastive.self_pair_positives import SelfPairPositives
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.head_reset_policy import HeadResetPolicy, NeverReset
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import ChunkMod

DEFAULT_TEMPERATURE = 0.07
DEFAULT_PER_GROUP = 2


class PositiveSourceSpec(Protocol):
    """How a contrastive dojo's positive source and task chain are built."""

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """The dojo's task chain (on every split).

        Inputs: dojo (its name, for errors), context.
        Output: tuple of ChunkMod. Side effects: none.
        Exceptions: ValueError naming the dojo for an unusable chain.

        Example:
            >>> spec.positives.task_chain("self_pairs.mtg", context)
            (mask, dropout)
        """
        ...

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """The built source.

        Inputs: game, per_group (k), context.
        Output: PositiveSource. Side effects: reads its data (a deck
            table is built on the first request).
        Exceptions: the source's (ValueError for unusable data).

        Example:
            >>> spec.positives.source_of(GameId.MTG, 2, context).game
            <GameId.MTG: 'mtg'>
        """
        ...


@dataclass(frozen=True)
class DeckPositivesSpec:
    """Satisfies PositiveSourceSpec: the game's main-box decks; no task
    chain."""

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: ().

        Example:
            >>> DeckPositivesSpec().task_chain("decks.mtg", context)
            ()
        """
        return ()

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: DeckPositives over the shared table.

        Example:
            >>> DeckPositivesSpec().source_of(GameId.MTG, 2, context).game
            <GameId.MTG: 'mtg'>
        """
        table = context.deck_tables.table_of(DeckSourceId.main(game))
        card_count = context.card_snapshots[game].card_count
        return DeckPositives(table, card_count, per_group, context.tables.device)


@dataclass(frozen=True)
class SelfPairPositivesSpec:
    """Satisfies PositiveSourceSpec: the game's own-tier cards; the task
    chain is the chunk_mods chain named variants."""

    variants: str

    def task_chain(self, dojo: str, context: DojoBuildContext) -> tuple[ChunkMod, ...]:
        """See PositiveSourceSpec: the variants chain, refused when no mod
        in it draws randomly.

        Example:
            >>> SelfPairPositivesSpec("jittered").task_chain("self.mtg", context)
            (mask, dropout)
        """
        result = context.named_chain(dojo, self.variants)
        if not any(mod.draws_randomly for mod in result):
            raise ValueError(
                f"dojo {dojo!r}: variant chain {self.variants!r} draws nothing "
                "random, so every copy of a card would be identical"
            )
        return result

    def source_of(
        self, game: GameId, per_group: int, context: DojoBuildContext
    ) -> PositiveSource:
        """See PositiveSourceSpec: SelfPairPositives over the game's cards.

        Example:
            >>> SelfPairPositivesSpec("jittered").source_of(GameId.MTG, 2, context).per_group
            2
        """
        return SelfPairPositives(
            context.card_snapshots[game],
            context.holdout,
            per_group,
            context.tables.device,
        )


@dataclass(frozen=True)
class ContrastiveDojoSpec:
    """Satisfies ResidentDojoSpec: one contrastive dojo (kind
    <source>.single_card) on one game."""

    name: str
    game: GameId
    augmentation: str | None
    head_reset: HeadResetPolicy
    positives: PositiveSourceSpec
    temperature: float = DEFAULT_TEMPERATURE
    per_group: int = DEFAULT_PER_GROUP

    def __post_init__(self) -> None:
        """Refuse a temperature that is not > 0 and finite, per_group < 2,
        and any head reset policy but NeverReset (no head).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the dojo and the bad knob.
        """
        try:
            require_temperature(self.temperature)
        except ValueError as error:
            raise ValueError(f"dojo {self.name!r}: {error}") from error
        if self.per_group < 2:
            raise ValueError(
                f"dojo {self.name!r}: per_group must be >= 2 (a group of one card "
                f"has no positive pair), got {self.per_group}"
            )
        if not isinstance(self.head_reset, NeverReset):
            raise ValueError(
                f"dojo {self.name!r}: a contrastive dojo has no head, so its "
                "head_reset must be never"
            )

    @property
    def games(self) -> frozenset[GameId]:
        """See ResidentDojoSpec: {game}.

        Example:
            >>> spec.games
            frozenset({<GameId.MTG: 'mtg'>})
        """
        return frozenset({self.game})

    @property
    def derived(self) -> bool:
        """See ResidentDojoSpec: False (misfits come later).

        Example:
            >>> spec.derived
            False
        """
        return False

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any]:
        """See ResidentDojoSpec.

        Example:
            >>> spec.built(context).deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        # The chains first: a bad chain fails before any data is read
        task = self.positives.task_chain(self.name, context)
        chains = context.chain_pair(self.name, task, self.augmentation)

        # The source and the style over the game's X
        source = self.positives.source_of(self.game, self.per_group, context)
        style = SingleCardStyle(context.tables.chunks_of(self.game))
        return ContrastiveDojo(
            self.name, context.holdout, source, style, chains, self.temperature
        )
