"""ContrastiveDojo: a ResidentDojo composing a positive source (what
belongs together) with a style (how a draw is laid out and scored), its
DojoChains and a temperature. Headless: no head, nothing to reset.

One example is one block row (a deck for decks, an anchor card for self
pairs). Training draws G = style.groups_for(budget, k) block rows per
step. Scoring follows the prototype's rule: the same sampling as
training (with replacement) from the trainer's fixed draws, full orders
until max_examples examples, the last one shorter (absent rows pad it).
"""

from typing import Generic, Iterator, Mapping

import numpy as np
from torch import Tensor, nn

from src.dojos.loss.info_nce import require_temperature
from src.dojos.resident.contrastive.contrastive_style import ContrastiveStyle
from src.dojos.resident.contrastive.positive_source import PositiveSource
from src.dojos.resident.chain_sources import DojoChains
from src.dojos.resident.orders import CardOrder, DojoLoss, StepDraws, TaskT
from src.dojos.resident.resident_dojo import ResidentFootprint, require_scoring_request
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split


class ContrastiveDojo(Generic[TaskT]):
    """Satisfies ResidentDojo[TaskT]: source x style."""

    def __init__(
        self,
        name: str,
        holdout: HoldoutSpec,
        source: PositiveSource,
        style: ContrastiveStyle[TaskT],
        chains: DojoChains,
        temperature: float,
    ) -> None:
        """Inputs: name, holdout (the run's), source (built, k fixed),
            style (over source's game), chains (its game's composed
            chains; the task part is the variant mods for self pairs,
            empty for decks),
            temperature (> 0, finite).
        Output: none. Side effects: none.
        Exceptions: ValueError for a bad temperature or a style over
            another game than the source's.

        Example:
            >>> ContrastiveDojo("decks.mtg", holdout, decks, style, chains, 0.07)
        """
        # Validate inputs: the temperature, one game throughout
        require_temperature(temperature)
        if style.game != source.game:
            raise ValueError(
                f"dojo {name!r}: its style lays out {style.game.value} cards but "
                f"its source draws {source.game.value} cards"
            )
        self._name = name
        self._holdout = holdout
        self._source = source
        self._style = style
        self._chains = chains
        self._temperature = temperature

    @property
    def name(self) -> str:
        """See ResidentDojo.

        Example:
            >>> dojo.name
            'decks.mtg'
        """
        return self._name

    @property
    def holdout(self) -> HoldoutSpec:
        """See ResidentDojo.

        Example:
            >>> dojo.holdout.seed
            0
        """
        return self._holdout

    def train_order(self, budget: int, draws: StepDraws) -> CardOrder[TaskT]:
        """See ResidentDojo: G block rows of TRAIN under the TRAIN chain.
        Also refuses a dojo with no TRAIN example (a held-out game's).

        Example:
            >>> dojo.train_order(1024, draws).size
            1024
        """
        groups = self._style.groups_for(budget, self._source.per_group)
        if self._source.example_count(Split.TRAIN) == 0:
            raise ValueError(f"dojo {self._name!r} has no TRAIN example to train on")
        draw = self._source.draw(Split.TRAIN, groups, draws)
        chain = self._chains.chain_for(self._source.game, Split.TRAIN)
        return self._style.order_of(draw, budget, chain, draws.device)

    def scoring_orders(
        self, split: Split, budget: int, max_examples: int, draws: StepDraws
    ) -> Iterator[CardOrder[TaskT]]:
        """See ResidentDojo: orders of G block rows (the last one fewer)
        until max_examples; none when split has no example. Every input
        is checked here, before the first order is asked for.

        Example:
            >>> sum(o.examples for o in dojo.scoring_orders(Split.VALIDATION, 1024, 500, draws))
            500
        """
        require_scoring_request(split, max_examples)
        groups = self._style.groups_for(budget, self._source.per_group)
        if self._source.example_count(split) == 0:
            return iter(())
        return self._scoring_orders(split, budget, groups, max_examples, draws)

    def loss(self, embeddings: Tensor, order: CardOrder[TaskT]) -> DojoLoss:
        """See ResidentDojo: the style's loss at the dojo's temperature.

        Example:
            >>> dojo.loss(embeddings, order).value.shape
            torch.Size([])
        """
        return self._style.loss(embeddings, order, self._temperature)

    def head(self) -> nn.Module | None:
        """See ResidentDojo: None (headless).

        Example:
            >>> dojo.head() is None
            True
        """
        return None

    def reset_head(self) -> None:
        """See ResidentDojo: nothing.

        Example:
            >>> dojo.reset_head()
        """

    def chains(self) -> DojoChains:
        """See ResidentDojo: its game's chains.

        Example:
            >>> dojo.chains().chain_for(GameId.MTG, Split.VALIDATION).flat
            ()
        """
        return self._chains

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See ResidentDojo: the source's.

        Example:
            >>> dojo.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        return self._source.deck_sources()

    def footprint(self) -> ResidentFootprint:
        """See ResidentDojo: the source's own tables.

        Example:
            >>> dojo.footprint().head_parameters
            0
        """
        return self._source.footprint()

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """See ResidentDojo: the source's.

        Example:
            >>> dojo.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        return self._source.slice_bytes(part, example_slice)

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """See ResidentDojo: the source's tables (no head).

        Example:
            >>> dojo.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._source.move_to(tier, parts, slices)

    def example_count(self, split: Split) -> int:
        """See ResidentDojo: the source's.

        Example:
            >>> dojo.example_count(Split.TRAIN)
            48213
        """
        return self._source.example_count(split)

    def card_rows_used(self, split: Split) -> Mapping[GameId, np.ndarray]:
        """See ResidentDojo: {its game: the source's coverage}.

        Example:
            >>> dojo.card_rows_used(Split.TRAIN)[GameId.MTG].sum()
            8021
        """
        return {self._source.game: self._source.card_rows_used(split)}

    def _scoring_orders(
        self,
        split: Split,
        budget: int,
        groups: int,
        max_examples: int,
        draws: StepDraws,
    ) -> Iterator[CardOrder[TaskT]]:
        """Full orders of groups block rows, then the remainder, until
        max_examples.

        Private helper - single caller is scoring_orders.
        Inputs: as scoring_orders (checked), groups (G per order).
        Output: generator. Side effects: advances draws.
        Exceptions: none.
        """
        chain = self._chains.chain_for(self._source.game, split)
        remaining = max_examples
        while remaining > 0:
            count = min(groups, remaining)
            draw = self._source.draw(split, count, draws)
            yield self._style.order_of(draw, budget, chain, draws.device)
            remaining -= count
