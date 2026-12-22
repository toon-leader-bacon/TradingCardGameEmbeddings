"""ContrastiveDojo: a ResidentDojo composing a positive source (what
belongs together) with a style (how examples are laid out and scored),
its DojoChains and a temperature. Headless: no head, nothing to reset.

One example is one block row (a deck for decks, an anchor card for self
pairs). Its drafter composes the source's host half with the style's
(contrastive_drafting.py): TRAIN draws with replacement, a scoring pass
a permutation of the resident examples. Its device task is the style's
expansion of the kept examples.
"""

from typing import Generic, Mapping

import numpy as np
from torch import Tensor, nn

from src.dojos.loss.info_nce import require_temperature
from src.dojos.resident.contrastive.contrastive_drafting import ContrastiveDrafter
from src.dojos.resident.contrastive.contrastive_style import (
    ContrastiveDraft,
    ContrastiveStyle,
)
from src.dojos.resident.contrastive.positive_source import PositiveSource
from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.planned_dojo import ChainIndices, DrafterView, TaskT
from src.dojos.resident.resident_dojo import ResidentFootprint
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
from src.utils.task_staging import TaskCopier


class ContrastiveDojo(Generic[TaskT]):
    """Satisfies ResidentDojo[TaskT, ContrastiveDraft]: source x style."""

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

    def drafter(self, chains: ChainIndices, seed: int) -> ContrastiveDrafter:
        """See PlannedDojo: the source's host half and the style's, under
        its game's chain entries.

        Example:
            >>> dojo.drafter(chains, 0).min_rows_per_example
            2
        """
        # Its game's entries; the drafter refuses a missing split
        game = self._source.game
        return ContrastiveDrafter(
            self._name,
            self._source.host_positives(),
            self._style.host_layout(self._source.per_group),
            {split: index for (g, split), index in chains.items() if g is game},
            seed,
        )

    def drafter_view(self) -> DrafterView:
        """See PlannedDojo: the source's resident ids per split.

        Example:
            >>> dojo.drafter_view().resident[Split.TRAIN] is None
            True
        """
        return DrafterView({split: self._source.resident_ids(split) for split in Split})

    def device_task(self, draft: ContrastiveDraft, copier: TaskCopier) -> TaskT:
        """See PlannedDojo: the style's expansion, with the source's
        teacher vectors on draft's split.

        Example:
            >>> dojo.device_task(draft, copier)
        """
        targets = self._source.device_targets(draft.split)
        return self._style.device_task(draft.order, draft.max_cards, targets, copier)

    def task_loss(self, embeddings: Tensor, task: TaskT) -> DojoLoss:
        """See PlannedDojo: the style's loss at the dojo's temperature.

        Example:
            >>> dojo.task_loss(embeddings, task).value.shape
            torch.Size([])
        """
        return self._style.task_loss(embeddings, task, self._temperature)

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
            >>> dojo.chains().chain_for(GameId.MTG, Split.VALIDATION)
            StagedChain()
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
