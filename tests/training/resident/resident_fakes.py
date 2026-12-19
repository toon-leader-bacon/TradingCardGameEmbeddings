"""Small real parts for the resident trainer's tests: X over two tiny
games, a chunked model on the CPU, and a fake regression dojo over MTG
rows with knobs for the failures a trainer must survive."""

from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch import nn

from src.dojos.resident.chain_sources import ChainSources, DojoChains
from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Singletons,
    StepDraws,
)
from src.dojos.resident.resident_dojo import ResidentDojo, ResidentFootprint
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.plan import Phase, SaturationSpec, Uniform
from src.training.resident.chunked_model_spec import build_chunked_model
from src.training.resident.order_composition import OrderComposer
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.model_fakes import model_spec
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset())

# MTG rows of the two_games tables, the Unknown sentinel left out
MTG_ROWS = 12


def run_tables(root: Path, device: torch.device = CPU) -> ChunkTables:
    """X over two_games' MTG and Gundam, on device."""
    files = two_games(root)
    return ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()}, frozen_encoder(), device
    )


def chunked_model(tables: ChunkTables, seed: int = 0) -> ChunkedCardModel:
    """model_spec()'s model over tables' registry, seeded."""
    torch.manual_seed(seed)
    return build_chunked_model(
        model_spec(), frozen_encoder(), tables.registry, None, tables.device
    )


def composer(tables: ChunkTables) -> OrderComposer:
    """An OrderComposer over tables, no extra slots."""
    return OrderComposer(CardAssembler(tables, 0))


def phase(*names: str, **changes: Any) -> Phase:
    """A one-round, few-step phase over names; changes replace fields."""
    fields: dict[str, Any] = {
        "name": "p",
        "dojo_names": names,
        "diet_rule": Uniform(),
        "encoder_trainable": True,
        "encoder_lr": 1e-3,
        "head_lr": 1e-2,
        "steps_per_round": 3,
        "max_rounds": 1,
        "saturation": SaturationSpec(0.01, 2, 0.05, 1.0),
    }
    fields.update(changes)
    return Phase(**fields)


class FakeDojo:
    """A regression dojo over MTG rows: its head maps each embedding to
    the row's fixed target. headless: the loss is the embeddings' mean
    square. raising: train_order raises. non_finite: the loss is NaN.
    Records reset_head and move_to calls."""

    def __init__(
        self,
        name: str,
        output_dim: int,
        headless: bool = False,
        raising: bool = False,
        non_finite: bool = False,
        holdout: HoldoutSpec = HOLDOUT,
        scoring_examples: int = 4,
        device: torch.device = CPU,
    ) -> None:
        self._name = name
        self._holdout = holdout
        self._device = device
        self._head = None if headless else nn.Linear(output_dim, 1).to(device)
        self._raising = raising
        self._non_finite = non_finite
        self._scoring_examples = scoring_examples
        self.targets = torch.linspace(-1.0, 1.0, MTG_ROWS, device=device)
        self._baseline = torch.tensor(0.5, device=device)
        self.resets = 0
        self.moves: list[tuple[StageTier, frozenset[DojoPart]]] = []
        # Each scoring pass's (split, max_examples)
        self.scorings: list[tuple[Split, int]] = []
        self.dojo_chains = DojoChains.of({GameId.MTG: ChainSources(EMPTY_CHAIN)})

    @property
    def name(self) -> str:
        return self._name

    @property
    def holdout(self) -> HoldoutSpec:
        return self._holdout

    def train_order(self, budget: int, draws: StepDraws) -> CardOrder[torch.Tensor]:
        if self._raising:
            raise RuntimeError("a broken dojo")
        rows = torch.from_numpy(draws.host.integers(0, MTG_ROWS, size=budget))
        return self._order(rows)

    def scoring_orders(
        self, split: Split, budget: int, max_examples: int, draws: StepDraws
    ) -> Iterator[CardOrder[torch.Tensor]]:
        self.scorings.append((split, max_examples))
        remaining = min(max_examples, self._scoring_examples)
        while remaining > 0:
            examples = min(remaining, budget)
            rows = torch.arange(budget, dtype=torch.int64) % MTG_ROWS
            yield CardOrder(self._order(rows).segments, examples, rows)
            remaining -= examples

    def _order(self, rows: torch.Tensor) -> CardOrder[torch.Tensor]:
        on_device = rows.to(torch.int64).to(self._device, non_blocking=True)
        segment = CardSegment(GameId.MTG, on_device, EMPTY_CHAIN, Singletons())
        return CardOrder((segment,), int(rows.shape[0]), on_device)

    def loss(
        self, embeddings: torch.Tensor, order: CardOrder[torch.Tensor]
    ) -> DojoLoss:
        if self._head is None:
            value = embeddings.pow(2).mean()
        else:
            targets = self.targets[order.task]
            value = (self._head(embeddings).squeeze(1) - targets).pow(2).mean()
        if self._non_finite:
            value = value * float("nan")
        return DojoLoss(value, self._baseline)

    def head(self) -> nn.Module | None:
        return self._head

    def reset_head(self) -> None:
        self.resets += 1
        if self._head is not None:
            self._head.reset_parameters()

    def chains(self) -> DojoChains:
        return self.dojo_chains

    def deck_sources(self) -> frozenset[DeckSourceId]:
        return frozenset()

    def footprint(self) -> ResidentFootprint:
        head = (
            0 if self._head is None else sum(p.numel() for p in self._head.parameters())
        )
        return ResidentFootprint(100, 50, 25, head)

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        return example_slice.length

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        self.moves.append((tier, parts))

    def example_count(self, split: Split) -> int:
        return MTG_ROWS

    def card_rows_used(self, split: Split) -> Mapping[GameId, np.ndarray]:
        used = np.zeros(MTG_ROWS + 1, dtype=bool)
        used[: MTG_ROWS // 2] = split is Split.TRAIN
        return {GameId.MTG: used}


def typed(dojos: Mapping[str, FakeDojo]) -> dict[str, ResidentDojo[Any]]:
    """dojos as the trainer's mapping type."""
    result: dict[str, ResidentDojo[Any]] = dict(dojos)
    return result
