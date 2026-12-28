"""Small real parts for the resident trainer's tests: X over two tiny
games, a chunked model on the CPU, and a fake planned regression dojo
over MTG rows with knobs for the failures a trainer must survive."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.pass_cursor import PassCursor, PassPlan, place_generator
from src.dojos.resident.planned_dojo import SCORING_WINDOW, ChainIndices, DrafterView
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
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    build_chunked_model,
)
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.run_assembly import RunTables, planning_parts_of
from src.utils.step_planning.slot_budget import (
    DEFAULT_EXPANSION_RESERVE,
    ReservedExpansion,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.deck_bins import bins_for_cards
from src.utils.step_planning.step_builder import StepBuilder
from src.utils.step_planning.step_input import (
    GraderName,
    LessonBudget,
    StepInput,
    StepShape,
)
from src.utils.step_planning.step_planner import StepPlanner
from src.utils.step_planning.visible_cards import VisibleCards
from src.utils.step_planning.step_limits import StepLimits
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.model_fakes import model_spec
from tests.utils.chunk_inputs.chunk_input_fakes import two_games
from src.utils.task_staging import TaskCopier

HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset())

# MTG rows of the two_games tables, the Unknown sentinel left out
MTG_ROWS = 12


def run_tables(root: Path, device: torch.device = CPU) -> ChunkTables:
    """X over two_games' MTG and Gundam, on device."""
    files = two_games(root)
    return ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()}, frozen_encoder(), device
    )


def chunked_model(
    tables: ChunkTables, seed: int = 0, spec: ChunkedModelSpec | None = None
) -> ChunkedCardModel:
    """spec's model (model_spec() by default) over tables' registry, seeded."""
    torch.manual_seed(seed)
    return build_chunked_model(
        spec or model_spec(), frozen_encoder(), tables.registry, None, tables.device
    )


def planning_of(
    root: Path,
    tables: ChunkTables,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    max_cards: int,
) -> PlanningParts:
    """The planner parts of dojos over two_games(root)'s X (tables), B_max
    max_cards, room for max_cards cards of 64 slots, the default slot
    policy."""
    files = two_games(root)
    run = RunTables(
        {game: f.card_snapshot for game, f in files.items()},
        {game: f.chunk_snapshot for game, f in files.items()},
        frozen_encoder(),
        tables,
    )
    return planning_parts_of(dojos, run, roomy_limits(max_cards), DEFAULT_POLICY)


# The run config's default slot policy
DEFAULT_POLICY = ReservedExpansion(DEFAULT_EXPANSION_RESERVE)


def roomy_limits(max_cards: int) -> StepLimits:
    """B_max max_cards, P_max room for that many cards of 64 slots (wider
    than any fake card), so the cards bind first."""
    return StepLimits(max_cards, max_cards * 64)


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


@dataclass(frozen=True)
class _RowPart:
    """A PassPart of MTG card rows, one example each."""

    rows: np.ndarray

    @property
    def example_count(self) -> int:
        return len(self.rows)

    def sliced(self, start: int, stop: int) -> "_RowPart":
        return _RowPart(self.rows[start:stop])


@dataclass(frozen=True)
class FakeDraft:
    """The kept rows of one step, on split."""

    split: Split
    rows: np.ndarray


@dataclass(frozen=True)
class FakeTask:
    """A step's kept rows on the device (the bay's first len(rows))."""

    split: Split
    rows: torch.Tensor


class _FakeDrafter:
    """Satisfies StepDrafter: each example one MTG card row. TRAIN rows
    are drawn per place; a scoring pass is rows 0, 1, ... (mod MTG_ROWS),
    min(pass_examples, the dojo's scoring_examples) of them."""

    def __init__(self, dojo: "FakeDojo", chains: ChainIndices, seed: int) -> None:
        self._dojo = dojo
        self._chains = {split: chains[GameId.MTG, split] for split in Split}
        self._seed = seed

    @property
    def bounds(self) -> ExampleBounds:
        return ExampleBounds(1, None)

    @property
    def min_rows_per_example(self) -> int:
        return 1

    @property
    def max_rows_per_example(self) -> int:
        return 1

    def training_cursor(
        self, view: DrafterView, window: int
    ) -> PassCursor[_RowPart, FakeDraft]:
        plan = PassPlan(MTG_ROWS, MTG_ROWS, self._training_block)
        return PassCursor(plan, window, self._candidates(Split.TRAIN), ends=False)

    def scoring_pass(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> PassCursor[_RowPart, FakeDraft]:
        self._dojo.scorings.append((split, pass_examples))
        count = min(pass_examples, self._dojo.scoring_examples)
        rows = np.arange(count, dtype=np.int64) % MTG_ROWS
        plan = PassPlan.whole(_RowPart(rows))
        return PassCursor(plan, SCORING_WINDOW, self._candidates(split), ends=True)

    def write_task(
        self, candidates: Candidates[FakeDraft], kept: int, limits: StepLimits
    ) -> FakeDraft:
        draw = candidates.draw
        return FakeDraft(draw.split, draw.rows[:kept])

    def _training_block(self, window: int, pass_index: int, block: int) -> _RowPart:
        generator = place_generator(self._seed, self._dojo.name, window, pass_index)
        return _RowPart(generator.integers(0, MTG_ROWS, size=MTG_ROWS))

    def _candidates(
        self, split: Split
    ) -> Callable[[Sequence[_RowPart]], Candidates[FakeDraft]]:
        def candidates_of(parts: Sequence[_RowPart]) -> Candidates[FakeDraft]:
            rows = np.concatenate([part.rows for part in parts]).astype(np.int64)
            count = len(rows)
            segment = CandidateSegment(
                game=GameId.MTG,
                rows=rows,
                absent=np.zeros(count, dtype=bool),
                example_offsets=np.arange(count + 1, dtype=np.int64),
                group_sizes=np.ones(count, dtype=np.int64),
                copies=None,
                chain_index=self._chains[split],
            )
            return Candidates((segment,), self.bounds, FakeDraft(split, rows))

        return candidates_of


class FakeDojo:
    """A regression dojo over MTG rows, planned: its head maps each kept
    row's embedding to the row's fixed target. headless: the loss is the
    kept embeddings' mean square. raising: a TRAIN device_task raises.
    non_finite: the loss is NaN. Records reset_head and move_to calls,
    and each scoring pass's (split, pass_examples)."""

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
        self.scoring_examples = scoring_examples
        self.targets = torch.linspace(-1.0, 1.0, MTG_ROWS, device=device)
        self._baseline = torch.tensor(0.5, device=device)
        self.resets = 0
        self.moves: list[tuple[StageTier, frozenset[DojoPart]]] = []
        # Each scoring pass's (split, pass_examples)
        self.scorings: list[tuple[Split, int]] = []
        self.dojo_chains = DojoChains(EMPTY_CHAIN, {GameId.MTG: EMPTY_CHAIN})

    @property
    def name(self) -> str:
        return self._name

    @property
    def holdout(self) -> HoldoutSpec:
        return self._holdout

    def drafter(self, chains: ChainIndices, seed: int) -> _FakeDrafter:
        return _FakeDrafter(self, chains, seed)

    def drafter_view(self) -> DrafterView:
        return DrafterView({split: None for split in Split})

    def device_task(self, draft: FakeDraft, copier: TaskCopier) -> FakeTask:
        if self._raising and draft.split is Split.TRAIN:
            raise RuntimeError("a broken dojo")
        return FakeTask(draft.split, copier.on_device(draft.rows))

    def task_loss(self, embeddings: torch.Tensor, task: FakeTask) -> DojoLoss:
        kept = embeddings[: len(task.rows)]
        if self._head is None:
            value = kept.pow(2).mean()
        else:
            targets = self.targets[task.rows]
            value = (self._head(kept).squeeze(1) - targets).pow(2).mean()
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


def typed(dojos: Mapping[str, FakeDojo]) -> dict[str, ResidentDojo[Any, Any]]:
    """dojos as the trainer's mapping type."""
    result: dict[str, ResidentDojo[Any, Any]] = dict(dojos)
    return result


def one_dojo_parts(fixture: Any, dojo: Any, max_cards: int) -> PlanningParts:
    """Planning parts for one built dojo over a MetricFixture's context
    (two_games' chunk snapshots under fixture.root, roomy limits)."""
    return dojos_parts(fixture, [dojo], max_cards)


def dojos_parts(fixture: Any, dojos: Sequence[Any], max_cards: int) -> PlanningParts:
    """one_dojo_parts for several built dojos, in order."""
    snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
    tables = RunTables(
        fixture.context.card_snapshots,
        snapshots,
        frozen_encoder(),
        fixture.context.tables,
    )
    return planning_parts_of(
        {dojo.name: dojo for dojo in dojos},
        tables,
        roomy_limits(max_cards),
        DEFAULT_POLICY,
    )


def step_shape_of(
    parts: PlanningParts, lessons: Mapping[GraderName, LessonBudget] | None = None
) -> StepShape:
    """A StepShape at parts' limits and segments: a deck per card, bins
    that never refuse, the given lesson blocks (none by default)."""
    limits = parts.limits
    return StepShape(
        max_slots=limits.max_slots,
        max_cards=limits.max_cards,
        max_decks=limits.max_cards,
        bins=bins_for_cards(limits.max_cards),
        max_segments=parts.max_segments,
        vector_mods=parts.vector_mods,
        lessons=dict(lessons or {}),
    )


def train_builder(planner: StepPlanner, target: StepInput) -> StepBuilder:
    """A TRAIN step's builder with every card visible."""
    return StepBuilder(
        planner, target, VisibleCards.every_card(Split.TRAIN, planner.shapes)
    )
