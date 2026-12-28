"""Golden test for SingleDojoComposer: today's one-dojo steps, planned
through StepBuilder into a StepInput, equal DojoStepPlanner's bays under
the same seeds (plans/step_program.md, build step 1).

Compared: every StepBuffers array (chunk ids, weights, vector selections,
card offsets, rows, copies, absent, the segment arrays), the real cards'
deck ids against the bay's group ids, the StepFill, every field of the
dojo's draft, and the cursor's position after each step. Not compared, being new
or laid out otherwise: padding cards' deck ids (a deck each, not -1),
card_ids, deck_games and bin_positions.
"""

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
)
from src.dojos.resident.head_reset_policy import NeverReset
from src.schema.game_id import GameId
from src.training.resident.dojo_planning import DojoStepPlanner, PlanningParts
from src.training.resident.run_assembly import RunTables, planning_parts_of
from src.training.resident.step_composers import SingleDojoComposer
from src.utils.step_planning.deck_bins import bins_for_cards
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_builder import StepBuilder
from src.utils.step_planning.step_input import BatchArrays, StepInput, StepShape
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
    pair_dojo,
    two_game_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.resident_fakes import DEFAULT_POLICY, roomy_limits
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

BUDGET = 64
STEPS = 3
SEED = 0


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _contrastive(fixture: MetricFixture, style: ContrastiveStyleKind, k: int) -> Any:
    spec = ContrastiveDojoSpec(
        name=f"decks.{style.value}",
        game=GameId.MTG,
        augmentation=None,
        head_reset=NeverReset(),
        positives=DeckPositivesSpec(),
        per_group=k,
        style=style,
    )
    dojo = spec.built(fixture.context)
    assert isinstance(dojo, ContrastiveDojo)
    return dojo


def _dojo(fixture: MetricFixture, kind: str) -> Any:
    metric = {
        "card": card_dojo,
        "deck": deck_dojo,
        "pair": pair_dojo,
        "two_game": two_game_dojo,
    }
    if kind in metric:
        return metric[kind](fixture)
    style, k = {
        "single_card": (ContrastiveStyleKind.SINGLE_CARD, 2),
        "missing_card": (ContrastiveStyleKind.MISSING_CARD, 3),
        "odd_one_out": (ContrastiveStyleKind.ODD_ONE_OUT, 2),
        "cross_slice": (ContrastiveStyleKind.CROSS_SLICE, 2),
        "slice_match": (ContrastiveStyleKind.SLICE_MATCH, 2),
        "card_in_contexts": (ContrastiveStyleKind.CARD_IN_CONTEXTS, 3),
    }[kind]
    return _contrastive(fixture, style, k)


def _parts(fixture: MetricFixture, dojo: Any) -> PlanningParts:
    snapshots = {g: f.chunk_snapshot for g, f in two_games(fixture.root).items()}
    run_tables = RunTables(
        fixture.context.card_snapshots,
        snapshots,
        frozen_encoder(),
        fixture.context.tables,
    )
    return planning_parts_of(
        {dojo.name: dojo}, run_tables, roomy_limits(BUDGET), DEFAULT_POLICY
    )


def _shape(parts: PlanningParts) -> StepShape:
    limits = parts.limits
    return StepShape(
        max_slots=limits.max_slots,
        max_cards=limits.max_cards,
        max_decks=limits.max_cards,
        bins=bins_for_cards(limits.max_cards),
        max_segments=parts.max_segments,
        vector_mods=parts.vector_mods,
        lessons={},
    )


def _require_equal_layouts(batch: BatchArrays, bay: StepBuffers, cards: int) -> None:
    pairs = {
        "chunk_ids": (batch.chunk_ids, bay.chunk_ids),
        "weights": (batch.weights, bay.weights),
        "vector_selections": (batch.vector_selections, bay.vector_selections),
        "card_offsets": (batch.card_offsets, bay.card_offsets),
        "rows": (batch.card_rows, bay.rows),
        "copies": (batch.copies, bay.copies),
        "absent": (batch.absent, bay.absent),
        "segment_bounds": (batch.segment_bounds, bay.segment_bounds),
        "segment_games": (batch.segment_games, bay.segment_games),
        "segment_chains": (batch.segment_chains, bay.segment_chains),
        "segment_count": (batch.segment_count, bay.segment_count),
        "real deck ids": (batch.deck_ids[:cards], bay.group_ids[:cards]),
    }
    unequal = [
        name for name, (ours, theirs) in pairs.items() if not torch.equal(ours, theirs)
    ]
    assert unequal == []


def _require_equal_drafts(ours: object, theirs: object) -> None:
    """Two drafts equal field by field, nested dataclasses included
    (arrays and tensors by value)."""
    assert _unequal_fields(ours, theirs, "draft") == []


def _unequal_fields(ours: object, theirs: object, path: str) -> list[str]:
    """The paths of every leaf where ours and theirs differ, walking
    nested dataclasses and tuples (a loop over an explicit stack, not
    recursion)."""
    result: list[str] = []
    stack = [(ours, theirs, path)]
    while stack:
        a, b, where = stack.pop()
        children = _children(a, b, where)
        if children is not None:
            stack.extend(children)
        elif not _leaves_equal(a, b):
            result.append(where)
    return result


def _children(
    a: object, b: object, where: str
) -> list[tuple[object, object, str]] | None:
    """The paired fields of two dataclasses or items of two equal-length
    tuples of one type; None for a leaf (or a mismatch, a leaf too)."""
    if type(a) is not type(b):
        return None
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        names = [each.name for each in dataclasses.fields(a)]
        return [(getattr(a, n), getattr(b, n), f"{where}.{n}") for n in names]
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return [(x, y, f"{where}[{i}]") for i, (x, y) in enumerate(zip(a, b))]
    return None


def _leaves_equal(a: object, b: object) -> bool:
    """Two leaves equal: tensors and arrays by value, the rest by ==."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)  # type: ignore[arg-type]
    if isinstance(a, np.ndarray):
        return bool(np.array_equal(a, b))  # type: ignore[arg-type]
    return bool(a == b)


@pytest.mark.parametrize(
    "kind",
    [
        "card",
        "deck",
        "pair",
        "two_game",
        "single_card",
        "missing_card",
        "odd_one_out",
        "cross_slice",
        "slice_match",
        "card_in_contexts",
    ],
)
def test_composed_steps_equal_todays_planned_steps(
    fixture: MetricFixture, kind: str
) -> None:
    dojo = _dojo(fixture, kind)
    parts = _parts(fixture, dojo)
    shape = _shape(parts)
    today = DojoStepPlanner(parts)
    composer = SingleDojoComposer(parts.planner)
    (today_drafter,), (new_drafter,) = (
        tuple(parts.drafters({dojo.name: dojo}, SEED).values()) for _ in range(2)
    )
    today_cursor = today_drafter.training_cursor(dojo.drafter_view(), 1)
    new_cursor = new_drafter.training_cursor(dojo.drafter_view(), 1)
    target = StepInput.allocate(shape, CPU, pinned=False)

    for step in range(STEPS):
        seeds = (np.random.SeedSequence((SEED, 0, step)) for _ in range(2))
        planned = today.planned(today_drafter, today_cursor, next(seeds))
        composed = composer.composed(
            dojo.name,
            new_drafter,
            new_cursor,
            StepBuilder(parts.planner, target),
            next(seeds),
            (0.0, 0.0),
        )

        assert planned is not None and composed is not None
        (added,) = composed.manifest.adds
        assert added.fill == planned.fill
        _require_equal_layouts(target.batch, planned.step, planned.fill.cards)
        _require_equal_drafts(composed.draft, planned.draft)
        assert new_cursor.position() == today_cursor.position()


def test_an_ended_pass_composes_no_step(fixture: MetricFixture) -> None:
    dojo = card_dojo(fixture)
    parts = _parts(fixture, dojo)
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    cursor = FixedCardsCursor(GameId.MTG, np.arange(2), 0)
    cursor.advance(2)
    target = StepInput.allocate(_shape(parts), CPU, pinned=False)
    builder = StepBuilder(parts.planner, target)

    composed = SingleDojoComposer(parts.planner).composed(
        dojo.name, drafter, cursor, builder, np.random.SeedSequence(0), (0.0, 0.0)
    )

    assert composed is None
    assert builder.room().cards == parts.limits.max_cards
