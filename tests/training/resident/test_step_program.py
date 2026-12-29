"""StepProgram's golden test (plans/archive/step_program.md, build step 4): one-dojo
steps through the step program leave the encoder and the dojo's head
exactly where today's path does (PlannedRunner's loss, TrainingStep's
weighting, clip and fused AdamW), metric and contrastive dojos alike;
the bank's other heads do not move at all (masked AdamW); a non-finite
step moves nothing."""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

from src.dojos.resident.head_banks import HeadBanks
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.resident.dojo_planning import DojoStepPlanner, PlannedRunner
from src.training.resident.step_program import (
    ProgramAssembly,
    ProgramLearning,
    ProgramLoss,
    StepProgram,
)
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.task_staging import task_staging_for
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
    pick_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.contrastive_lesson_fakes import dojo_of
from tests.training.resident.resident_fakes import one_dojo_parts, step_shape_of
from tests.training.resident.step_program_fakes import (
    BUDGET,
    ENCODER_LR,
    EPS,
    FLOOR,
    HEAD_INDEX,
    HEAD_LR,
    MAX_GRAD_NORM,
    SEED,
    STEPS,
    WEIGHT,
    ProgramUnderTest,
    bank_of,
    chunked_model,
)

DOJOS: dict[str, Callable[[MetricFixture], Any]] = {
    "card": card_dojo,
    "deck": deck_dojo,
    "pick_context": lambda fixture: pick_dojo(fixture, with_context=True),
    "single_card": lambda fixture: dojo_of(fixture, "single_card"),
    "missing_card": lambda fixture: dojo_of(fixture, "missing_card"),
}


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


class _Today:
    """Today's one-dojo step: PlannedRunner, then TrainingStep's math."""

    def __init__(
        self, parts: Any, dojo: Any, model: ChunkedCardModel, weight: float
    ) -> None:
        self.parts, self.dojo, self.model, self.weight = parts, dojo, model, weight
        staging = task_staging_for(CPU, parts.limits.max_cards, 3)
        self.runner = PlannedRunner(model, parts.assembler, staging)
        self.encoder = torch.optim.AdamW(
            model.parameters(), lr=ENCODER_LR, eps=EPS, fused=True
        )
        head = dojo.head()
        self.head = (
            None
            if head is None
            else torch.optim.AdamW(head.parameters(), lr=HEAD_LR, eps=EPS, fused=True)
        )
        self.planner = DojoStepPlanner(parts)
        (self.drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
        self.cursor = self.drafter.training_cursor(dojo.drafter_view(), 1)
        self.generator = torch.Generator().manual_seed(SEED)

    def step(self, step: int) -> float:
        seeds = np.random.SeedSequence((SEED, step))
        planned = self.planner.planned(self.drafter, self.cursor, seeds)
        assert planned is not None
        device = DeviceStep.copied_from(planned.step, CPU)
        torch.manual_seed(100 + step)
        loss = self.runner.loss_of(self.dojo, device, planned.draft, self.generator)
        total = self.weight * loss.value / loss.baseline.detach().clamp(min=FLOOR)
        total.backward()
        optimizers = [o for o in (self.encoder, self.head) if o is not None]
        parameters = [
            p for o in optimizers for g in o.param_groups for p in g["params"]
        ]
        norm = torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
        failed = ~(torch.isfinite(total) & torch.isfinite(norm))
        for optimizer in optimizers:
            setattr(optimizer, "found_inf", failed.float())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return float(loss.value.detach())


@pytest.mark.parametrize("kind", list(DOJOS))
def test_one_dojo_steps_train_as_today(fixture: MetricFixture, kind: str) -> None:
    dojo = DOJOS[kind](fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    bank = bank_of(dojo)  # copies the head before today's path trains it
    before = {n: p.detach().clone() for n, p in bank.named_parameters()}
    tables = parts.assembler.tables
    today = _Today(parts, dojo, chunked_model(tables), weight=WEIGHT)
    program = ProgramUnderTest(parts, dojo, chunked_model(tables), bank)

    # Each step's loss as today's
    for step in range(STEPS):
        expected = today.step(step)
        program.step(step)
        value = program.program.tallies().values[HEAD_INDEX]
        torch.testing.assert_close(float(value), expected, rtol=1e-4, atol=1e-6)

    # The encoder and the dojo's head where today's left them
    close = {"rtol": 1e-4, "atol": 1e-5}
    for mine, theirs in zip(
        program.program._model.parameters(), today.model.parameters(), strict=True
    ):
        torch.testing.assert_close(mine, theirs, **close)
    head = dojo.head()
    if head is not None:
        for name, parameter in head.named_parameters():
            torch.testing.assert_close(
                bank.parameter_of(name)[HEAD_INDEX], parameter, **close
            )

    # The other heads never moved (no lessons: no momentum, no decay)
    for name, parameter in bank.named_parameters():
        torch.testing.assert_close(parameter[0], before[name][0], rtol=0, atol=0)
        torch.testing.assert_close(parameter[2], before[name][2], rtol=0, atol=0)

    tallies = program.program.tallies()
    assert tallies.counted.tolist() == [False, True, False]
    assert not bool(tallies.failed)


def test_a_non_finite_step_moves_nothing(fixture: MetricFixture) -> None:
    dojo = card_dojo(fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    bank = bank_of(dojo)
    program = ProgramUnderTest(parts, dojo, chunked_model(parts.assembler.tables), bank)
    model = program.program._model
    weights = [p.detach().clone() for p in (*model.parameters(), *bank.parameters())]
    with torch.no_grad():
        bank.constant_of("readout.std")[HEAD_INDEX] = 0.0  # z = inf

    program.step(0)

    assert bool(program.program.tallies().failed)
    for before, after in zip(
        weights, (*model.parameters(), *bank.parameters()), strict=True
    ):
        torch.testing.assert_close(after, before, rtol=0, atol=0)


class TestRefusals:
    def test_a_step_for_no_dojo_is_refused(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        parts = one_dojo_parts(fixture, dojo, BUDGET)
        program = ProgramUnderTest(
            parts, dojo, chunked_model(parts.assembler.tables), bank_of(dojo)
        )

        with pytest.raises(ValueError, match="no dojo"):
            program.program.run(program.target, frozenset())
        with pytest.raises(KeyError):
            program.program.run(program.target, {"unknown.mtg"})

    def test_banks_and_blocks_must_pair_up(self, fixture: MetricFixture) -> None:
        dojo = card_dojo(fixture)
        parts = one_dojo_parts(fixture, dojo, BUDGET)
        model = chunked_model(parts.assembler.tables)
        learning = ProgramLearning(
            torch.optim.AdamW(model.parameters()), ProgramLoss.of(None, MAX_GRAD_NORM)
        )
        assembly = ProgramAssembly(parts.assembler, torch.Generator())

        with pytest.raises(ValueError, match="lesson blocks"):
            StepProgram(
                model,
                assembly,
                HeadBanks([bank_of(dojo)]),
                step_shape_of(parts),
                learning,
            )

    def test_an_encoder_optimizer_of_other_parameters_is_refused(
        self, fixture: MetricFixture
    ) -> None:
        dojo = card_dojo(fixture)
        parts = one_dojo_parts(fixture, dojo, BUDGET)
        model = chunked_model(parts.assembler.tables)
        partial = torch.optim.AdamW(list(model.parameters())[:1])
        learning = ProgramLearning(partial, ProgramLoss.of(None, MAX_GRAD_NORM))
        assembly = ProgramAssembly(parts.assembler, torch.Generator())

        with pytest.raises(ValueError, match="trainable parameters"):
            StepProgram(model, assembly, HeadBanks([]), step_shape_of(parts), learning)
