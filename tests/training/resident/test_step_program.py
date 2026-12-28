"""StepProgram's golden test (plans/step_program.md, build step 4): one-dojo
steps through the step program leave the encoder and the dojo's head
exactly where today's path does (PlannedRunner's loss, TrainingStep's
weighting, clip and fused AdamW), metric and contrastive dojos alike;
the bank's other heads do not move at all (masked AdamW); a non-finite
step moves nothing."""

import copy
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import nn

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.resident.bank_optimizers import BankAdamW
from src.training.resident.dojo_planning import DojoStepPlanner, PlannedRunner
from src.training.loss_weighting import LossWeighting
from src.training.resident.step_program import (
    ProgramAssembly,
    ProgramLearning,
    ProgramLoss,
    StepProgram,
)
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.step_planning.step_input import StepInput
from src.utils.task_staging import task_staging_for
from src.training.resident.chunked_model_spec import ResidualMlpHeadSpec
from tests.dojos.resident.contrastive.contrastive_fakes import EMBEDDING_DIM
from tests.dojos.resident.metric.metric_dojo_fakes import (
    MetricFixture,
    card_dojo,
    deck_dojo,
    pick_dojo,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.contrastive_lesson_fakes import dojo_of
from tests.training.resident.resident_fakes import (
    chunked_model as _chunked_model,
    one_dojo_parts,
    step_shape_of,
    train_builder,
)

BUDGET = 64
STEPS = 3
SEED = 0
HEAD_INDEX = 1
ENCODER_LR, HEAD_LR = 1e-2, 3e-2

# Adam's eps for both paths: at the default 1e-8 a gradient that is
# rounding noise around 0 (an option MLP's shared output bias, which the
# softmax cancels) takes a full +-lr step in either direction; at 1e-3
# noise moves nothing and real gradients train as ever
EPS = 1e-3
WEIGHT = 2.0
FLOOR = 1e-3
MAX_GRAD_NORM = 1.0

DOJOS: dict[str, Callable[[MetricFixture], Any]] = {
    "card": card_dojo,
    "deck": deck_dojo,
    "pick_context": lambda fixture: pick_dojo(fixture, with_context=True),
    "single_card": lambda fixture: dojo_of(fixture, "single_card"),
    "missing_card": lambda fixture: dojo_of(fixture, "missing_card"),
}


def chunked_model(tables: Any) -> ChunkedCardModel:
    """The fake model at the fixtures' embedding width."""
    head = ResidualMlpHeadSpec(EMBEDDING_DIM, hidden_dim=6, num_blocks=1)
    return _chunked_model(tables, spec=model_spec(head=head))


@pytest.fixture
def fixture(tmp_path: Path) -> MetricFixture:
    return MetricFixture(tmp_path)


def _bank(dojo: Any) -> HeadBank:
    """Three rows, dojo's in the middle; the others fresh."""
    head = dojo.head()
    shape = dojo.head_shape()
    if head is None:
        mine = dojo.bank_constants()
        return HeadBank.of_constants(
            shape, {"other.0": mine, dojo.name: mine, "other.2": mine}
        )
    others = []
    for seed in (1, 2):
        other = copy.deepcopy(head)
        torch.manual_seed(seed)
        for module in other.modules():
            reset = getattr(module, "reset_parameters", None)
            if module is not other and callable(reset):
                reset()
        others.append(other)
    heads: dict[str, nn.Module] = {
        "other.0": others[0],
        dojo.name: head,
        "other.2": others[1],
    }
    return HeadBank.of_heads(shape, heads)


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


class _Program:
    """The same dojo's steps through a StepProgram over its bank."""

    def __init__(
        self, parts: Any, dojo: Any, model: ChunkedCardModel, bank: HeadBank
    ) -> None:
        writer = dojo.lesson_writer(ScopeNumbering())
        shape = writer.head_shape
        step_shape = step_shape_of(
            parts, {shape.name: shape.budget(parts.limits.max_cards, writer.reads)}
        )
        self.target = StepInput.allocate(step_shape, CPU, pinned=False)
        self.parts, self.dojo, self.bank = parts, dojo, bank
        (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
        self.feed: DrafterFeed[Any, Any] = DrafterFeed(
            dojo.name, drafter, writer, HEAD_INDEX
        )
        self.feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
        banks = HeadBanks([bank])
        encoder = torch.optim.AdamW(
            model.parameters(), lr=ENCODER_LR, eps=EPS, fused=True
        )
        self.program = StepProgram(
            model,
            ProgramAssembly(parts.assembler, torch.Generator().manual_seed(SEED)),
            banks,
            step_shape,
            ProgramLearning(
                encoder,
                ProgramLoss.of(
                    LossWeighting({dojo.name: WEIGHT}, FLOOR), MAX_GRAD_NORM
                ),
                lambda banks: BankAdamW(banks, eps=EPS),
            ),
        )

    def step(self, step: int) -> None:
        builder = train_builder(self.parts.planner, self.target)
        self.feed.draw(
            self.dojo.name, builder, 10**6, np.random.SeedSequence((SEED, step))
        )
        self.feed.advance(builder.finish((ENCODER_LR, HEAD_LR)))
        torch.manual_seed(100 + step)
        self.program.run(self.target)


@pytest.mark.parametrize("kind", list(DOJOS))
def test_one_dojo_steps_train_as_today(fixture: MetricFixture, kind: str) -> None:
    dojo = DOJOS[kind](fixture)
    parts = one_dojo_parts(fixture, dojo, BUDGET)
    bank = _bank(dojo)  # copies the head before today's path trains it
    before = {n: p.detach().clone() for n, p in bank.named_parameters()}
    tables = parts.assembler.tables
    today = _Today(parts, dojo, chunked_model(tables), weight=WEIGHT)
    program = _Program(parts, dojo, chunked_model(tables), bank)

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
    bank = _bank(dojo)
    program = _Program(parts, dojo, chunked_model(parts.assembler.tables), bank)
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
                HeadBanks([_bank(dojo)]),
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
