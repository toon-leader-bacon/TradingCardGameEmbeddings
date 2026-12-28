"""Shared fakes of the step program's tests: a dojo's three-row bank, a
StepProgram over it fed by the dojo's DrafterFeed, and the fake model at
the fixtures' embedding width."""

import copy
from typing import Any

import numpy as np
import torch
from torch import nn

from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.loss_weighting import LossWeighting
from src.training.resident.bank_optimizers import BankAdamW
from src.training.resident.chunked_model_spec import ResidualMlpHeadSpec
from src.training.resident.step_program import (
    ProgramAssembly,
    ProgramLearning,
    ProgramLoss,
    StepProgram,
)
from src.utils.step_planning.step_input import StepInput
from tests.dojos.resident.contrastive.contrastive_fakes import EMBEDDING_DIM
from tests.encoder_model.chunked.chunk_fakes import CPU
from tests.training.resident.model_fakes import model_spec
from tests.training.resident.resident_fakes import (
    chunked_model as _chunked_model,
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


def chunked_model(tables: Any) -> ChunkedCardModel:
    """The fake model at the fixtures' embedding width."""
    head = ResidualMlpHeadSpec(EMBEDDING_DIM, hidden_dim=6, num_blocks=1)
    return _chunked_model(tables, spec=model_spec(head=head))


def bank_of(dojo: Any) -> HeadBank:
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


class ProgramUnderTest:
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
