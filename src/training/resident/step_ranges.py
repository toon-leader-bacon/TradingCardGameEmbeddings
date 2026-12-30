"""Named profiler ranges over a training step: the step's parts, by name,
in a torch.profiler trace (scripts/profile_step.py reads them through
step_profiles.py).

A range's RangeLabel is one of the step's fixed parts (StepRange:
compose, assemble, encoder, grade, loss, backward, clip,
encoder_optimizer, bank_optimizer, tallies, ledger), or one head bank's
grading under GRADE (labelled by the bank's shape name). Its text, the
name in the trace, is ROOT + "/" + the part ("step/backward"), and a
bank's adds "/" + the bank ("step/grade/<shape name>"; a shape name may
hold any character). ROOT_LABEL stands for the whole step (torch's
"ProfilerStep#k" window: never recorded as a range of its own). One
level of nesting: a bank's parent is GRADE, a part's is ROOT_LABEL.

A range is opened only while a profiler records (torch's own flag, read
once per range); otherwise step_range and bank_range hand back a shared
null context, so a step outside a profile pays one flag read per range.
Ranges are host-only (record_function enters no device work and makes no
CUDA call), so a graph capture records the same kernels with or without
them, and a replayed graph runs no Python: its ranges are the capture's.
"""

import contextlib
import enum
from dataclasses import dataclass
from typing import ContextManager

import torch

ROOT = "step"
_SEPARATOR = "/"
_NULL: ContextManager[None] = contextlib.nullcontext()


class StepRange(enum.Enum):
    """A step's fixed parts (ROOT_LABEL's children), by name in a label."""

    COMPOSE = "compose"
    ASSEMBLE = "assemble"
    ENCODER = "encoder"
    GRADE = "grade"
    LOSS = "loss"
    BACKWARD = "backward"
    CLIP = "clip"
    ENCODER_OPTIMIZER = "encoder_optimizer"
    BANK_OPTIMIZER = "bank_optimizer"
    TALLIES = "tallies"
    LEDGER = "ledger"


@dataclass(frozen=True)
class RangeLabel:
    """A range of the step: part (None: the whole step, ROOT_LABEL), bank
    (a head bank's shape name, under GRADE only; None otherwise)."""

    part: StepRange | None
    bank: str | None = None

    def __post_init__(self) -> None:
        """Refuse a bank outside GRADE.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a bank with another part (or none), or
            an empty bank name.
        """
        if self.bank is not None and (
            self.part is not StepRange.GRADE or not self.bank
        ):
            raise ValueError(
                f"a bank range needs a non-empty bank name, under {StepRange.GRADE}: {self}"
            )

    @property
    def text(self) -> str:
        """The label's name in a trace.

        Inputs: none. Output: str. Side effects: none. Exceptions: none.

        Example:
            >>> RangeLabel(StepRange.BACKWARD).text
            'step/backward'
        """
        if self.part is None:
            return ROOT
        result = f"{ROOT}{_SEPARATOR}{self.part.value}"
        if self.bank is not None:
            result = f"{result}{_SEPARATOR}{self.bank}"
        return result

    @property
    def parent(self) -> "RangeLabel | None":
        """GRADE's label for a bank's, ROOT_LABEL for a part's, None for
        ROOT_LABEL.

        Inputs: none. Output: RangeLabel or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> RangeLabel(StepRange.GRADE, "MaskReadout|...").parent
            RangeLabel(part=<StepRange.GRADE: 'grade'>, bank=None)
        """
        if self.part is None:
            return None
        if self.bank is not None:
            return RangeLabel(StepRange.GRADE)
        return ROOT_LABEL


ROOT_LABEL = RangeLabel(None)
_BY_NAME = {part.value: part for part in StepRange}


def range_label_of(name: str) -> RangeLabel | None:
    """A profiler event's name as a range's label; None for any other
    event (ROOT itself included: the step is torch's window).

    Inputs: name. Output: RangeLabel or None. Side effects: none.
    Exceptions: none.

    Example:
        >>> range_label_of("step/grade/MaskReadout|x").bank
        'MaskReadout|x'
    """
    prefix = ROOT + _SEPARATOR
    if not name.startswith(prefix):
        return None
    part_name, separator, bank = name[len(prefix) :].partition(_SEPARATOR)
    part = _BY_NAME.get(part_name)
    if part is None:
        return None
    if not separator:
        return RangeLabel(part)
    if part is not StepRange.GRADE or not bank:
        return None
    return RangeLabel(part, bank)


def step_range(part: StepRange) -> ContextManager[None]:
    """A profiler range over one of the step's fixed parts while a
    profiler records; the shared null context otherwise.

    Inputs: part (StepRange). Output: a context manager.
    Side effects: under a profiler, a range named RangeLabel(part).text.
    Exceptions: none.

    Example:
        >>> with step_range(StepRange.BACKWARD):
        ...     total.backward()
    """
    # torch's private flag, on purpose: the zero-cost path rests on it
    if not torch.autograd._profiler_enabled():
        return _NULL
    return torch.profiler.record_function(RangeLabel(part).text)


def bank_range(bank: str) -> ContextManager[None]:
    """A profiler range over one head bank's grading (labelled by the
    bank's shape name, under GRADE) while a profiler records; the shared
    null context otherwise.

    Inputs: bank (the bank's shape name, non-empty). Output: a context
        manager.
    Side effects: under a profiler, a range "step/grade/<bank>".
    Exceptions: ValueError for an empty bank name (under a profiler).

    Example:
        >>> with bank_range(bank.shape.name):
        ...     grader.grade(bank, block, embeddings, batch)
    """
    # torch's private flag, on purpose: the zero-cost path rests on it
    if not torch.autograd._profiler_enabled():
        return _NULL
    return torch.profiler.record_function(RangeLabel(StepRange.GRADE, bank).text)
