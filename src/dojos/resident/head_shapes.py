"""HeadShape: what makes two dojo heads batchable as one head bank
(plans/archive/step_program.md, "Head banks: one per head shape").

A head bank is one batched pass, so it holds heads of one shape: the
grader class (the readout or objective), the reduction class, every
parameter's name and shape (so context, skip and pooling query all
count), the settings that change the loss without a parameter (a
regression's loss kind), and the lessons' answer layout. Dojos of one
shape share a bank, and their lessons share one lesson block, keyed by
the shape's name. A block's reads per lesson (R) are not part of the
shape: an options pick's R is 1 + its most options, which differs from
dojo to dojo of one shape; assembly sizes a block's R to the most its
dojos read.
"""

from dataclasses import dataclass

import torch
from torch import nn

from src.utils.step_planning.step_input import GraderName, LessonBudget


@dataclass(frozen=True)
class HeadShape:
    """One head bank's shape.

    grader: the readout or objective class's name (RegressionReadout,
        InfoNceObjective, ...).
    reduction: how a lesson's reads become the head's input (the
        reduction class's name: CardReduction, PooledReduction, ...;
        a style's name for a contrastive objective).
    parameters: every parameter of the head, (dotted name, shape), in
        module order (empty for a head without parameters).
    settings: (name, value) pairs that change grading without a
        parameter (("loss", "huber")), sorted by name.
    answer_shape: one lesson's answer shape (() for a scalar).
    answer_dtype: its dtype.
    scoped: lessons carry a comparison scope (contrastive objectives).
    """

    grader: str
    reduction: str
    parameters: tuple[tuple[str, tuple[int, ...]], ...]
    settings: tuple[tuple[str, str], ...]
    answer_shape: tuple[int, ...]
    answer_dtype: torch.dtype
    scoped: bool

    def __post_init__(self) -> None:
        """Refuse an empty grader or reduction, a "|" in any text (the
        name's separator), unsorted settings.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        texts = [self.grader, self.reduction]
        texts += [name for name, _ in self.parameters]
        texts += [part for pair in self.settings for part in pair]
        if not self.grader or not self.reduction:
            raise ValueError("a head shape needs a grader and a reduction")
        if any("|" in text for text in texts):
            raise ValueError(f"a head shape's names hold no '|': {texts}")
        if list(self.settings) != sorted(self.settings):
            raise ValueError(f"settings are sorted by name: {self.settings}")

    @classmethod
    def of_head(
        cls,
        grader: str,
        reduction: str,
        head: nn.Module | None,
        settings: dict[str, str],
        answer_shape: tuple[int, ...],
        answer_dtype: torch.dtype,
        scoped: bool,
    ) -> "HeadShape":
        """The shape of head (its parameters read off the module).

        Inputs: grader, reduction (class names), head (None: no
            parameters), settings, answer_shape, answer_dtype, scoped.
        Output: HeadShape. Side effects: none. Exceptions: ValueError as
            __post_init__.

        Example:
            >>> HeadShape.of_head("RegressionReadout", "PooledReduction", head,
            ...                   {"loss": "mse"}, (), torch.float32, False).grader
            'RegressionReadout'
        """
        parameters = (
            ()
            if head is None
            else tuple((name, tuple(p.shape)) for name, p in head.named_parameters())
        )
        return cls(
            grader,
            reduction,
            parameters,
            tuple(sorted(settings.items())),
            answer_shape,
            answer_dtype,
            scoped,
        )

    @property
    def name(self) -> GraderName:
        """The shape's lesson block key, every field in it, "|"-separated:
        grader, reduction, each parameter as name:AxB, each setting as
        name=value, the answer as shape:dtype, "scoped" or "".

        Inputs: none. Output: GraderName. Side effects: none.
        Exceptions: none.

        Example:
            >>> shape.name
            'RegressionReadout|PooledReduction|pool.empty:768|...|loss=mse|answer::float32|'
        """
        parts = [self.grader, self.reduction]
        parts += [f"{name}:{_dims(shape)}" for name, shape in self.parameters]
        parts += [f"{name}={value}" for name, value in self.settings]
        dtype = str(self.answer_dtype).removeprefix("torch.")
        parts.append(f"answer:{_dims(self.answer_shape)}:{dtype}")
        parts.append("scoped" if self.scoped else "")
        return GraderName("|".join(parts))

    def budget(self, count: int, reads: int) -> LessonBudget:
        """The shape's LessonBudget at count lessons a step of reads each.

        Inputs: count (>= 0), reads (R >= 1: the most any of the bank's
            dojos reads). Output: LessonBudget. Side effects: none.
        Exceptions: ValueError from LessonBudget.

        Example:
            >>> shape.budget(1024, 1).reads
            1
        """
        return LessonBudget(
            count, reads, self.answer_shape, self.answer_dtype, scoped=self.scoped
        )


def _dims(shape: tuple[int, ...]) -> str:
    """shape as AxB ("" for a scalar). Private helper - consumer is
    HeadShape.name. Inputs: shape. Output: str. Side effects: none.
    Exceptions: none."""
    return "x".join(str(d) for d in shape)
