"""Padded head banks: metric heads whose loss is one function up to an
output width, stacked into one bank by padding (plans/
head_bank_dedup_options.md, "Low"; the `step: pad_head_banks` switch).

Two padding families, each exact (every dojo's loss, baseline and
gradients as in its own bank, up to float rounding):

- classes: ClassReadout heads of C classes pad into one ClassReadout
  bank as wide as the most C; each lesson's logits past its head's C
  are -inf (the bank's `width=padded` setting and `readout.classes`).
- masked vector: MaskedVectorReadout heads and MSE RegressionReadout
  heads (a masked vector of width 1, column 0 always observed) pad into
  one MaskedVectorReadout bank as wide as the widest; answers are NaN
  past each head's width (unobserved), so the masked loss weighs them 0.

Members of a family agree on everything else (reduction, every other
parameter's shape, scope; for classes the settings and answer dtype
too). A family of one shape is left alone (its bank is already one).
Huber regressions stay in their own bank (another loss).

A padded head's last layer (the last Linear of `readout.mlp`, at any
head capacity: head_capacity.py) fills the leading rows of
the bank's, the rest zero; masked, those rows get no gradient. Its
constants pad likewise (a regression's mean and std become column 0 of
the means and stds; unread padding is mean 0, std 1, log prior 0).
Answers pad on the host, in the lesson writer and card server
(padded_lessons.py). A bank's shape differs from its dojos' own, so a
checkpoint of a padded run loads only into a padded run.
"""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
import torch
from torch import Tensor, nn

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.head_banks import HeadBank, corner_padded
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.head_capacity import task_head_layers
from src.dojos.resident.metric.metric_graders import CLASS_COUNT, PADDED_SETTING
from src.dojos.resident.metric.readouts import (
    ClassReadout,
    MaskedVectorReadout,
    RegressionReadout,
)

# The padded task head's prefix (MetricHead's readout MLP; its last
# Linear is the padded layer)
_TASK_HEAD = "readout.mlp"


# The readouts' constants the families pad (MetricHead's readout buffers)
_LOG_PRIOR = "readout.log_prior"
_MEANS, _STDS = "readout.means", "readout.stds"
_MEAN, _STD, _LOCATION = "readout.mean", "readout.std", "readout.location"

# A shape's key: what members of one bank share
ShapeKey = tuple[object, ...]


class PaddingFamily(ABC):
    """Strategy: one family's membership, bank shape, constants and
    answers (module docstring's table)."""

    @abstractmethod
    def admits(self, shape: HeadShape) -> bool:
        """Whether shape joins the family.

        Inputs: shape. Output: bool. Side effects: none.
        Exceptions: none.
        """

    @abstractmethod
    def key_of(self, shape: HeadShape) -> ShapeKey:
        """What members of one bank share (shape without its width).

        Inputs: shape (admitted). Output: hashable tuple.
        Side effects: none. Exceptions: none.
        """

    @abstractmethod
    def bank_shape(self, member: HeadShape, width: int) -> HeadShape:
        """The bank's shape at width, from any member's.

        Inputs: member (admitted), width (the widest member's).
        Output: HeadShape. Side effects: none. Exceptions: none.
        """

    @abstractmethod
    def padded_constants(
        self, head: nn.Module, own: HeadShape, width: int
    ) -> dict[str, Tensor]:
        """head's buffers as the bank holds them at width.

        Inputs: head, own (its shape), width.
        Output: dotted name -> tensor (one head's, no leading H).
        Side effects: none. Exceptions: none.
        """

    @abstractmethod
    def padded_answers(self, answers: np.ndarray, width: int) -> np.ndarray:
        """A member's lesson answers as the bank's.

        Inputs: answers ([n, *own answer_shape]), width.
        Output: [n, *bank answer_shape] in the bank's dtype.
        Side effects: none. Exceptions: none.
        """


class ClassPadding(PaddingFamily):
    """The classes family (module docstring)."""

    def admits(self, shape: HeadShape) -> bool:
        """See PaddingFamily: a ClassReadout shape."""
        return shape.grader == ClassReadout.__name__

    def key_of(self, shape: HeadShape) -> ShapeKey:
        """See PaddingFamily: everything but the last layer's width."""
        return (replace(shape, parameters=_widened(shape.parameters, None)),)

    def bank_shape(self, member: HeadShape, width: int) -> HeadShape:
        """See PaddingFamily: member at width, PADDED_SETTING added."""
        settings = tuple(sorted({*member.settings, PADDED_SETTING}))
        return replace(
            member,
            parameters=_widened(member.parameters, width),
            settings=settings,
        )

    def padded_constants(
        self, head: nn.Module, own: HeadShape, width: int
    ) -> dict[str, Tensor]:
        """See PaddingFamily: log prior padded with 0, CLASS_COUNT added."""
        result = dict(head.named_buffers())
        result[_LOG_PRIOR] = corner_padded(result[_LOG_PRIOR], (width,), 0.0)
        result[CLASS_COUNT] = torch.tensor(_width_of(own), dtype=torch.int64)
        return result

    def padded_answers(self, answers: np.ndarray, width: int) -> np.ndarray:
        """See PaddingFamily: unchanged (a class index)."""
        return answers


class MaskedVectorPadding(PaddingFamily):
    """The masked vector family (module docstring)."""

    def admits(self, shape: HeadShape) -> bool:
        """See PaddingFamily: a MaskedVectorReadout shape, or a
        RegressionReadout shape of loss mse."""
        if shape.grader == MaskedVectorReadout.__name__:
            return True
        mse = ("loss", RegressionLossKind.MSE.value)
        return shape.grader == RegressionReadout.__name__ and shape.settings == (mse,)

    def key_of(self, shape: HeadShape) -> ShapeKey:
        """See PaddingFamily: reduction, parameters but the last layer's
        width, scope (grader, settings and answer are the family's)."""
        return (shape.reduction, _widened(shape.parameters, None), shape.scoped)

    def bank_shape(self, member: HeadShape, width: int) -> HeadShape:
        """See PaddingFamily: a MaskedVectorReadout shape at width, answers
        float32 [width], no settings."""
        return HeadShape(
            MaskedVectorReadout.__name__,
            member.reduction,
            _widened(member.parameters, width),
            (),
            (width,),
            torch.float32,
            member.scoped,
        )

    def padded_constants(
        self, head: nn.Module, own: HeadShape, width: int
    ) -> dict[str, Tensor]:
        """See PaddingFamily: means padded with 0, stds with 1; a
        regression's mean and std as column 0 (its Huber location
        dropped: MSE never reads it)."""
        result = dict(head.named_buffers())
        if own.grader == RegressionReadout.__name__:
            result[_MEANS] = result.pop(_MEAN).reshape(1)
            result[_STDS] = result.pop(_STD).reshape(1)
            del result[_LOCATION]
        result[_MEANS] = corner_padded(result[_MEANS], (width,), 0.0)
        result[_STDS] = corner_padded(result[_STDS], (width,), 1.0)
        return result

    def padded_answers(self, answers: np.ndarray, width: int) -> np.ndarray:
        """See PaddingFamily: float32 [n, width], NaN past the member's
        columns (a regression's one value in column 0)."""
        values = answers.astype(np.float32).reshape(len(answers), -1)
        result = np.full((len(answers), width), np.nan, dtype=np.float32)
        result[:, : values.shape[1]] = values
        return result


# Every family (a shape joins at most one: their graders differ)
FAMILIES: tuple[PaddingFamily, ...] = (ClassPadding(), MaskedVectorPadding())


@dataclass(frozen=True)
class HeadPadding:
    """How one dojo's head pads into its bank.

    family: its PaddingFamily. own: the dojo's head shape. bank: the
    bank's (its lesson block's), of the same parameter names.
    """

    family: PaddingFamily
    own: HeadShape
    bank: HeadShape

    @property
    def width(self) -> int:
        """The bank's output width. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return _width_of(self.bank)

    def padded_parameters(self, head: nn.Module) -> dict[str, Tensor]:
        """head's parameters at the bank's shapes (zero past its own).

        Inputs: head (of shape own). Output: dotted name -> tensor
            (detached). Side effects: none. Exceptions: none.

        Example:
            >>> padding.padded_parameters(dojo.head())["readout.mlp.2.weight"].shape
            torch.Size([17, 256])
        """
        own = dict(head.named_parameters())
        return {
            name: corner_padded(own[name].detach(), shape, 0.0)
            for name, shape in self.bank.parameters
        }

    def padded_constants(self, head: nn.Module) -> dict[str, Tensor]:
        """head's buffers as the bank holds them (the family's).

        Inputs: head. Output: dotted name -> tensor. Side effects: none.
        Exceptions: none.

        Example:
            >>> padding.padded_constants(dojo.head())["readout.classes"]
            tensor(3)
        """
        return self.family.padded_constants(head, self.own, self.width)

    def padded_answers(self, answers: np.ndarray) -> np.ndarray:
        """answers as the bank's (the family's).

        Inputs: answers ([n, *own.answer_shape]).
        Output: [n, *bank.answer_shape]. Side effects: none.
        Exceptions: none.

        Example:
            >>> padding.padded_answers(np.array([0.5], np.float32)).shape
            (1, 48)
        """
        return self.family.padded_answers(answers, self.width)


def head_paddings(shapes: Mapping[str, HeadShape]) -> dict[str, HeadPadding]:
    """Each padded dojo's HeadPadding: dojos grouped by family and key;
    a group of two or more distinct shapes pads to its widest.

    Inputs: shapes (dojo name -> its head shape).
    Output: dojo name -> HeadPadding, for the dojos of padded groups only
        (any other keeps its own shape and bank).
    Side effects: none. Exceptions: none.

    Example:
        >>> sorted(head_paddings({d.name: d.head_shape() for d in dojos}))
        ['rarity.mtg', 'type.yugioh']
    """
    result: dict[str, HeadPadding] = {}

    # Group admitted dojos by family and key
    groups: dict[tuple[PaddingFamily, ShapeKey], dict[str, HeadShape]] = {}
    for dojo, shape in shapes.items():
        family = _family_of(shape)
        if family is not None:
            groups.setdefault((family, family.key_of(shape)), {})[dojo] = shape

    # Each group of two shapes or more: its bank at the widest
    for (family, _), members in groups.items():
        if len({shape.name for shape in members.values()}) < 2:
            continue
        width = max(_width_of(shape) for shape in members.values())
        bank = family.bank_shape(next(iter(members.values())), width)
        for dojo, shape in members.items():
            result[dojo] = HeadPadding(family, shape, bank)
    return result


def padded_bank(
    shape: HeadShape,
    heads: Mapping[str, nn.Module],
    paddings: Mapping[str, HeadPadding],
) -> HeadBank:
    """A bank of padded heads: each head's parameters and constants
    padded, stacked in head order; each head its own reset template.

    Inputs: shape (the bank's: every padding's bank), heads (dojo ->
        head, in head index order), paddings (a padding per head).
    Output: HeadBank (on the heads' device). Side effects: none on the
        heads (copied).
    Exceptions: ValueError for a head without a padding into shape, or
        constants that differ in name or shape (as HeadBank.of_rows).

    Example:
        >>> bank = padded_bank(paddings["rarity.mtg"].bank, heads, paddings)
    """
    # Validate: every head padded into this bank
    strays = sorted(
        dojo for dojo in heads if dojo not in paddings or paddings[dojo].bank != shape
    )
    if strays:
        raise ValueError(f"{strays} do not pad into the bank {shape.name}")

    # Each head's padded rows and own template, then stacked
    return HeadBank.of_rows(
        shape,
        {dojo: paddings[dojo].padded_parameters(h) for dojo, h in heads.items()},
        {dojo: paddings[dojo].padded_constants(h) for dojo, h in heads.items()},
        {dojo: copy.deepcopy(head) for dojo, head in heads.items()},
    )


def _family_of(shape: HeadShape) -> PaddingFamily | None:
    """The family admitting shape, or None.

    Private helper - single consumer is head_paddings.
    Inputs: shape. Output: PaddingFamily or None. Side effects: none.
    Exceptions: none.
    """
    return next((family for family in FAMILIES if family.admits(shape)), None)


def _width_of(shape: HeadShape) -> int:
    """shape's last layer's output width (its bias's length).

    Private helper - consumers are head_paddings, HeadPadding.width and
    ClassPadding.padded_constants.
    Inputs: shape (with a task head). Output: int. Side effects: none.
    Exceptions: ValueError without a task head.
    """
    _, bias = _last_layer(shape.parameters)
    return dict(shape.parameters)[bias][0]


def _widened(
    parameters: tuple[tuple[str, tuple[int, ...]], ...], width: int | None
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """parameters with the last layer's output axis set to width (-1 for
    None: a key without the width).

    Private helper - consumers are the families' key_of and bank_shape.
    Inputs: parameters (a HeadShape's), width. Output: the same layout.
    Side effects: none. Exceptions: none.
    """
    size = -1 if width is None else width
    last = _last_layer(parameters)
    return tuple(
        (name, (size, *shape[1:]) if name in last else shape)
        for name, shape in parameters
    )


def _last_layer(
    parameters: tuple[tuple[str, tuple[int, ...]], ...],
) -> tuple[str, str]:
    """The task head's last Linear's weight and bias names
    (head_capacity.task_head_layers: any HeadCapacity's layout).

    Private helper - consumers are _width_of and _widened.
    Inputs: parameters (a HeadShape's). Output: (weight, bias) names.
    Side effects: none. Exceptions: ValueError without a task head or
        for a head of another layout.
    """
    try:
        layers = task_head_layers((name for name, _ in parameters), _TASK_HEAD)
    except KeyError as missing:
        raise ValueError(f"no task head {_TASK_HEAD} in {parameters}") from missing
    last = f"{_TASK_HEAD}.{layers[-1]}"
    return f"{last}.weight", f"{last}.bias"
