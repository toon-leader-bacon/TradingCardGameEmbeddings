"""Readouts (Strategy): a metric head's task MLP, its loss and its
baseline. An example readout scores one vector per example
(example_readout_of chooses it by label kind); the option choice
readout scores options (OptionInputs).

Label -> readout: loss; baseline (an input-ignoring predictor):
- FloatLabel -> RegressionReadout: MSE or Huber on z-scored labels;
  TRAIN's best constant.
- ClassLabel, BucketedClassLabel -> ClassReadout: cross-entropy; TRAIN's
  class prior.
- DistributionLabel -> DistributionReadout: soft cross-entropy; TRAIN's
  mean distribution.
- MultiHotLabel -> MultiLabelReadout: binary cross-entropy per value;
  TRAIN's per-value rates.
- MaskedVectorLabel -> MaskedVectorReadout: MSE over observed dims,
  z-scored per dim; TRAIN's per-dim means.
- PickIndexLabel -> OptionChoiceReadout: cross-entropy over options (and
  the skip); uniform over the choices.

A binary label is a two-value ClassLabel. Every constant comes from the
TRAIN labels at build time (never cached) and lives in a buffer, so it
moves with the head. A swapping pair's TRAIN orders carry flipped labels
the constants were not fit on: their baselines are slightly off on TRAIN
only (scoring splits never swap). Each task head is built by the run's
HeadCapacity for the label's ReadoutFamily (head_capacity.py; by default
Linear(F, 256) -> GELU -> Linear(256, out)); readout_family_of names a
label's family.
"""

from typing import Generic, NamedTuple, assert_never

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from src.dojos.loss.huber_loss import DEFAULT_HUBER_DELTA, huber_values
from src.dojos.loss.loss_calibration import best_constant_huber_location
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.metric.head_capacity import HeadCapacity, ReadoutFamily
from src.dojos.resident.metric.metric_reductions import InputsT, OptionInputs
from src.dojos.resident.metric.metric_task import LabelTensors
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.tensor_tables.columns import (
    BucketedClassLabel,
    ClassLabel,
    DistributionLabel,
    FloatLabel,
    LabelColumn,
    MaskedVectorLabel,
    MultiHotLabel,
    PickIndexLabel,
)
from src.dojos.tensor_tables.input_tables import ExampleLabels
from src.dojos.tensor_tables.split_tables import LabelStatistics

# Added to TRAIN counts before a prior's log (never log 0)
PRIOR_SMOOTHING = 1.0


class TrainLabels(NamedTuple):
    """What a readout fits its constants on: TRAIN's labels, their
    statistics, and the run's regression loss."""

    labels: ExampleLabels
    statistics: LabelStatistics
    regression_loss: RegressionLossKind


class Readout(nn.Module, Generic[InputsT]):
    """A head's readout over its reduction's InputsT (subclasses hold
    their MLPs and TRAIN constants and implement loss)."""

    def settings(self) -> dict[str, str]:
        """What changes its loss without a parameter (a head shape's
        settings: plans/archive/step_program.md, "Head banks"); none by default.

        Inputs: none. Output: dict of name -> value. Side effects: none.
        Exceptions: none.

        Example:
            >>> readout.settings()
            {}
        """
        return {}

    def loss(self, inputs: InputsT, labels: LabelTensors) -> DojoLoss:
        """The order's loss and baseline.

        Inputs: inputs (the reduction's), labels (in example order).
        Output: DojoLoss (baseline detached, >= 0). Side effects: none.
        Exceptions: none.

        Example:
            >>> readout.loss(features, labels).value.shape
            torch.Size([])
        """
        raise NotImplementedError


class RegressionReadout(Readout[Tensor]):
    """z = (y - mean) / std; MSE (baseline: mean z^2, TRAIN's mean
    predicts 0) or Huber at DEFAULT_HUBER_DELTA (baseline: Huber at
    TRAIN's best constant)."""

    mean: Tensor
    std: Tensor
    location: Tensor

    def __init__(
        self, in_size: int, capacity: HeadCapacity, train: TrainLabels
    ) -> None:
        """Inputs: in_size, capacity, train. Output: none.
        Side effects: initializes parameters.
        Exceptions: ValueError for a constant TRAIN label (std 0) or
            missing statistics.
        """
        super().__init__()
        mean, std = train.statistics.mean, train.statistics.std
        if mean is None or std is None or not std > 0:
            raise ValueError(
                f"a regression readout needs a TRAIN label that varies (std {std})"
            )
        self._huber = train.regression_loss is RegressionLossKind.HUBER
        location = 0.0
        if self._huber:
            z = (train.labels.values.astype(np.float64) - mean) / std
            location = best_constant_huber_location(z, DEFAULT_HUBER_DELTA)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        self.register_buffer("location", torch.tensor(float(location)))
        self.mlp = capacity.task_head(in_size, 1)

    def settings(self) -> dict[str, str]:
        """See Readout: the loss kind (huber or mse)."""
        kind = RegressionLossKind.HUBER if self._huber else RegressionLossKind.MSE
        return {"loss": kind.value}

    def loss(self, inputs: Tensor, labels: LabelTensors) -> DojoLoss:
        """See Readout."""
        predictions = self.mlp(inputs).squeeze(-1).float()
        z = (labels.values.float() - self.mean) / self.std
        if self._huber:
            value = huber_values(predictions - z, DEFAULT_HUBER_DELTA).mean()
            baseline = huber_values(z - self.location, DEFAULT_HUBER_DELTA).mean()
        else:
            value = ((predictions - z) ** 2).mean()
            baseline = (z**2).mean()
        return DojoLoss(value, _baseline(baseline))


class ClassReadout(Readout[Tensor]):
    """Cross-entropy over classes; baseline: TRAIN's smoothed prior."""

    log_prior: Tensor

    def __init__(
        self, in_size: int, capacity: HeadCapacity, classes: int, train: TrainLabels
    ) -> None:
        """Inputs: in_size, capacity, classes (>= 2), train (int64 class
        indices). Output: none. Side effects: initializes parameters.
        Exceptions: ValueError for fewer than two classes.
        """
        super().__init__()
        if classes < 2:
            raise ValueError(f"a class readout needs >= 2 classes, got {classes}")
        counts = np.bincount(train.labels.values.astype(np.int64), minlength=classes)
        smoothed = counts.astype(np.float64) + PRIOR_SMOOTHING
        self.register_buffer(
            "log_prior",
            torch.tensor(np.log(smoothed / smoothed.sum()), dtype=torch.float32),
        )
        self.mlp = capacity.task_head(in_size, classes)

    def loss(self, inputs: Tensor, labels: LabelTensors) -> DojoLoss:
        """See Readout."""
        targets = labels.values.long()
        value = functional.cross_entropy(self.mlp(inputs).float(), targets)
        return DojoLoss(value, _baseline(-self.log_prior[targets].mean()))


class DistributionReadout(Readout[Tensor]):
    """Soft cross-entropy against each example's distribution; baseline:
    TRAIN's mean distribution (smoothed)."""

    log_mean: Tensor

    def __init__(
        self, in_size: int, capacity: HeadCapacity, train: TrainLabels
    ) -> None:
        """Inputs: in_size, capacity, train (float [n, V]). Output: none.
        Side effects: initializes parameters. Exceptions: none."""
        super().__init__()
        values = train.labels.values.astype(np.float64)
        size = values.shape[1]
        totals = values.sum(axis=0) + PRIOR_SMOOTHING / size
        self.register_buffer(
            "log_mean", torch.tensor(np.log(totals / totals.sum()), dtype=torch.float32)
        )
        self.mlp = capacity.task_head(in_size, size)

    def loss(self, inputs: Tensor, labels: LabelTensors) -> DojoLoss:
        """See Readout."""
        targets = labels.values.float()
        log_predicted = functional.log_softmax(self.mlp(inputs).float(), dim=1)
        value = -(targets * log_predicted).sum(dim=1).mean()
        baseline = -(targets * self.log_mean).sum(dim=1).mean()
        return DojoLoss(value, _baseline(baseline))


class MultiLabelReadout(Readout[Tensor]):
    """Independent binary cross-entropy per value; baseline: TRAIN's
    per-value rates (smoothed)."""

    rate_logits: Tensor

    def __init__(
        self, in_size: int, capacity: HeadCapacity, train: TrainLabels
    ) -> None:
        """Inputs: in_size, capacity, train (float [n, V] of 0, 1).
        Output: none. Side effects: initializes parameters.
        Exceptions: none."""
        super().__init__()
        values = train.labels.values.astype(np.float64)
        rates = (values.sum(axis=0) + PRIOR_SMOOTHING) / (
            len(values) + 2 * PRIOR_SMOOTHING
        )
        self.register_buffer(
            "rate_logits",
            torch.tensor(np.log(rates / (1.0 - rates)), dtype=torch.float32),
        )
        self.mlp = capacity.task_head(in_size, values.shape[1])

    def loss(self, inputs: Tensor, labels: LabelTensors) -> DojoLoss:
        """See Readout."""
        targets = labels.values.float()
        value = functional.binary_cross_entropy_with_logits(
            self.mlp(inputs).float(), targets
        )
        baseline = functional.binary_cross_entropy_with_logits(
            self.rate_logits.expand_as(targets), targets
        )
        return DojoLoss(value, _baseline(baseline))


class MaskedVectorReadout(Readout[Tensor]):
    """MSE over observed dimensions, each z-scored by TRAIN's observed
    mean and std (std 1 where constant or unobserved); baseline: TRAIN's
    means (mean z^2 over the observed)."""

    means: Tensor
    stds: Tensor

    def __init__(
        self, in_size: int, capacity: HeadCapacity, train: TrainLabels
    ) -> None:
        """Inputs: in_size, capacity, train (values and mask [n, size]).
        Output: none. Side effects: initializes parameters.
        Exceptions: ValueError without a mask."""
        super().__init__()
        mask = train.labels.mask
        if mask is None:
            raise ValueError("a masked vector readout needs the labels' mask")
        values = np.where(mask, train.labels.values, 0.0).astype(np.float64)
        counts = np.maximum(mask.sum(axis=0), 1)
        means = values.sum(axis=0) / counts
        variances = (values**2).sum(axis=0) / counts - means**2
        stds = np.where(variances > 1e-12, np.sqrt(np.maximum(variances, 0.0)), 1.0)
        self.register_buffer("means", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("stds", torch.tensor(stds, dtype=torch.float32))
        self.mlp = capacity.task_head(in_size, values.shape[1])

    def loss(self, inputs: Tensor, labels: LabelTensors) -> DojoLoss:
        """See Readout."""
        assert labels.mask is not None
        observed = labels.mask.float()
        z = (labels.values.float() - self.means) / self.stds
        predictions = self.mlp(inputs).float()
        total = observed.sum().clamp(min=1.0)
        value = (observed * (predictions - z) ** 2).sum() / total
        baseline = (observed * z**2).sum() / total
        return DojoLoss(value, _baseline(baseline))


class OptionChoiceReadout(Readout[OptionInputs]):
    """One logit per option (and one for the skip, with can_skip);
    cross-entropy over each example's choices; baseline: uniform over
    them (mean log of each example's choice count)."""

    def __init__(
        self, option_size: int, skip_size: int, capacity: HeadCapacity, can_skip: bool
    ) -> None:
        """Inputs: option_size, skip_size, capacity (both MLPs'),
        can_skip. Output: none. Side effects: initializes parameters.
        Exceptions: ValueError as capacity.task_head."""
        super().__init__()
        self.option_mlp = capacity.task_head(option_size, 1)
        self.skip_mlp = capacity.task_head(skip_size, 1) if can_skip else None

    def loss(self, inputs: OptionInputs, labels: LabelTensors) -> DojoLoss:
        """See Readout: labels.values index each example's options (the
        option count for a skip). Every example has at least one option
        (PickIndexLabel.min_options >= 1). Fixed shapes throughout: a
        non-option unit's logit is -inf in the log-sum-exp, and counts
        and firsts are scatters (no device read on the host)."""
        logits = self.option_mlp(inputs.unit_features).squeeze(-1).float()
        examples = inputs.skips.shape[0]
        owners = inputs.unit_examples
        counts = torch.zeros(examples, dtype=torch.int64, device=logits.device)
        counts.index_add_(0, owners, inputs.is_option.to(torch.int64))
        # An example's first unit is its first option (OptionInputs)
        positions = torch.arange(owners.shape[0], device=logits.device)
        firsts = torch.full_like(counts, owners.shape[0])
        firsts = firsts.scatter_reduce(0, owners, positions, reduce="amin")
        targets = labels.values.long()

        # Each example's log-sum-exp over its choices
        option_logits = torch.where(inputs.is_option, logits, float("-inf"))
        choices = [(option_logits, owners)]
        skip_logits = None
        if self.skip_mlp is not None:
            skip_logits = self.skip_mlp(inputs.skips).squeeze(-1).float()
            choices.append((skip_logits, torch.arange(examples, device=logits.device)))
        totals = _log_sum_exp_by_example(choices, examples)

        # The chosen logit: an option's, or the skip's
        is_skip = targets >= counts
        picked = logits[firsts + targets.clamp(max=counts - 1)]
        if skip_logits is not None:
            picked = torch.where(is_skip, skip_logits, picked)
        value = (totals - picked).mean()
        choice_counts = counts.float() + (0.0 if self.skip_mlp is None else 1.0)
        return DojoLoss(value, _baseline(torch.log(choice_counts).mean()))


def example_readout_of(
    label: LabelColumn, train: TrainLabels, in_size: int, capacity: HeadCapacity
) -> Readout[Tensor]:
    """label's example readout (the one place the label variant is
    matched for readouts).

    Inputs: label (not a PickIndexLabel), train, in_size (the
        reduction's example_size), capacity.
    Output: Readout[Tensor] (CPU). Side effects: initializes parameters.
    Exceptions: ValueError for a pick label (an option readout), or as
        the readouts (a constant regression label).

    Example:
        >>> example_readout_of(FloatLabel("v"), train, 768, MlpCapacity())
        RegressionReadout(...)
    """
    match label:
        case FloatLabel():
            return RegressionReadout(in_size, capacity, train)
        case ClassLabel():
            return ClassReadout(in_size, capacity, len(label.values), train)
        case BucketedClassLabel():
            return ClassReadout(in_size, capacity, len(label.names), train)
        case DistributionLabel():
            return DistributionReadout(in_size, capacity, train)
        case MultiHotLabel():
            return MultiLabelReadout(in_size, capacity, train)
        case MaskedVectorLabel():
            return MaskedVectorReadout(in_size, capacity, train)
        case PickIndexLabel():
            raise ValueError("a pick label is read by OptionChoiceReadout")


def readout_family_of(label: LabelColumn) -> ReadoutFamily:
    """label's readout family (the key a run's head capacity is chosen
    by), matched beside example_readout_of.

    Inputs: label. Output: ReadoutFamily. Side effects: none.
    Exceptions: none.

    Example:
        >>> readout_family_of(FloatLabel("v"))
        <ReadoutFamily.REGRESSION: 'regression'>
    """
    match label:
        case FloatLabel():
            return ReadoutFamily.REGRESSION
        case ClassLabel() | BucketedClassLabel():
            return ReadoutFamily.CLASS
        case DistributionLabel():
            return ReadoutFamily.DISTRIBUTION
        case MultiHotLabel():
            return ReadoutFamily.MULTI_LABEL
        case MaskedVectorLabel():
            return ReadoutFamily.MASKED_VECTOR
        case PickIndexLabel():
            return ReadoutFamily.OPTIONS
        case _:
            assert_never(label)


def _log_sum_exp_by_example(
    choices: list[tuple[Tensor, Tensor]], examples: int
) -> Tensor:
    """Per example, log(sum(exp)) over every logit owned by it.

    Private helper - single caller is OptionChoiceReadout.loss.
    Inputs: choices (pairs of logits [n] and their examples [n]),
        examples. Output: float [examples]. Side effects: none.
    Exceptions: none.
    """
    logits = torch.cat([part for part, _ in choices])
    owners = torch.cat([owner for _, owner in choices])
    maxima = torch.full((examples,), float("-inf"), device=logits.device)
    maxima = maxima.scatter_reduce(0, owners, logits, reduce="amax", include_self=True)
    sums = torch.zeros(examples, device=logits.device)
    sums.index_add_(0, owners, torch.exp(logits - maxima[owners]))
    return torch.log(sums) + maxima


def _baseline(value: Tensor) -> Tensor:
    """value detached and floored at 0 (a DojoLoss baseline).

    Private helper - callers are the readouts' loss.
    Inputs: value (scalar). Output: scalar. Side effects: none.
    Exceptions: none.
    """
    return value.detach().clamp(min=0.0)
