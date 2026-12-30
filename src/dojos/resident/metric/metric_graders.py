"""Metric graders: the metric readouts' lessons graded over a head bank
(plans/archive/step_program.md, build step 3). Each mirrors its readout's loss
and baseline (`readouts.py`) lesson by lesson, so a one-dojo step grades
as today's DojoLoss does.

A grader is two Strategies:
- an InputRead (by the shape's reduction class) turns a lesson's unit
  vectors into the readout's input: CardReduction and PooledReduction
  read unit 0, PairReduction joins units 0 and 1;
- a LessonLoss (by the readout class) turns the bank MLP's outputs and
  the answers into per-lesson sums (value, baseline, weight).
The option choice readout reads options against a context and has its
own grader (OptionChoiceGrader).

The per-lesson formulas restate readouts.py's Readout.loss (the
equivalence tests hold them equal); build step 4 moves training onto the
graders and retires Readout.loss, leaving these the one copy. A lesson
block's weights (1 for metric lessons, 0 padding) scale each lesson's
sums; LessonSums.weights are what a dojo's mean is over.

bank_mlp runs a stacked task head (head_capacity.py: Linears at
indices 0, 2, ..., GELU between; one Linear for a linear head) for every
lesson: each layer for every head of the bank at once, then each
lesson's own head's output picked (fixed shapes, one matmul a layer;
the compute grows with the bank's heads, which the spike measured at 37
heads).
"""

from typing import NamedTuple, Protocol

import torch
import torch.nn.functional as functional
from torch import Tensor

from src.dojos.loss.huber_loss import DEFAULT_HUBER_DELTA, huber_values
from src.dojos.resident.graders import DojoTallies, UnitPooling, block_units, tallies_of
from src.dojos.resident.head_banks import HeadBank
from src.dojos.resident.metric.head_capacity import task_head_layers
from src.utils.step_planning.step_input import BatchArrays, LessonBlock

# The head modules' names the graders read (MetricHead's submodules)
READOUT_MLP = "readout.mlp"
OPTION_MLP = "readout.option_mlp"
SKIP_MLP = "readout.skip_mlp"
SKIP_VECTOR = "reduction.skip"
POOL_QUERY = "reduction.pool.query"
POOL_EMPTY = "reduction.pool.empty"
# A padded class bank's setting and per-head class counts (padded_heads.py)
PADDED_SETTING = ("width", "padded")
CLASS_COUNT = "readout.classes"


def bank_mlp(bank: HeadBank, prefix: str, inputs: Tensor, heads: Tensor) -> Tensor:
    """The task head at prefix (Linears `<prefix>.0`, `<prefix>.2`, ...,
    a GELU between each pair: any HeadCapacity's) of each lesson's head
    on its inputs. Which layers the bank holds is read off its
    parameters (static per bank, safe under capture).

    Inputs: bank, prefix (e.g. "readout.mlp"), inputs (float [n, F]),
        heads (int64 [n], >= 0).
    Output: float [n, out]. Side effects: none beyond autograd.
    Exceptions: KeyError for a prefix the bank lacks; ValueError for a
        head of another layout (head_capacity.task_head_layers).

    Example:
        >>> bank_mlp(bank, "readout.mlp", features, heads).shape
        torch.Size([512, 1])
    """
    result = inputs

    # Each layer for every head, then each lesson's head's outputs
    layers = task_head_layers((name for name, _ in bank.shape.parameters), prefix)
    for place, layer in enumerate(layers):
        result = _every_head_linear(
            result,
            bank.parameter_of(f"{prefix}.{layer}.weight"),
            bank.parameter_of(f"{prefix}.{layer}.bias"),
            heads,
        )
        if place < len(layers) - 1:
            result = functional.gelu(result)
    return result


def _every_head_linear(
    inputs: Tensor, weights: Tensor, biases: Tensor, heads: Tensor
) -> Tensor:
    """One stacked Linear layer: every head on every lesson in one
    matmul, then each lesson's head's outputs.

    Private helper - single consumer is bank_mlp.
    Inputs: inputs (float [n, F]), weights (float [H, out, F]), biases
        (float [H, out]), heads (int64 [n], >= 0).
    Output: float [n, out]. Side effects: none beyond autograd.
    Exceptions: none.
    """
    count, outputs, features = weights.shape
    stacked = weights.permute(2, 0, 1).reshape(features, count * outputs)
    every = (inputs @ stacked.to(inputs.dtype)).reshape(-1, count, outputs)
    picked = every[torch.arange(len(heads), device=heads.device), heads]
    return picked + biases[heads].to(picked.dtype)


class LessonSums(NamedTuple):
    """Per-lesson sums a LessonLoss gives: values, baselines, weights,
    float32 [n] each."""

    values: Tensor
    baselines: Tensor
    weights: Tensor


class InputRead(Protocol):
    """Strategy: a lesson's unit vectors -> its readout input."""

    def inputs_of(self, units: Tensor) -> Tensor:
        """Inputs: units (float [n, R, D]). Output: float [n, F].
        Side effects: none. Exceptions: none."""
        ...


class LessonLoss(Protocol):
    """Strategy: a readout's loss and baseline, lesson by lesson."""

    @property
    def mlp(self) -> str:
        """Its MLP's prefix in the bank. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """Inputs: bank (its constants), outputs (float [n, out], the
            MLP's), answers ([n, *answer_shape]), heads (int64 [n], >= 0).
        Output: LessonSums. Side effects: none beyond autograd.
        Exceptions: none."""
        ...


class FirstUnit:
    """Satisfies InputRead: unit 0 (CardReduction, PooledReduction)."""

    def inputs_of(self, units: Tensor) -> Tensor:
        """See InputRead: [n, D]."""
        return units[:, 0]


class JoinedPair:
    """Satisfies InputRead: units 0 and 1 joined (PairReduction)."""

    def inputs_of(self, units: Tensor) -> Tensor:
        """See InputRead: [n, 2 D]."""
        return torch.cat([units[:, 0], units[:, 1]], dim=1)


class RegressionLoss:
    """Satisfies LessonLoss: RegressionReadout's (z-scored by the bank's
    mean and std; MSE, or Huber at DEFAULT_HUBER_DELTA with the baseline
    at the bank's location)."""

    mlp = READOUT_MLP

    def __init__(self, huber: bool) -> None:
        """Inputs: huber (the shape's loss setting). Output: none.
        Side effects: none. Exceptions: none."""
        self._huber = huber

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """See LessonLoss."""
        predictions = outputs[:, 0].float()
        mean = bank.constant_of("readout.mean")[heads]
        std = bank.constant_of("readout.std")[heads]
        z = (answers.float() - mean) / std
        if self._huber:
            location = bank.constant_of("readout.location")[heads]
            values = huber_values(predictions - z, DEFAULT_HUBER_DELTA)
            baselines = huber_values(z - location, DEFAULT_HUBER_DELTA)
        else:
            values, baselines = (predictions - z) ** 2, z**2
        return LessonSums(values, baselines, torch.ones_like(values))


class ClassLoss:
    """Satisfies LessonLoss: ClassReadout's cross-entropy; baseline the
    bank's log prior of the answer class. Padded (a bank of heads of
    several class counts, padded_heads.py): each lesson's logits at or
    past its head's count (the bank's `readout.classes`) are -inf, so
    the softmax is over its own classes and the padding gets no
    gradient."""

    mlp = READOUT_MLP

    def __init__(self, padded: bool) -> None:
        """Inputs: padded (the shape's width setting). Output: none.
        Side effects: none. Exceptions: none."""
        self._padded = padded

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """See LessonLoss."""
        targets = answers.long()
        logits = outputs.float()
        if self._padded:
            counts = bank.constant_of(CLASS_COUNT)[heads]
            places = torch.arange(logits.shape[1], device=logits.device)
            logits = torch.where(places < counts[:, None], logits, float("-inf"))
        values = functional.cross_entropy(logits, targets, reduction="none")
        baselines = -bank.constant_of("readout.log_prior")[heads, targets]
        return LessonSums(values, baselines, torch.ones_like(values))


class DistributionLoss:
    """Satisfies LessonLoss: DistributionReadout's soft cross-entropy;
    baseline against the bank's log mean."""

    mlp = READOUT_MLP

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """See LessonLoss."""
        targets = answers.float()
        log_predicted = functional.log_softmax(outputs.float(), dim=1)
        values = -(targets * log_predicted).sum(dim=1)
        baselines = -(targets * bank.constant_of("readout.log_mean")[heads]).sum(dim=1)
        return LessonSums(values, baselines, torch.ones_like(values))


class MultiLabelLoss:
    """Satisfies LessonLoss: MultiLabelReadout's binary cross-entropy,
    the mean over values per lesson; baseline at the bank's rate logits."""

    mlp = READOUT_MLP

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """See LessonLoss: today's mean over every (example, value) is the
        mean over lessons of each lesson's mean (one width per bank)."""
        targets = answers.float()
        values = functional.binary_cross_entropy_with_logits(
            outputs.float(), targets, reduction="none"
        ).mean(dim=1)
        rates = bank.constant_of("readout.rate_logits")[heads]
        baselines = functional.binary_cross_entropy_with_logits(
            rates, targets, reduction="none"
        ).mean(dim=1)
        return LessonSums(values, baselines, torch.ones_like(values))


class MaskedVectorLoss:
    """Satisfies LessonLoss: MaskedVectorReadout's squared error over
    observed dims (answers not NaN), z-scored by the bank's means and
    stds; weight = observed dims (today's sum / observed count)."""

    mlp = READOUT_MLP

    def sums(
        self, bank: HeadBank, outputs: Tensor, answers: Tensor, heads: Tensor
    ) -> LessonSums:
        """See LessonLoss: NaN answers are replaced before any arithmetic."""
        observed = ~torch.isnan(answers)
        values_seen = torch.where(observed, answers, 0.0).float()
        z = (values_seen - bank.constant_of("readout.means")[heads]) / bank.constant_of(
            "readout.stds"
        )[heads]
        weights = observed.float()
        values = (weights * (outputs.float() - z) ** 2).sum(dim=1)
        baselines = (weights * z**2).sum(dim=1)
        return LessonSums(values, baselines, weights.sum(dim=1))


class MetricGrader:
    """Satisfies Grader: an example readout's lessons (one input read,
    one lesson loss)."""

    def __init__(self, read: InputRead, loss: LessonLoss) -> None:
        """Inputs: read, loss. Output: none. Side effects: none.
        Exceptions: none."""
        self._read = read
        self._loss = loss

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """See Grader: unit vectors, the input read, the bank MLP, the
        lesson loss, then tallies_of by head (each lesson's sums scaled by
        its weight: 1, padding 0).

        Example:
            >>> MetricGrader(FirstUnit(), RegressionLoss(False)).grade(bank, block, e, batch)
        """
        # Each lesson's units and head (padding clamped; weights drop it)
        units, heads = block_units(embeddings, batch, lessons, metric_pooling(bank))

        # Its readout input, its head's outputs
        outputs = bank_mlp(bank, self._loss.mlp, self._read.inputs_of(units), heads)

        # Per-lesson sums, then each head's means
        sums = self._loss.sums(bank, outputs, lessons.answers, heads)
        return _weighted_tallies(lessons, sums, bank.head_count)


class OptionChoiceGrader:
    """Satisfies Grader: OptionChoiceReadout's lessons. Reads [context or
    -1, each option, -1 past them]: each option scored by the bank's
    option MLP (against the context: [option, context, option * context]
    when the shape has one), the skip by its skip MLP when the shape can
    skip (reading the context, or the bank's learned skip vector);
    cross-entropy over the lesson's choices (answer: the option's place,
    the option count for a skip); baseline log(choices). A lesson with no
    choice (padding) scores 0, never a log-sum-exp over nothing. Whether
    the shape has a context and can skip is read off the bank's
    parameters (a static check per bank, safe under capture)."""

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """See Grader.

        Example:
            >>> OptionChoiceGrader().grade(bank, block, embeddings, batch).values
        """
        reads = lessons.reads.long()
        has_context = _has_context(bank)
        can_skip = bank.has_parameter(f"{SKIP_MLP}.0.weight")

        # Units: the context (column 0) and the options (columns 1..)
        units, heads = block_units(embeddings, batch, lessons, metric_pooling(bank))
        context, options = units[:, 0], units[:, 1:]
        is_option = reads[:, 1:] != -1
        counts = is_option.sum(dim=1)

        # Option logits, -inf past each lesson's options; the skip's
        logits = _option_logits(bank, context, options, heads, has_context)
        choices = torch.where(is_option, logits, float("-inf"))
        skip_logits = None
        if can_skip:
            skip_inputs = (
                context if has_context else bank.parameter_of(SKIP_VECTOR)[heads]
            )
            skip_logits = bank_mlp(bank, SKIP_MLP, skip_inputs.to(units.dtype), heads)[
                :, 0
            ]
            choices = torch.cat([choices, skip_logits.float()[:, None]], dim=1)

        # Cross-entropy over the choices, baseline log(choices)
        has_choice = (choices > float("-inf")).any(dim=1, keepdim=True)
        totals = torch.logsumexp(torch.where(has_choice, choices, 0.0), dim=1)
        targets = lessons.answers.long()
        is_skip = targets >= counts
        places = torch.minimum(targets, (counts - 1).clamp(min=0))
        picked = logits.gather(1, places[:, None])[:, 0]
        if skip_logits is not None:
            picked = torch.where(is_skip, skip_logits.float(), picked)
        choice_counts = counts.float() + (1.0 if can_skip else 0.0)
        values = torch.where(has_choice[:, 0], totals - picked, 0.0)
        baselines = torch.log(choice_counts.clamp(min=1.0))
        sums = LessonSums(values, baselines, torch.ones_like(values))
        return _weighted_tallies(lessons, sums, bank.head_count)


def metric_pooling(bank: HeadBank) -> UnitPooling:
    """The bank's pooling: `reduction.pool.query` (attention) and
    `reduction.pool.empty` (placeholders), each when it holds them.

    Inputs: bank. Output: UnitPooling. Side effects: none.
    Exceptions: none.

    Example:
        >>> metric_pooling(bank).queries is None
        True
    """
    return UnitPooling(
        bank.parameter_of(POOL_QUERY) if bank.has_parameter(POOL_QUERY) else None,
        bank.parameter_of(POOL_EMPTY) if bank.has_parameter(POOL_EMPTY) else None,
    )


def _option_logits(
    bank: HeadBank, context: Tensor, options: Tensor, heads: Tensor, has_context: bool
) -> Tensor:
    """Every option slot's logit from the bank's option MLP (against the
    context when the shape has one).

    Private helper - single consumer is OptionChoiceGrader.grade.
    Inputs: bank, context (float [n, D]), options (float [n, k, D]),
        heads (int64 [n]), has_context. Output: float32 [n, k].
    Side effects: none beyond autograd. Exceptions: none.
    """
    count, slots, _ = options.shape
    features = options
    if has_context:
        around = context[:, None, :].expand_as(options)
        features = torch.cat([options, around, options * around], dim=2)
    flat = features.reshape(count * slots, -1)
    logits = bank_mlp(bank, OPTION_MLP, flat, heads.repeat_interleave(slots))
    return logits.reshape(count, slots).float()


def _has_context(bank: HeadBank) -> bool:
    """Whether the option MLP reads [option, context, option * context]:
    its input is three times the pooled width.

    Private helper - single consumer is OptionChoiceGrader.grade.
    Inputs: bank. Output: bool. Side effects: none. Exceptions: none.
    """
    option_inputs = bank.parameter_of(f"{OPTION_MLP}.0.weight").shape[2]
    return bool(option_inputs == 3 * bank.parameter_of(POOL_EMPTY).shape[1])


def _weighted_tallies(
    lessons: LessonBlock, sums: LessonSums, head_count: int
) -> DojoTallies:
    """sums scaled by each lesson's weight (1, padding 0), then tallied.

    Private helper - consumers are MetricGrader and OptionChoiceGrader.
    Inputs: lessons, sums, head_count. Output: DojoTallies.
    Side effects: none beyond autograd. Exceptions: none.
    """
    weights = lessons.weights.float()
    return tallies_of(
        lessons.head_indices,
        sums.values * weights,
        sums.baselines * weights,
        sums.weights * weights,
        head_count,
    )
