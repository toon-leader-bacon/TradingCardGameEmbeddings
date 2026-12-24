"""Reductions: an order's row embeddings -> what the readout scores, one
per example shape (example_shapes.py), each an nn.Module of the metric
head. Two kinds, by what they give the readout: an ExampleReduction one
vector per example ([E, F]); an OptionReduction one vector per unit,
which units are options, and one vector per example's skip
(OptionInputs).

Units are pooled by UnitPool (a mean, or attention with one learned
query; a unit without rows becomes a learned placeholder). Then:
CardReduction takes each example's one card row as is; PooledReduction
each example's pooled unit; PairReduction joins an example's two units
in order ([first, second]); OptionsReduction scores each option against
the example's context unit ([option, context, option * context]), or
alone without a context, and gives the skip the context (or a learned
vector).

No forward or backward reads a device value on the host (a sync): rows
are never picked by a boolean mask, whose output size only the device
knows. Padding rows pool into a spare unit that is dropped, and an
option reduction scores every unit, its readout ignoring the
non-options (found by experiments/2026-12-23_resident_v2_shakeout,
run s1_sync_audit).

Every module resets its own parameters in place (reset_parameters), so
the head keeps its Parameter objects for life.
"""

import math
from enum import StrEnum
from typing import Generic, NamedTuple, TypeVar

import torch
from torch import Tensor, nn

from src.dojos.resident.metric.metric_task import MetricTask


class PoolingKind(StrEnum):
    """How a unit's rows become one vector."""

    MEAN = "mean"
    ATTENTION = "attention"


class OptionInputs(NamedTuple):
    """What an option readout scores, one row per unit (fixed shape: no
    boolean pick of the options).

    unit_features: float [U, F], each unit's option features (a context
        unit's row is scored and then ignored). unit_examples: int64 [U], each
        unit's example (0..E-1), an example's units contiguous with its
        options first and in order. is_option: bool [U], which units are
        options. skips: float [E, F'], each example's skip input.
    """

    unit_features: Tensor
    unit_examples: Tensor
    is_option: Tensor
    skips: Tensor


# What a reduction gives its readout: Tensor [E, F] or OptionInputs
InputsT = TypeVar("InputsT")


class Reduction(nn.Module, Generic[InputsT]):
    """embeddings + task -> InputsT (subclasses implement forward)."""

    def reduced(self, embeddings: Tensor, task: MetricTask) -> InputsT:
        """forward, typed.

        Inputs: embeddings (float [order size, D]), task.
        Output: InputsT. Side effects: none. Exceptions: none.

        Example:
            >>> reduction.reduced(embeddings, task).shape
            torch.Size([512, 768])
        """
        result: InputsT = self(embeddings, task)
        return result


class ExampleReduction(Reduction[Tensor]):
    """One vector per example. example_size: its width F."""

    example_size: int


class OptionReduction(Reduction[OptionInputs]):
    """Option and skip vectors. option_size, skip_size: their widths."""

    option_size: int
    skip_size: int


class UnitPool(nn.Module):
    """Pools each unit's rows into one vector (the placeholder for a unit
    without rows)."""

    def __init__(self, dim: int, pooling: PoolingKind) -> None:
        """Inputs: dim (>= 1), pooling. Output: none.
        Side effects: initializes parameters (torch's global RNG).
        Exceptions: ValueError for dim < 1.

        Example:
            >>> UnitPool(64, PoolingKind.ATTENTION)
        """
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self._pooling = pooling
        self.empty = nn.Parameter(torch.empty(dim))
        self.query = (
            nn.Parameter(torch.empty(dim)) if pooling is PoolingKind.ATTENTION else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reinitialize the placeholder (and query) in place.
        Inputs: none. Output: none. Side effects: overwrites them.
        Exceptions: none."""
        reset_vector(self.empty)
        if self.query is not None:
            reset_vector(self.query)

    def forward(self, embeddings: Tensor, task: MetricTask) -> Tensor:
        """Each unit's pooled vector, the placeholder for a unit without
        rows. Rows are weighted alike whatever their copies: a copy count
        reaches the encoder (its attention key weights), not the pool.

        Inputs: embeddings (float [order size, D]), task (units).
        Output: float [U, D]. Side effects: none. Exceptions: none.

        Example:
            >>> pool(embeddings, task).shape
            torch.Size([1024, 768])
        """
        # Padding rows (-1) go to a spare unit U, zeroed and dropped at
        # the end: every row is kept, so no shape depends on the data
        real = task.units >= 0
        units, dim = task.unit_count, embeddings.shape[1]
        owners = torch.where(real, task.units, units)
        rows = torch.where(real[:, None], embeddings, 0.0)
        # Counts and weights in float32 whatever the rows' dtype: bf16
        # stops counting at 256 (256 + 1 rounds to 256)
        counts = torch.zeros(units + 1, device=rows.device, dtype=torch.float32)
        counts.index_add_(0, owners, real.to(torch.float32))

        # Each row's weight within its unit: equal, or the query's softmax
        if self.query is None:
            weights = 1.0 / counts.clamp(min=1.0)[owners]
        else:
            scores = (rows @ self.query.to(rows.dtype)).float() / math.sqrt(dim)
            weights = _unit_softmax(scores, owners, units + 1)
        pooled = torch.zeros(units + 1, dim, device=rows.device, dtype=rows.dtype)
        pooled.index_add_(0, owners, rows * weights.to(rows.dtype)[:, None])
        empty = self.empty.to(rows.dtype).expand(units, dim)
        return torch.where(counts[:units, None] > 0, pooled[:units], empty)


class CardReduction(ExampleReduction):
    """Satisfies ExampleReduction: each example's one card row (units are
    single rows, one per example, in row order)."""

    def __init__(self, dim: int) -> None:
        """Inputs: dim. Output: none. Side effects: none.
        Exceptions: none."""
        super().__init__()
        self.example_size = dim

    def forward(self, embeddings: Tensor, task: MetricTask) -> Tensor:
        """See Reduction: the real rows, [E, D]: the first E rows (a card
        example's unit is its row, units are numbered in row order and
        padding rows, -1, come only past the kept cards), so a slice of
        host-known size: no device read, forward or backward."""
        return embeddings[: task.example_count]


class PooledReduction(ExampleReduction):
    """Satisfies ExampleReduction: each example's one unit, pooled."""

    def __init__(self, dim: int, pooling: PoolingKind) -> None:
        """Inputs: dim, pooling. Output: none. Side effects: initializes
        parameters. Exceptions: as UnitPool."""
        super().__init__()
        self.pool = UnitPool(dim, pooling)
        self.example_size = dim

    def forward(self, embeddings: Tensor, task: MetricTask) -> Tensor:
        """See Reduction: [E, D] (units are examples)."""
        return self.pool(embeddings, task)


class PairReduction(ExampleReduction):
    """Satisfies ExampleReduction: an example's two units joined in order."""

    def __init__(self, dim: int, pooling: PoolingKind) -> None:
        """Inputs: dim, pooling. Output: none. Side effects: initializes
        parameters. Exceptions: as UnitPool."""
        super().__init__()
        self.pool = UnitPool(dim, pooling)
        self.example_size = 2 * dim

    def forward(self, embeddings: Tensor, task: MetricTask) -> Tensor:
        """See Reduction: [E, 2 D], [unit 2e, unit 2e + 1]."""
        pooled = self.pool(embeddings, task)
        return pooled.reshape(task.example_count, self.example_size)


class OptionsReduction(OptionReduction):
    """Satisfies OptionReduction: options against a context, or alone."""

    def __init__(
        self, dim: int, pooling: PoolingKind, has_context: bool, can_skip: bool
    ) -> None:
        """Inputs: dim, pooling, has_context, can_skip (whether the label
            allows no pick; without a context the skip then reads a
            learned vector, else zeros nobody reads).
        Output: none. Side effects: initializes parameters.
        Exceptions: as UnitPool."""
        super().__init__()
        self.pool = UnitPool(dim, pooling)
        self.has_context = has_context
        learned_skip = can_skip and not has_context
        self.skip = nn.Parameter(torch.empty(dim)) if learned_skip else None
        self.option_size = 3 * dim if has_context else dim
        self.skip_size = dim
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reinitialize the skip vector (without a context) in place.
        Inputs: none. Output: none. Side effects: overwrites it.
        Exceptions: none."""
        if self.skip is not None:
            reset_vector(self.skip)

    def forward(self, embeddings: Tensor, task: MetricTask) -> OptionInputs:
        """See Reduction: role-0 units are options, a role-1 unit is its
        example's context."""
        pooled = self.pool(embeddings, task)
        is_option = task.unit_roles == 0
        if not self.has_context:
            skips = (
                self.skip.to(pooled.dtype).expand(task.example_count, -1)
                if self.skip is not None
                else pooled.new_zeros(task.example_count, self.skip_size)
            )
            return OptionInputs(pooled, task.unit_examples, is_option, skips)

        # One context unit per example: summing each example's role-1
        # units gathers it, in example order, at a fixed shape (the other
        # units add 0 x their vector: pooled vectors are always finite)
        is_context = (task.unit_roles == 1).to(pooled.dtype)
        contexts = pooled.new_zeros(task.example_count, pooled.shape[1])
        contexts.index_add_(0, task.unit_examples, pooled * is_context[:, None])
        context = contexts[task.unit_examples]
        features = torch.cat([pooled, context, pooled * context], dim=1)
        return OptionInputs(features, task.unit_examples, is_option, contexts)


def reset_vector(vector: nn.Parameter) -> None:
    """Fill vector in place with N(0, 1 / D).

    Inputs: vector (1-D). Output: none. Side effects: overwrites it.
    Exceptions: none.

    Example:
        >>> reset_vector(pool.empty)
    """
    with torch.no_grad():
        vector.normal_(0.0, 1.0 / math.sqrt(vector.shape[0]))


def _unit_softmax(scores: Tensor, owners: Tensor, units: int) -> Tensor:
    """Each row's softmax weight among its unit's rows.

    Private helper - single caller is UnitPool.forward.
    Inputs: scores (float32 [n]), owners (int64 [n]), units.
    Output: float [n]. Side effects: none. Exceptions: none.
    """
    maxima = torch.full(
        (units,), float("-inf"), device=scores.device, dtype=scores.dtype
    )
    maxima = maxima.scatter_reduce(0, owners, scores, reduce="amax", include_self=True)
    exponents = torch.exp(scores - maxima[owners])
    totals = torch.zeros(units, device=scores.device, dtype=scores.dtype)
    totals.index_add_(0, owners, exponents)
    return exponents / totals[owners]
