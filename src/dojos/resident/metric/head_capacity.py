"""Head capacity (Strategy): how much a metric readout's task head can
compute on its own, chosen by the run config per readout family
(plans/head_bank_dedup_options.md, "Head capacity").

- LinearCapacity: one Linear(in, out), no hidden layer.
- MlpCapacity(hidden, depth): Linear(in, hidden) -> GELU, then
  (depth - 1) times Linear(hidden, hidden) -> GELU, then
  Linear(hidden, out). MlpCapacity() is today's head: Linear(in, 256)
  -> GELU -> Linear(256, out).

Every head is an nn.Sequential whose Linears sit at the even indices
(0, 2, 4, ...) with a GELU between each pair, so a head bank grades any
capacity by walking `<prefix>.<i>.weight` (metric_graders.bank_mlp).
Heads of different capacity differ in parameter names or shapes, so
they fall into different HeadShapes (separate banks) on their own.

MetricHeadCapacities is the run's choice: a default for every metric
readout, overridden per ReadoutFamily (readouts.readout_family_of maps a
label to its family).
"""

from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Iterable, Mapping

from torch import nn

# Today's task MLP's hidden width (MlpCapacity's default)
DEFAULT_HIDDEN = 256


class ReadoutFamily(StrEnum):
    """A label's readout family, the key a run's capacity is chosen by
    (the config's `metric_heads:` keys)."""

    REGRESSION = "regression"
    CLASS = "class"
    DISTRIBUTION = "distribution"
    MULTI_LABEL = "multi_label"
    MASKED_VECTOR = "masked_vector"
    OPTIONS = "options"


@dataclass(frozen=True)
class LinearCapacity:
    """A single Linear(in, out): no hidden layer."""

    def task_head(self, in_size: int, out_size: int) -> nn.Sequential:
        """Sequential(Linear(in_size, out_size)).

        Inputs: in_size, out_size (each >= 1). Output: nn.Sequential
            (CPU). Side effects: initializes parameters.
        Exceptions: ValueError for a size < 1.

        Example:
            >>> LinearCapacity().task_head(768, 3)[0].weight.shape
            torch.Size([3, 768])
        """
        _require_sizes(in_size, out_size)
        return nn.Sequential(nn.Linear(in_size, out_size))


@dataclass(frozen=True)
class MlpCapacity:
    """hidden: each hidden layer's width (>= 1). depth: hidden layers
    (>= 1; 1 is today's)."""

    hidden: int = DEFAULT_HIDDEN
    depth: int = 1

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for hidden < 1 or depth < 1."""
        if self.hidden < 1 or self.depth < 1:
            raise ValueError(
                f"an mlp head needs hidden >= 1 and depth >= 1, got hidden "
                f"{self.hidden}, depth {self.depth}"
            )

    def task_head(self, in_size: int, out_size: int) -> nn.Sequential:
        """Linear(in_size, hidden) -> GELU, then (depth - 1) times
        Linear(hidden, hidden) -> GELU, then Linear(hidden, out_size).

        Inputs: in_size, out_size (each >= 1). Output: nn.Sequential
            (CPU). Side effects: initializes parameters.
        Exceptions: ValueError for a size < 1.

        Example:
            >>> len(MlpCapacity(512, depth=2).task_head(768, 1))
            5
        """
        _require_sizes(in_size, out_size)
        widths = [in_size] + [self.hidden] * self.depth
        layers: list[nn.Module] = []

        # Each hidden layer, then the output layer
        for before, after in zip(widths, widths[1:]):
            layers += [nn.Linear(before, after), nn.GELU()]
        layers.append(nn.Linear(self.hidden, out_size))
        return nn.Sequential(*layers)


def task_head_layers(names: Iterable[str], prefix: str) -> tuple[int, ...]:
    """The Sequential indices of the Linears of the task head at prefix,
    read off parameter names: 0, 2, ..., 2k, each with a weight and a bias
    and nothing else under prefix (the layout every HeadCapacity builds).
    The one place that layout is read, so a capacity with another layout
    fails here rather than being graded or padded short.

    Inputs: names (dotted parameter names, e.g. a HeadShape's or a bank's),
        prefix (e.g. "readout.mlp").
    Output: tuple of int (non-empty, ascending).
    Side effects: none.
    Exceptions: KeyError when nothing sits under prefix; ValueError for
        any other layout (a gap, an odd index, a missing bias, another
        parameter).

    Example:
        >>> task_head_layers(["readout.mlp.0.weight", "readout.mlp.0.bias",
        ...                   "readout.mlp.2.weight", "readout.mlp.2.bias"], "readout.mlp")
        (0, 2)
    """
    under = sorted(name for name in names if name.startswith(prefix + "."))
    if not under:
        raise KeyError(f"no task head under {prefix!r}")
    layers = sorted({int(name[len(prefix) + 1 :].split(".")[0]) for name in under})
    expected = [
        f"{prefix}.{index}.{part}" for index in layers for part in ("bias", "weight")
    ]
    if layers != list(range(0, 2 * len(layers), 2)) or under != sorted(expected):
        raise ValueError(
            f"the task head under {prefix!r} is not Linears at 0, 2, 4, ... with "
            f"a weight and a bias each: {under}"
        )
    return tuple(layers)


# A task head's capacity (a sum type: each variant builds its own head)
HeadCapacity = LinearCapacity | MlpCapacity

# Today's head: Linear(in, 256) -> GELU -> Linear(256, out)
DEFAULT_CAPACITY: HeadCapacity = MlpCapacity()


@dataclass(frozen=True)
class MetricHeadCapacities:
    """A run's metric head capacities: default for every readout family
    by_family does not name.

    by_family: read-only (a plain dict is copied into a MappingProxyType).
    """

    default: HeadCapacity = DEFAULT_CAPACITY
    by_family: Mapping[ReadoutFamily, HeadCapacity] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: by_family frozen
        into a MappingProxyType. Exceptions: none."""
        object.__setattr__(self, "by_family", MappingProxyType(dict(self.by_family)))

    def capacity_of(self, family: ReadoutFamily) -> HeadCapacity:
        """family's capacity: by_family's, else the default.

        Inputs: family. Output: HeadCapacity. Side effects: none.
        Exceptions: none.

        Example:
            >>> MetricHeadCapacities().capacity_of(ReadoutFamily.CLASS)
            MlpCapacity(hidden=256, depth=1)
        """
        return self.by_family.get(family, self.default)


# Every readout at today's capacity
DEFAULT_METRIC_HEADS = MetricHeadCapacities()


def _require_sizes(in_size: int, out_size: int) -> None:
    """Raise unless both sizes are >= 1.

    Private helper - callers are the capacities' task_head.
    Inputs: in_size, out_size. Output: none. Side effects: none.
    Exceptions: ValueError naming both.
    """
    if min(in_size, out_size) < 1:
        raise ValueError(f"head sizes must be >= 1, got {in_size}, {out_size}")
