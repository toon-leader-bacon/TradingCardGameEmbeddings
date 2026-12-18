"""MetricTask: a metric dojo's per-order task data (CardOrder.task), on
the device. Rows of the order belong to units (a pooled group of rows:
an example's card or deck, one side of a pair, one option, a context);
each unit belongs to one example of the order and has a role in it.
Labels never enter the order: the loss gathers them by label_rows.
"""

from dataclasses import dataclass
from typing import NamedTuple

from torch import Tensor

from src.schema.splits import Split


@dataclass(frozen=True, eq=False)
class MetricTask:
    """split: the examples' split. example_ids: int64 [E], each example's
    id in the split's table, in order. units: int64 [order size], each
    row's unit (-1 for padding rows). unit_examples: int64 [U], each
    unit's example (0..E-1). unit_roles: int64 [U], each unit's role in
    its example (the shape's: 0 for the example's own unit, an option,
    or a pair's first side; 1 for a pair's second side or a context).
    swapped: bool [E] for a pair shape on TRAIN (the sides exchanged and
    the label to flip), else None. label_rows: int64 [E], each example's
    row in the split's resident label table (its id when the table is
    whole; its position in the resident slice otherwise), so an order is
    valid only while the slice it was built for stays resident.
    example_ids stay global (the host's example tables are whole); on the
    device they give example_count. Units are numbered in row order, an
    example's units contiguous; a unit may have no rows (an empty deck).
    """

    split: Split
    example_ids: Tensor
    units: Tensor
    unit_examples: Tensor
    unit_roles: Tensor
    swapped: Tensor | None
    label_rows: Tensor

    @property
    def example_count(self) -> int:
        """E, from the shape. Inputs: none. Output: int. Side effects:
        none. Exceptions: none.

        Example:
            >>> task.example_count
            512
        """
        return int(self.example_ids.shape[0])

    @property
    def unit_count(self) -> int:
        """U, from the shape. Inputs: none. Output: int. Side effects:
        none. Exceptions: none.

        Example:
            >>> task.unit_count
            1024
        """
        return int(self.unit_examples.shape[0])


class LabelTensors(NamedTuple):
    """Labels as tensors: a split's table (one row per example) or an
    order's batch (in its examples' order). values: as ExampleLabels'.
    mask: a masked vector's bool [n, size], else None."""

    values: Tensor
    mask: Tensor | None
