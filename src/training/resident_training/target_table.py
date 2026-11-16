"""TargetTable: one split's teacher vectors in card rows, the targets of
the teacher-similarity KL loss."""

import dataclasses
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.teacher_placement import teacher_placement_of


@dataclass(frozen=True, eq=False)
class TargetTable:
    """One split's teacher vectors, laid out in card rows.

    rows: the row space. split: the teacher's split.
    vectors: float32 [n, t]; unit length where covered, zero elsewhere.
    covered: bool [n]: the teacher has a non-zero vector for the row.
    """

    rows: CardRows
    split: Split
    vectors: torch.Tensor
    covered: torch.Tensor

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if vectors is not float32 [rows.count, t] or
            covered not bool [rows.count] on vectors' device."""
        count, vectors, covered = self.rows.count, self.vectors, self.covered
        if (
            vectors.dtype != torch.float32
            or vectors.dim() != 2
            or vectors.shape[0] != count
        ):
            raise ValueError(
                f"target vectors are {vectors.dtype} {tuple(vectors.shape)}, want "
                f"float32 [{count}, t]"
            )
        if (
            covered.dtype != torch.bool
            or tuple(covered.shape) != (count,)
            or covered.device != vectors.device
        ):
            raise ValueError(f"covered must be bool [{count}] on {vectors.device}")

    @property
    def device(self) -> torch.device:
        """vectors' device. Inputs: none. Output: torch.device.
        Side effects: none. Exceptions: none."""
        return self.vectors.device

    def moved_to(self, device: torch.device) -> "TargetTable":
        """The same table on device. Inputs: device. Output: TargetTable.
        Side effects: copies the tensors. Exceptions: none.

        Example:
            >>> table.moved_to(torch.device("cuda")).device.type
            'cuda'
        """
        return dataclasses.replace(
            self, vectors=self.vectors.to(device), covered=self.covered.to(device)
        )


# One game's TRAIN and TEST tables
TargetTables = Mapping[Split, TargetTable]


def build_target_table(teacher: Teacher, rows: CardRows, split: Split) -> TargetTable:
    """split's teacher vectors, scattered into card rows and normalized.

    Inputs: teacher (split's teacher of rows.game), rows, split.
    Output: TargetTable on the CPU.
    Side effects: none.
    Exceptions: ValueError as teacher_placement_of.

    Example:
        >>> table = build_target_table(teachers[Split.TRAIN], rows, Split.TRAIN)
        >>> table.vectors.shape
        torch.Size([28411, 128])
    """
    # Each teacher row's card row, and which card rows are covered
    placement = teacher_placement_of(teacher, rows)

    # Scatter the unit vectors into card rows; zeros elsewhere
    vectors = torch.zeros(
        (rows.count, teacher.table.vectors.shape[1]), dtype=torch.float32
    )
    vectors[torch.from_numpy(placement.card_rows)] = _unit_rows(teacher)
    return TargetTable(rows, split, vectors, torch.from_numpy(placement.covered))


def _unit_rows(teacher: Teacher) -> torch.Tensor:
    """Private helper - single consumer is build_target_table.

    Inputs: teacher. Output: float32 [teacher rows, t], each non-zero row
        scaled to unit length, zero rows left zero.
    Side effects: none. Exceptions: none.
    """
    # normalize leaves an all-zero row at zero (its norm is clamped)
    vectors = torch.from_numpy(np.array(teacher.table.vectors, dtype=np.float32))
    return torch.nn.functional.normalize(vectors, dim=1)
