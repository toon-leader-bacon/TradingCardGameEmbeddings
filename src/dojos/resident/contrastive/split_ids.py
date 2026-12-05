"""SplitIds: a positive source's own per-split int64 tables (usable deck
ids, anchor card rows), moved between tiers by DojoPart (DojoPart.splits:
TRAIN_TABLES moves TRAIN's table, SCORING_TABLES VALIDATION's and
TEST's together).

Shared by the deck and self-pair sources so both size and move their
tables the same way. The host copies stay for life, pinned when the
device is a GPU.
"""

from typing import Mapping

import numpy as np
import torch

from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.schema.splits import Split
from src.utils.device_copy import pinned_host_tensor


class SplitIds:
    """One int64 table per split (host and current tier). Not frozen:
    move_to replaces the current tensors."""

    def __init__(self, host: Mapping[Split, np.ndarray], device: torch.device) -> None:
        """Inputs: host (every Split -> int64 [n_split]), device (where
            DEVICE is).
        Output: none. Side effects: copies the arrays into host tensors
            (pinned_host_tensor); every split starts PINNED.
        Exceptions: ValueError if a split is missing or an array is not
            1-d int64.

        Example:
            >>> SplitIds({split: ids_of(split) for split in Split}, device)
        """
        _require_split_tables(host)
        self._device = device
        self._pinned = {
            split: pinned_host_tensor(host[split], device) for split in Split
        }
        self._current = dict(self._pinned)
        self._tiers = {split: StageTier.PINNED for split in Split}

    def of(self, split: Split) -> torch.Tensor:
        """split's table on its part's current tier.

        Inputs: split. Output: int64 Tensor [n_split].
        Side effects: none. Exceptions: none.

        Example:
            >>> ids.of(Split.TRAIN).device
            device(type='cuda', index=0)
        """
        return self._current[split]

    def drawn(
        self, split: Split, count: int, generator: torch.Generator
    ) -> torch.Tensor:
        """count of split's ids, uniformly with replacement, on the
        table's current tier.

        Inputs: split (its table not empty: the caller's check), count
            (>= 1), generator (on the table's device).
        Output: int64 Tensor [count]. Side effects: advances generator.
        Exceptions: none (an empty table fails inside torch).

        Example:
            >>> ids.drawn(Split.TRAIN, 512, draws.device).shape
            torch.Size([512])
        """
        table = self._current[split]
        picks = torch.randint(
            len(table), (count,), generator=generator, device=table.device
        )
        return table[picks]

    def footprint(self) -> ResidentFootprint:
        """The tables' sizes as a headless dojo's footprint.

        Inputs: none. Output: ResidentFootprint (head_parameters 0).
        Side effects: none. Exceptions: none.

        Example:
            >>> ids.footprint().scoring_table_bytes
            24
        """
        return ResidentFootprint(
            self.part_bytes(DojoPart.TRAIN_TABLES),
            self.part_bytes(DojoPart.SCORING_TABLES),
            0,
        )

    def count(self, split: Split) -> int:
        """split's table length (tensor metadata, no device read).
        Inputs: split. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ids.count(Split.VALIDATION)
            812
        """
        return int(self._pinned[split].shape[0])

    def part_bytes(self, part: DojoPart) -> int:
        """The bytes of part's tables (0 for HEAD), from shapes.

        Inputs: part. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ids.part_bytes(DojoPart.TRAIN_TABLES)
            385704
        """
        return sum(
            self._pinned[split].numel() * self._pinned[split].element_size()
            for split in part.splits
        )

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """Put parts' tables on tier (HEAD has none); idempotent. DEVICE
        copies from the pinned host tensors (non-blocking); PINNED drops
        the device copies.

        Inputs: tier, parts. Output: none.
        Side effects: replaces current tensors.
        Exceptions: torch.OutOfMemoryError.

        Example:
            >>> ids.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        for part in parts:
            for split in part.splits:
                if self._tiers[split] is tier:
                    continue
                pinned = self._pinned[split]
                if tier is StageTier.DEVICE:
                    self._current[split] = pinned.to(self._device, non_blocking=True)
                else:
                    self._current[split] = pinned
                self._tiers[split] = tier


def _require_split_tables(host: Mapping[Split, np.ndarray]) -> None:
    """Raise unless every split has a 1-d int64 array.

    Private helper - single caller is SplitIds.__init__.
    Inputs: host. Output: none. Side effects: none.
    Exceptions: ValueError naming the split.
    """
    for split in Split:
        array = host.get(split)
        if array is None or array.ndim != 1 or array.dtype != np.int64:
            raise ValueError(
                f"split {split.value}: need a 1-d int64 table, got "
                f"{None if array is None else (array.dtype, array.shape)}"
            )
