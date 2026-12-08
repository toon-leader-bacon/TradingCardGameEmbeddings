"""SplitTensors: a dojo's own per-split tables, one NamedTuple of tensors
per split, moved between tiers by DojoPart (DojoPart.splits:
TRAIN_TABLES moves TRAIN's tables, SCORING_TABLES VALIDATION's and
TEST's together).

Shared by every contrastive positive source (SplitIds, the deck and
self-pair sources' one id table; the teacher neighbour lists) and the
metric dojos' labels, so all of them size and move their tables the
same way. The host copies stay for life,
pinned when the device is a GPU. A field that is None (a table a source
does not keep, such as targets without teacher-KL) stays None.
"""

from typing import Generic, Mapping, NamedTuple, TypeVar

import numpy as np
import torch

from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.schema.splits import Split
from src.utils.device_copy import pinned_host_tensor

# A NamedTuple whose fields are torch Tensors (or None). typing cannot
# bound a TypeVar by NamedTuple, so the bound is tuple and _moved
# rebuilds the tuple through its class's _make
TensorsT = TypeVar("TensorsT", bound=tuple)


class _Ids(NamedTuple):
    """SplitIds' one field."""

    ids: torch.Tensor


class SplitTensors(Generic[TensorsT]):
    """One TensorsT per split (host and current tier). Not frozen:
    move_to replaces the current tuples."""

    def __init__(self, host: Mapping[Split, TensorsT], device: torch.device) -> None:
        """Inputs: host (every Split -> a TensorsT of CPU tensors, pinned
            when device is a GPU: pinned_host_tensor's), device (where
            DEVICE is).
        Output: none. Side effects: none; every split starts PINNED.
        Exceptions: ValueError if a split is missing, a field is neither
            a CPU tensor nor None, or the splits' tuples differ in type.

        Example:
            >>> SplitTensors({split: lists_of(split) for split in Split}, device)
        """
        _require_split_tuples(host)
        self._device = device
        self._pinned = dict(host)
        self._current = dict(host)
        self._tiers = {split: StageTier.PINNED for split in Split}

    def of(self, split: Split) -> TensorsT:
        """split's tables on their part's current tier.

        Inputs: split. Output: TensorsT. Side effects: none.
        Exceptions: none.

        Example:
            >>> tensors.of(Split.TRAIN).anchors.device
            device(type='cuda', index=0)
        """
        return self._current[split]

    def host(self, split: Split) -> TensorsT:
        """split's host tables (for host-side sizes and build-time work).

        Inputs: split. Output: TensorsT (CPU). Side effects: none.
        Exceptions: none.

        Example:
            >>> tensors.host(Split.TRAIN).anchors.shape
            torch.Size([7800])
        """
        return self._pinned[split]

    def part_bytes(self, part: DojoPart) -> int:
        """The bytes of part's tables (0 for HEAD), from shapes.

        Inputs: part. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> tensors.part_bytes(DojoPart.TRAIN_TABLES)
            385704
        """
        return sum(_tuple_bytes(self._pinned[split]) for split in part.splits)

    def footprint(self) -> ResidentFootprint:
        """The tables' sizes as a headless dojo's footprint.

        Inputs: none. Output: ResidentFootprint (head_parameters 0).
        Side effects: none. Exceptions: none.

        Example:
            >>> tensors.footprint().head_parameters
            0
        """
        return ResidentFootprint(
            self.part_bytes(DojoPart.TRAIN_TABLES),
            self.part_bytes(DojoPart.SCORING_TABLES),
            0,
        )

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """Put parts' tables on tier (HEAD has none); idempotent. DEVICE
        copies every field from the pinned host tensors (non-blocking);
        PINNED drops the device copies.

        Inputs: tier, parts. Output: none.
        Side effects: replaces current tuples.
        Exceptions: torch.OutOfMemoryError.

        Example:
            >>> tensors.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        for part in parts:
            for split in part.splits:
                if self._tiers[split] is tier:
                    continue
                pinned = self._pinned[split]
                if tier is StageTier.DEVICE:
                    self._current[split] = _moved(pinned, self._device)
                else:
                    self._current[split] = pinned
                self._tiers[split] = tier


class SplitIds:
    """One int64 id table per split (usable deck ids, anchor card rows):
    SplitTensors of one field, with a uniform draw."""

    def __init__(self, host: Mapping[Split, np.ndarray], device: torch.device) -> None:
        """Inputs: host (every Split -> int64 [n_split]), device.
        Output: none. Side effects: copies the arrays into host tensors
            (pinned_host_tensor).
        Exceptions: ValueError if a split is missing or an array is not
            1-d int64.

        Example:
            >>> SplitIds({split: ids_of(split) for split in Split}, device)
        """
        _require_id_tables(host)
        self._tensors = SplitTensors(
            {split: _Ids(pinned_host_tensor(host[split], device)) for split in Split},
            device,
        )

    def of(self, split: Split) -> torch.Tensor:
        """split's table on its part's current tier.

        Inputs: split. Output: int64 Tensor [n_split].
        Side effects: none. Exceptions: none.

        Example:
            >>> ids.of(Split.TRAIN).device
            device(type='cuda', index=0)
        """
        return self._tensors.of(split).ids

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
        table = self.of(split)
        return table[drawn_positions(len(table), count, generator, table.device)]

    def count(self, split: Split) -> int:
        """split's table length (tensor metadata, no device read).
        Inputs: split. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ids.count(Split.VALIDATION)
            812
        """
        return int(self._tensors.host(split).ids.shape[0])

    def footprint(self) -> ResidentFootprint:
        """See SplitTensors.footprint.

        Example:
            >>> ids.footprint().scoring_table_bytes
            24
        """
        return self._tensors.footprint()

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """See SplitTensors.move_to.

        Example:
            >>> ids.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._tensors.move_to(tier, parts)


def drawn_positions(
    length: int, count: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """count positions in [0, length), uniformly with replacement, on
    device: what every source's example draw indexes its table with.

    Inputs: length (>= 1: the caller's check), count (>= 1), generator
        (on device), device.
    Output: int64 Tensor [count]. Side effects: advances generator.
    Exceptions: none (length 0 fails inside torch).

    Example:
        >>> drawn_positions(812, 512, draws.device, device).shape
        torch.Size([512])
    """
    return torch.randint(length, (count,), generator=generator, device=device)


def _require_split_tuples(host: Mapping[Split, tuple]) -> None:
    """Raise unless every split has a tuple of one type whose fields are
    CPU tensors or None.

    Private helper - single caller is SplitTensors.__init__.
    Inputs: host. Output: none. Side effects: none.
    Exceptions: ValueError naming the split or field.
    """
    types = {type(host[split]) for split in Split if split in host}
    missing = [split.value for split in Split if split not in host]
    if missing:
        raise ValueError(f"split tables are missing {missing}")
    if len(types) != 1:
        raise ValueError(f"the splits' tables differ in type: {types}")
    for split in Split:
        for position, value in enumerate(host[split]):
            if value is None:
                continue
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                raise ValueError(
                    f"split {split.value}, field {position}: need a CPU tensor or "
                    f"None, got {type(value).__name__}"
                )


def _require_id_tables(host: Mapping[Split, np.ndarray]) -> None:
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


def _tuple_bytes(tensors: tuple) -> int:
    """The bytes of a tuple's tensor fields (None counts 0), from shapes.

    Private helper - single caller is SplitTensors.part_bytes.
    Inputs: tensors. Output: int. Side effects: none. Exceptions: none.
    """
    return sum(
        value.numel() * value.element_size() for value in tensors if value is not None
    )


def _moved(tensors: TensorsT, device: torch.device) -> TensorsT:
    """The same tuple with every tensor field copied to device
    (non-blocking), None fields kept.

    Private helper - single caller is SplitTensors.move_to.
    Inputs: tensors (a NamedTuple), device. Output: TensorsT.
    Side effects: host-to-device copies.
    Exceptions: torch.OutOfMemoryError.
    """
    fields = [
        None if value is None else value.to(device, non_blocking=True)
        for value in tensors
    ]
    # TensorsT is a NamedTuple (see TensorsT): _make rebuilds its class
    result: TensorsT = type(tensors)._make(fields)  # type: ignore[attr-defined]
    return result
