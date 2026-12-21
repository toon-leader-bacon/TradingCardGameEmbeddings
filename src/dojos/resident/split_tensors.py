"""SplitTensors: a dojo's own per-split tables, one NamedTuple of tensors
per split, moved between tiers by DojoPart (one table part per split:
DojoPart.table_split).

Shared by every contrastive positive source (SplitIds, the deck and
self-pair sources' one id table; the teacher neighbour lists) and the
metric dojos' labels, so all of them size and move their tables the
same way. The host copies stay for life,
pinned when the device is a GPU. A field that is None (a table a source
does not keep, such as targets without teacher-KL) stays None.

Stage 2 slices: any split's tables may be resident as a slice of their
examples: an ExampleSlice of the split's fixed example order
(example_order.py). The tables' TableSlicer (table_slicers.py) gathers
the slice's ids from the pinned host tables. Draws index the resident
table, so they come from the slice alone; resident_rows maps example
ids to rows of the resident table.
"""

from typing import Generic, Mapping, NamedTuple

import numpy as np
import torch

from src.dojos.resident.example_order import example_order, slice_ids
from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import (
    NO_SLICES,
    DojoPart,
    ExampleSlice,
    PartSlices,
    StageTier,
)
from src.dojos.resident.table_slicers import RowSlicer, TableSlicer, TensorsT
from src.schema.splits import Split
from src.utils.device_copy import pinned_host_tensor


class _Ids(NamedTuple):
    """SplitIds' one field."""

    ids: torch.Tensor


class _ResidentSlice(NamedTuple):
    """A slice on the device and its ids (ascending)."""

    example_slice: ExampleSlice
    ids: np.ndarray


class _Residency(NamedTuple):
    """Where one split's tables are: tier, and the resident slice (on
    DEVICE only; None when whole)."""

    tier: StageTier
    resident: _ResidentSlice | None


_PINNED = _Residency(StageTier.PINNED, None)


class SplitTensors(Generic[TensorsT]):
    """One TensorsT per split (host and current tier). Not frozen:
    move_to replaces the current tuples."""

    def __init__(
        self,
        host: Mapping[Split, TensorsT],
        device: torch.device,
        slicer: TableSlicer[TensorsT],
    ) -> None:
        """Inputs: host (every Split -> a TensorsT of CPU tensors, pinned
            when device is a GPU: pinned_host_tensor's), device (where
            DEVICE is), slicer (how a split's tables cut to examples).
        Output: none. Side effects: none; every split starts PINNED,
            whole.
        Exceptions: ValueError if a split is missing, a field is neither
            a CPU tensor nor None, the splits' tuples differ in type, or
            the slicer refuses a split's tables.

        Example:
            >>> SplitTensors({split: lists_of(split) for split in Split}, device, slicer)
        """
        _require_split_tuples(host)
        for split in Split:
            slicer.require_shaped(host[split])
        self._device = device
        self._pinned = dict(host)
        self._current = dict(host)
        self._slicer = slicer
        self._residency = {split: _PINNED for split in Split}
        # Each split's fixed example order, built on first use
        self._orders: dict[Split, np.ndarray] = {}

    def of(self, split: Split) -> TensorsT:
        """split's tables on their part's current tier (as the resident
        slice when one is).

        Inputs: split. Output: TensorsT. Side effects: none.
        Exceptions: none.

        Example:
            >>> tensors.of(Split.TRAIN).anchors.device
            device(type='cuda', index=0)
        """
        return self._current[split]

    def host(self, split: Split) -> TensorsT:
        """split's host tables, whole (for host-side sizes and build-time
        work).

        Inputs: split. Output: TensorsT (CPU). Side effects: none.
        Exceptions: none.

        Example:
            >>> tensors.host(Split.TRAIN).anchors.shape
            torch.Size([7800])
        """
        return self._pinned[split]

    def example_count(self, split: Split) -> int:
        """split's examples, whole whatever is resident (the slicer's
        count of the host tables): what slice bounds are checked against.

        Inputs: split. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> tensors.example_count(Split.TRAIN)
            7800
        """
        return self._slicer.example_count(self._pinned[split])

    def resident_ids(self, split: Split) -> np.ndarray | None:
        """The example ids split's resident table holds, ascending, when
        it is a slice; None when whole (or not on the device).

        Inputs: split. Output: int64 [slice length] or None.
        Side effects: none. Exceptions: none.

        Example:
            >>> tensors.resident_ids(Split.TRAIN)[:3]
            array([2, 9, 11])
        """
        resident = self._residency[split].resident
        return None if resident is None else resident.ids

    def resident_rows(self, split: Split, ids: np.ndarray) -> np.ndarray:
        """ids' rows in split's resident table: ids themselves when whole,
        their positions in the resident slice otherwise. Valid only while
        that slice stays resident.

        Inputs: split, ids (int64, every one resident).
        Output: int64 [len(ids)]. Side effects: none.
        Exceptions: ValueError for an id outside the resident slice.

        Example:
            >>> tensors.resident_rows(Split.TRAIN, np.array([9, 2]))
            array([1, 0])
        """
        resident = self.resident_ids(split)
        if resident is None:
            return ids.astype(np.int64, copy=False)
        result = np.searchsorted(resident, ids)
        clipped = np.minimum(result, len(resident) - 1)
        if len(ids) and not np.array_equal(resident[clipped], ids):
            raise ValueError(f"some {split.value} ids are outside the resident slice")
        return result.astype(np.int64)

    def part_bytes(self, part: DojoPart) -> int:
        """The bytes of part's tables, whole (0 for HEAD), from shapes.

        Inputs: part. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> tensors.part_bytes(DojoPart.TRAIN_TABLES)
            385704
        """
        split = part.table_split
        return 0 if split is None else _tuple_bytes(self._pinned[split])

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """The bytes part's tables hold as example_slice, from shapes (the
        split's fixed order cached after the first call).

        Inputs: part (a table part), example_slice. Output: int.
        Side effects: caches the split's example order.
        Exceptions: ValueError for HEAD or a slice outside the split's
            examples.

        Example:
            >>> tensors.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        split = _split_of(part)
        ids = self._slice_ids(split, example_slice)
        return self._slicer.sliced_bytes(self._pinned[split], torch.from_numpy(ids))

    def footprint(self) -> ResidentFootprint:
        """The tables' whole sizes as a headless dojo's footprint.

        Inputs: none. Output: ResidentFootprint (head_parameters 0).
        Side effects: none. Exceptions: none.

        Example:
            >>> tensors.footprint().head_parameters
            0
        """
        return ResidentFootprint(
            self.part_bytes(DojoPart.TRAIN_TABLES),
            self.part_bytes(DojoPart.VALIDATION_TABLES),
            self.part_bytes(DojoPart.TEST_TABLES),
            0,
        )

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """Put parts' tables on tier (HEAD has none); idempotent (a split
        already there, as the same slice, stays). DEVICE copies every
        field from the pinned host tensors (non-blocking), a part in
        slices as its slice (its examples gathered by the slicer into
        pinned memory). A table on DEVICE as another slice (or whole) is
        dropped first, then the new one copied, so the device peak is the
        larger of the two, never their sum. A slice of every example
        counts as whole. PINNED drops the device copies.

        Inputs: tier, parts, slices (absent parts: whole).
        Output: none.
        Side effects: replaces current tuples and residency.
        Exceptions: ValueError for a slice outside its split's examples,
            or one the call does not use (tier PINNED, HEAD, or a part not
            in parts); torch.OutOfMemoryError.

        Example:
            >>> tensors.move_to(StageTier.DEVICE, frozenset(DojoPart),
            ...                 {DojoPart.TRAIN_TABLES: ExampleSlice(0, 512)})
        """
        wanted = self._checked_slices(tier, parts, slices)
        for part in parts:
            split = part.table_split
            if split is None:
                continue
            example_slice = wanted.get(split)
            if self._is_resident_as(split, tier, example_slice):
                continue
            # Drop the old copy before the new one lands
            self._current[split] = self._pinned[split]
            self._residency[split] = _PINNED
            if tier is StageTier.DEVICE:
                self._move_in(split, example_slice)

    def _checked_slices(
        self, tier: StageTier, parts: frozenset[DojoPart], slices: PartSlices
    ) -> dict[Split, ExampleSlice]:
        """slices checked for this call, by split; a slice covering every
        example of its split left out (whole).

        Private helper - single caller is move_to.
        Inputs: tier, parts, slices. Output: dict split -> ExampleSlice.
        Side effects: none.
        Exceptions: ValueError for an unused slice or one outside its
            split's examples.
        """
        result: dict[Split, ExampleSlice] = {}
        for part, example_slice in slices.items():
            if tier is not StageTier.DEVICE or part not in parts:
                raise ValueError(
                    f"a {part.value} slice moves only with its part, to the device"
                )
            split = _split_of(part)
            count = self.example_count(split)
            example_slice.require_within(count)
            if example_slice != ExampleSlice(0, count):
                result[split] = example_slice
        return result

    def _is_resident_as(
        self, split: Split, tier: StageTier, example_slice: ExampleSlice | None
    ) -> bool:
        """Whether split is already on tier as example_slice.

        Private helper - single caller is move_to.
        Inputs: split, tier, example_slice. Output: bool.
        Side effects: none. Exceptions: none.
        """
        residency = self._residency[split]
        if residency.tier is not tier:
            return False
        if tier is StageTier.PINNED:
            return True
        current = (
            None if residency.resident is None else residency.resident.example_slice
        )
        return current == example_slice

    def _move_in(self, split: Split, example_slice: ExampleSlice | None) -> None:
        """Copy split's tables to the device, as example_slice when given
        (gathered, then pinned so the copy can be non-blocking).

        Private helper - single caller is move_to.
        Inputs: split, example_slice (checked). Output: none.
        Side effects: host gather and pin for a slice; host-to-device
            copies; the split's residency.
        Exceptions: torch.OutOfMemoryError.
        """
        host = self._pinned[split]
        resident = None
        if example_slice is not None:
            ids = self._slice_ids(split, example_slice)
            host = _pinned_tuple(
                self._slicer.sliced(host, torch.from_numpy(ids)), self._device
            )
            resident = _ResidentSlice(example_slice, ids)
        self._current[split] = _moved(host, self._device)
        self._residency[split] = _Residency(StageTier.DEVICE, resident)

    def _slice_ids(self, split: Split, example_slice: ExampleSlice) -> np.ndarray:
        """example_slice's ids in split's cached fixed order, ascending.

        Private helper - consumers are slice_bytes and _move_in.
        Inputs: split, example_slice. Output: int64 [length].
        Side effects: caches split's order on first use.
        Exceptions: ValueError for a slice outside split's examples.
        """
        order = self._orders.get(split)
        if order is None:
            order = example_order(split, self.example_count(split))
            self._orders[split] = order
        return slice_ids(order, example_slice)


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
            RowSlicer(frozenset({"ids"})),
        )

    def of(self, split: Split) -> torch.Tensor:
        """split's table on its part's current tier (the resident slice's
        ids when one is).

        Inputs: split. Output: int64 Tensor [resident length].
        Side effects: none. Exceptions: none.

        Example:
            >>> ids.of(Split.TRAIN).device
            device(type='cuda', index=0)
        """
        return self._tensors.of(split).ids

    def drawn(
        self, split: Split, count: int, generator: torch.Generator
    ) -> torch.Tensor:
        """count of split's resident ids, uniformly with replacement, on the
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

    def resident_ids(self, split: Split) -> np.ndarray | None:
        """See SplitTensors.resident_ids.

        Example:
            >>> ids.resident_ids(Split.TRAIN) is None
            True
        """
        return self._tensors.resident_ids(split)

    def count(self, split: Split) -> int:
        """split's ids, whole (SplitTensors.example_count; no device read).
        Inputs: split. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> ids.count(Split.VALIDATION)
            812
        """
        return self._tensors.example_count(split)

    def footprint(self) -> ResidentFootprint:
        """See SplitTensors.footprint.

        Example:
            >>> ids.footprint().validation_table_bytes
            24
        """
        return self._tensors.footprint()

    def slice_bytes(self, part: DojoPart, example_slice: ExampleSlice) -> int:
        """See SplitTensors.slice_bytes.

        Example:
            >>> ids.slice_bytes(DojoPart.TRAIN_TABLES, ExampleSlice(0, 1000))
            8000
        """
        return self._tensors.slice_bytes(part, example_slice)

    def move_to(
        self,
        tier: StageTier,
        parts: frozenset[DojoPart],
        slices: PartSlices = NO_SLICES,
    ) -> None:
        """See SplitTensors.move_to.

        Example:
            >>> ids.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._tensors.move_to(tier, parts, slices)


def _split_of(part: DojoPart) -> Split:
    """part's split; HEAD is refused (it has no tables to slice).

    Private helper - consumers are SplitTensors.slice_bytes and
    _checked_slices.
    Inputs: part. Output: Split. Side effects: none.
    Exceptions: ValueError for HEAD.
    """
    split = part.table_split
    if split is None:
        raise ValueError(f"{part.value} has no tables to slice")
    return split


def _pinned_tuple(tensors: TensorsT, device: torch.device) -> TensorsT:
    """tensors with every field pinned when device is a GPU (a gathered
    slice is pageable; pinning lets its device copy be non-blocking).

    Private helper - single caller is SplitTensors._move_in.
    Inputs: tensors (host), device. Output: TensorsT. Side effects:
        copies into pinned memory on a GPU. Exceptions: none.
    """
    if device.type == "cpu":
        return tensors
    fields = [
        value if value is None or value.is_pinned() else value.pin_memory()
        for value in tensors
    ]
    result: TensorsT = type(tensors)._make(fields)  # type: ignore[attr-defined]
    return result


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

    Private helper - single caller is SplitTensors._move_in.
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
