"""Table slicers (Strategy): one split's tables cut to some of their
examples, for SplitTensors' TRAIN slices.

RowSlicer gathers named per-example fields by id along their first
dimension and keeps every other field (per-card tables) whole; a CSR
table (teacher neighbour lists) brings its own slicer.
"""

from typing import Protocol, TypeVar

import torch

# A NamedTuple whose fields are torch Tensors (or None). typing cannot
# bound a TypeVar by NamedTuple, so the bound is tuple and the
# slicers and split_tensors rebuild the tuple through its class's _make
TensorsT = TypeVar("TensorsT", bound=tuple)


class TableSlicer(Protocol[TensorsT]):
    """Strategy: one split's tables cut to some of their examples."""

    def require_shaped(self, tensors: TensorsT) -> None:
        """Raise unless tensors have the fields and shapes this slicer
        cuts (checked once per split, at SplitTensors construction).

        Inputs: tensors. Output: none. Side effects: none.
        Exceptions: ValueError naming the field.

        Example:
            >>> RowSlicer(frozenset({"ids"})).require_shaped(tables)
        """
        ...

    def example_count(self, tensors: TensorsT) -> int:
        """How many examples tensors hold (shape metadata).

        Inputs: tensors (require_shaped's). Output: int.
        Side effects: none. Exceptions: none once require_shaped passed.

        Example:
            >>> RowSlicer(frozenset({"ids"})).example_count(tables)
            7800
        """
        ...

    def sliced(self, tensors: TensorsT, ids: torch.Tensor) -> TensorsT:
        """tensors holding only the examples ids (in ids order), per-card
        fields whole (the same tensors, not copies).

        Inputs: tensors (host), ids (int64 CPU, distinct, in range).
        Output: TensorsT (host; gathered fields are new, pageable).
        Side effects: none. Exceptions: none.

        Example:
            >>> RowSlicer(frozenset({"ids"})).sliced(tables, torch.tensor([4, 1])).ids
            tensor([31, 7])
        """
        ...

    def sliced_bytes(self, tensors: TensorsT, ids: torch.Tensor) -> int:
        """The bytes sliced(tensors, ids) would hold, from shapes (no copy).

        Inputs: as sliced. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> RowSlicer(frozenset({"ids"})).sliced_bytes(tables, torch.tensor([4, 1]))
            16
        """
        ...


class RowSlicer:
    """Satisfies TableSlicer: per_example fields gathered by id along
    their first dimension; every other field whole."""

    def __init__(self, per_example: frozenset[str]) -> None:
        """Inputs: per_example (field names, one row per example; at
            least one; checked against the tables by require_shaped).
        Output: none. Side effects: none.
        Exceptions: ValueError for no field.

        Example:
            >>> RowSlicer(frozenset({"values", "mask"}))
        """
        if not per_example:
            raise ValueError("a row slicer needs a per-example field")
        self._per_example = per_example

    def require_shaped(self, tensors: TensorsT) -> None:
        """See TableSlicer: every per-example name is a field of tensors,
        at least one is a tensor, and those that are share their row count.

        Example:
            >>> RowSlicer(frozenset({"decks"})).require_shaped(tables)
        """
        names = tensors._fields  # type: ignore[attr-defined]  # a NamedTuple
        unknown = sorted(self._per_example - set(names))
        if unknown:
            raise ValueError(f"{type(tensors).__name__} has no fields {unknown}")
        rows = {
            name: int(value.shape[0])
            for name, value in zip(names, tensors)
            if name in self._per_example and value is not None
        }
        if not rows:
            raise ValueError(
                f"every per-example field of {type(tensors).__name__} is None"
            )
        if len(set(rows.values())) > 1:
            raise ValueError(f"per-example fields differ in rows: {rows}")

    def example_count(self, tensors: TensorsT) -> int:
        """See TableSlicer: the rows of the first per-example field (in
        field order) that is a tensor.

        Example:
            >>> RowSlicer(frozenset({"ids"})).example_count(tables)
            7800
        """
        for name, value in zip(tensors._fields, tensors):  # type: ignore[attr-defined]
            if name in self._per_example and value is not None:
                return int(value.shape[0])
        raise ValueError(
            "no per-example field is a tensor"
        )  # require_shaped refuses this

    def sliced(self, tensors: TensorsT, ids: torch.Tensor) -> TensorsT:
        """See TableSlicer.

        Example:
            >>> RowSlicer(frozenset({"ids"})).sliced(tables, torch.tensor([1])).ids
            tensor([7])
        """
        fields = [
            value[ids] if name in self._per_example and value is not None else value
            for name, value in zip(tensors._fields, tensors)  # type: ignore[attr-defined]
        ]
        result: TensorsT = type(tensors)._make(fields)  # type: ignore[attr-defined]
        return result

    def sliced_bytes(self, tensors: TensorsT, ids: torch.Tensor) -> int:
        """See TableSlicer.

        Example:
            >>> RowSlicer(frozenset({"ids"})).sliced_bytes(tables, torch.tensor([1]))
            8
        """
        total = 0
        for name, value in zip(tensors._fields, tensors):  # type: ignore[attr-defined]
            if value is None:
                continue
            if name in self._per_example:
                row_bytes = (
                    value[0:1].numel() * value.element_size() if len(value) else 0
                )
                total += row_bytes * len(ids)
            else:
                total += value.numel() * value.element_size()
        return total
