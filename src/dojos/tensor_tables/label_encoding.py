"""Label column encoders (Strategy): Arrow columns -> EncodedLabels, one
per LabelColumn variant (columns.py), chosen by label_encoding_of. A
label decides which rows become examples: it drops a row it cannot read
(a null, an unmatched class under DROP, too few options) and fans a list
of picks out into one example each. Each encoder also fits its label's
TRAIN statistics (statistics).
"""

from typing import Mapping, NamedTuple, Protocol

import numpy as np
import pyarrow as pa

from src.dojos.tensor_tables.card_row_index import UNKNOWN_ROW
from src.dojos.tensor_tables.column_encoding import (
    EncodingContext,
    float_values_of,
    list_parts_of,
    string_values_of,
    uuid_bytes_of,
)
from src.dojos.tensor_tables.columns import (
    BucketedClassLabel,
    ClassLabel,
    DistributionLabel,
    FloatLabel,
    LabelColumn,
    MaskedVectorLabel,
    MultiHotLabel,
    PickIndexLabel,
    Unmatched,
)
from src.dojos.tensor_tables.input_tables import (
    CardListInputTable,
    ExampleLabels,
    InputTable,
    entries_of_lists,
)
from src.dojos.tensor_tables.split_tables import LabelStatistics

# A pick's values before the options' policy: the skip marker
SKIP_INDEX = -1

# Above every option place: "no match yet" while taking the minimum
_NO_PLACE = np.iinfo(np.int64).max


class EncodedLabels(NamedTuple):
    """One batch's labels.

    source_rows: int64 [m], the batch row each example comes from (rows
        the label dropped are absent; a fanned-out pick list repeats its
        row).
    labels: one per example; a pick's values index the row's raw
        options (SKIP_INDEX for a skip) until the options' policy moves
        them.
    candidates: the examples the batch could have made (its rows; with
        a many pick list, its picks), so candidates - len(source_rows)
        is what the label dropped.
    """

    source_rows: np.ndarray
    labels: ExampleLabels
    candidates: int


class LabelEncoding(Protocol):
    """Strategy: one label's column(s) -> EncodedLabels, and its TRAIN
    statistics."""

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """batch's labels; rows the label cannot read are dropped.

        Inputs: batch (one game's rows); inputs (the batch's encoded
            inputs by name, one per row: PickIndexLabel reads its
            options); context.
        Output: EncodedLabels. Side effects: none.
        Exceptions: ValueError for a column of a type the encoder cannot
            read.

        Example:
            >>> FloatEncoding(FloatLabel("win_rate")).encoded(batch, {}, context).source_rows
            array([0, 2])
        """
        ...

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """labels' statistics (labels are TRAIN's).

        Inputs: labels. Output: LabelStatistics. Side effects: none.
        Exceptions: none.

        Example:
            >>> FloatEncoding(FloatLabel("x")).statistics(train.labels).mean
            0.54
        """
        ...


class FloatEncoding:
    """Satisfies LabelEncoding for a FloatLabel: a null or non-finite
    value drops the row."""

    def __init__(self, label: FloatLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values float32 [n].

        Example:
            >>> encoding.encoded(batch, {}, context).labels.values
            array([0.55, 0.61], dtype=float32)
        """
        values = float_values_of(batch.column(self._label.column))
        rows = np.flatnonzero(np.isfinite(values))
        return _kept(rows, values[rows].astype(np.float32), batch.num_rows)

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: mean and population std (None with no
        examples)."""
        values = labels.values.astype(np.float64)
        if len(values) == 0:
            return LabelStatistics(0, None, None, None)
        return LabelStatistics(
            len(values), float(values.mean()), float(values.std()), None
        )


class ClassEncoding:
    """Satisfies LabelEncoding for a ClassLabel: values matched as
    strings; unmatched drops the row or folds."""

    def __init__(self, label: ClassLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values int64 class indices.

        Example:
            >>> encoding.encoded(batch, {}, context).labels.values
            array([0, 1])
        """
        label = self._label
        classes = class_indices_of(
            batch.column(label.column), label.values, label.unmatched, label.fold_into
        )
        rows = np.flatnonzero(classes >= 0)
        return _kept(rows, classes[rows], batch.num_rows)

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: per class counts."""
        return _class_count_statistics(labels, len(self._label.values))


class BucketedClassEncoding:
    """Satisfies LabelEncoding for a BucketedClassLabel."""

    def __init__(self, label: BucketedClassLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values int64 bucket indices; a null, NaN or
        value below the first edge drops the row.

        Example:
            >>> encoding.encoded(batch, {}, context).labels.values
            array([0, 2])
        """
        values = float_values_of(batch.column(self._label.column))
        buckets = (
            np.searchsorted(np.asarray(self._label.edges), values, side="right") - 1
        )
        rows = np.flatnonzero(np.isfinite(values) & (buckets >= 0))
        return _kept(rows, buckets[rows].astype(np.int64), batch.num_rows)

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: per bucket counts."""
        return _class_count_statistics(labels, len(self._label.names))


class MultiHotEncoding:
    """Satisfies LabelEncoding for a MultiHotLabel: values outside the
    declared ones are ignored; a null list is all zeros."""

    def __init__(self, label: MultiHotLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values float32 [n, V] of 0 and 1.

        Example:
            >>> encoding.encoded(batch, {}, context).labels.values[0]
            array([1., 0., 1.], dtype=float32)
        """
        offsets, values = list_parts_of(batch.column(self._label.column))
        classes = class_indices_of(values, self._label.values, Unmatched.DROP, None)
        result = np.zeros((batch.num_rows, len(self._label.values)), dtype=np.float32)
        owners = entries_of_lists(offsets)
        matched = classes >= 0
        result[owners[matched], classes[matched]] = 1.0
        return _kept(np.arange(batch.num_rows, dtype=np.int64), result, batch.num_rows)

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: per value counts."""
        return _summed_statistics(labels)


class DistributionEncoding:
    """Satisfies LabelEncoding for a DistributionLabel: unmatched entries
    dropped or folded, rows renormalized; a row with no mass left is
    dropped."""

    def __init__(self, label: DistributionLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values float32 [n, V], rows summing to 1.

        Exceptions: ValueError for probability lists that do not
            parallel the class lists.

        Example:
            >>> encoding.encoded(batch, {}, context).labels.values.sum(axis=1)
            array([1., 1.], dtype=float32)
        """
        label = self._label
        offsets, classes_values = list_parts_of(batch.column(label.classes_column))
        weight_offsets, weights = list_parts_of(
            batch.column(label.probabilities_column)
        )
        if not np.array_equal(offsets, weight_offsets):
            raise ValueError(
                f"{label.probabilities_column!r} does not parallel {label.classes_column!r}"
            )

        # Each matched (or folded) entry's mass into its row's class
        classes = class_indices_of(
            classes_values, label.values, label.unmatched, label.fold_into
        )
        mass = np.nan_to_num(float_values_of(weights), nan=0.0)
        usable = (classes >= 0) & (mass > 0)
        result = np.zeros((batch.num_rows, len(label.values)), dtype=np.float64)
        np.add.at(
            result, (entries_of_lists(offsets)[usable], classes[usable]), mass[usable]
        )

        # Renormalize the rows with mass
        totals = result.sum(axis=1)
        rows = np.flatnonzero(totals > 0)
        return _kept(
            rows, (result[rows] / totals[rows, None]).astype(np.float32), batch.num_rows
        )

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: summed distributions."""
        return _summed_statistics(labels)


class MaskedVectorEncoding:
    """Satisfies LabelEncoding for a MaskedVectorLabel."""

    def __init__(self, label: MaskedVectorLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values float32 [n, size], mask bool [n, size]
        (a bucket in range with at least min_sample_count samples and a
        finite value); a row with no observed bucket is dropped.

        Exceptions: ValueError for count or value lists that do not
            parallel the bucket lists.

        Example:
            >>> encoding.encoded(batch, {}, context).labels.mask.sum(axis=1)
            array([12,  9])
        """
        label = self._label
        offsets, value_entries = list_parts_of(batch.column(label.values_column))
        others = [label.counts_column]
        if label.buckets_column is not None:
            others.append(label.buckets_column)
        for other in others:
            other_offsets, _ = list_parts_of(batch.column(other))
            if not np.array_equal(offsets, other_offsets):
                raise ValueError(f"{other!r} does not parallel {label.values_column!r}")
        bucket_values = _bucket_indices(batch, label, offsets)
        counts = np.nan_to_num(
            float_values_of(list_parts_of(batch.column(label.counts_column))[1])
        )
        values = float_values_of(value_entries)

        # The observed entries, scattered into each row's vector
        observed = (
            (bucket_values >= 0)
            & (bucket_values < label.size)
            & (counts >= label.min_sample_count)
            & np.isfinite(values)
        )
        owners = entries_of_lists(offsets)[observed]
        vectors = np.zeros((batch.num_rows, label.size), dtype=np.float32)
        mask = np.zeros((batch.num_rows, label.size), dtype=bool)
        vectors[owners, bucket_values[observed]] = values[observed]
        mask[owners, bucket_values[observed]] = True
        rows = np.flatnonzero(mask.any(axis=1))
        return EncodedLabels(
            rows, ExampleLabels(vectors[rows], mask[rows]), batch.num_rows
        )

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: observed examples per bucket."""
        assert labels.mask is not None
        weights = tuple(float(total) for total in labels.mask.sum(axis=0))
        return LabelStatistics(len(labels.values), None, None, weights)


class PickIndexEncoding:
    """Satisfies LabelEncoding for a PickIndexLabel."""

    def __init__(self, label: PickIndexLabel) -> None:
        """Inputs: label. Output: none. Side effects: none.
        Exceptions: none."""
        self._label = label

    def encoded(
        self,
        batch: pa.RecordBatch,
        inputs: Mapping[str, InputTable],
        context: EncodingContext,
    ) -> EncodedLabels:
        """See LabelEncoding: values int64, the picked card's first
        position among the row's raw options, SKIP_INDEX for a skip (a
        null pick with can_skip). Dropped: fewer than min_options
        options, an unknown pick, a pick not among the options, a null
        pick without can_skip. With many, each pick of a list is its own
        example (a null or empty list one skip, with can_skip).

        Exceptions: ValueError if the options input is not a card list.

        Example:
            >>> encoding.encoded(batch, inputs, context).labels.values
            array([ 3, -1,  0])
        """
        options = inputs[self._label.options]
        if not isinstance(options, CardListInputTable):
            raise ValueError(
                f"pick options {self._label.options!r} must be a card list"
            )

        # Each example's row and picked card (a null pick: UNKNOWN_ROW)
        rows, picks, nulls = self._picks(batch, context)

        # Its position among the row's options; skips; then the drops
        positions = _first_positions(options, rows, picks)
        skips = nulls & self._label.can_skip
        values = np.where(skips, SKIP_INDEX, positions)
        enough = options.lengths()[rows] >= self._label.min_options
        kept = np.flatnonzero(enough & ((positions >= 0) | skips))
        return _kept(rows[kept], values[kept].astype(np.int64), len(rows))

    def statistics(self, labels: ExampleLabels) -> LabelStatistics:
        """See LabelEncoding: the count only (the readout's baseline reads
        each example's option count)."""
        return LabelStatistics(len(labels.values), None, None, None)

    def _picks(
        self, batch: pa.RecordBatch, context: EncodingContext
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each pick's batch row, card row and whether it is null (many:
        one per list element; a null or empty list one null pick).

        Private helper - single caller is encoded.
        Inputs: batch, context. Output: (rows int64, picks int32, nulls
            bool). Side effects: none. Exceptions: as uuid_bytes_of.
        """
        column = batch.column(self._label.pick_column)
        if not self._label.many:
            uuids = uuid_bytes_of(column)
            nulls = np.asarray(
                column.is_null().to_numpy(zero_copy_only=False), dtype=bool
            )
            picks = context.card_rows.rows_of(context.game, uuids)
            return np.arange(batch.num_rows, dtype=np.int64), picks, nulls

        # A list of picks: one per element, an empty list one null pick
        offsets, values = list_parts_of(column)
        lengths = np.diff(offsets)
        element_rows = entries_of_lists(offsets)
        element_picks = context.card_rows.rows_of(context.game, uuid_bytes_of(values))
        empty_rows = np.flatnonzero(lengths == 0)
        rows = np.concatenate([element_rows, empty_rows])
        picks = np.concatenate(
            [element_picks, np.full(len(empty_rows), UNKNOWN_ROW, dtype=np.int32)]
        )
        nulls = np.concatenate(
            [np.zeros(len(element_rows), bool), np.ones(len(empty_rows), bool)]
        )
        order = np.argsort(rows, kind="stable")
        return rows[order], picks[order], nulls[order]


def label_encoding_of(label: LabelColumn) -> LabelEncoding:
    """label's encoder (the one place the label variant is matched).

    Inputs: label. Output: LabelEncoding. Side effects: none.
    Exceptions: none.

    Example:
        >>> label_encoding_of(FloatLabel("win_rate"))
        <FloatEncoding ...>
    """
    match label:
        case FloatLabel():
            return FloatEncoding(label)
        case ClassLabel():
            return ClassEncoding(label)
        case BucketedClassLabel():
            return BucketedClassEncoding(label)
        case MultiHotLabel():
            return MultiHotEncoding(label)
        case DistributionLabel():
            return DistributionEncoding(label)
        case MaskedVectorLabel():
            return MaskedVectorEncoding(label)
        case PickIndexLabel():
            return PickIndexEncoding(label)


def class_indices_of(
    array: pa.Array | pa.ChunkedArray,
    values: tuple[str, ...],
    unmatched: Unmatched,
    fold_into: str | None,
) -> np.ndarray:
    """Each value's index in values (compared as strings), the fold
    class's index for an unmatched one under FOLD, -1 under DROP or for a
    null.

    Inputs: array, values, unmatched, fold_into.
    Output: int64 [n]. Side effects: none.
    Exceptions: ValueError for a column that cannot be read as text.

    Example:
        >>> class_indices_of(pa.array(["rare", "x"]), ("common", "rare"), Unmatched.DROP, None)
        array([ 1, -1])
    """
    text = string_values_of(array)
    lookup = {value: index for index, value in enumerate(values)}
    unmatched_index = -1
    if unmatched is Unmatched.FOLD and fold_into is not None:
        unmatched_index = lookup[fold_into]
    return np.fromiter(
        (-1 if value is None else lookup.get(value, unmatched_index) for value in text),
        dtype=np.int64,
        count=len(text),
    )


def _first_positions(
    options: CardListInputTable, rows: np.ndarray, picks: np.ndarray
) -> np.ndarray:
    """Each pick's first position among its row's options, -1 if absent
    (or the pick unknown).

    Private helper - single caller is PickIndexEncoding.encoded.
    Inputs: options (one list per batch row), rows (int64 [m]), picks
        (int32 [m]). Output: int64 [m]. Side effects: none.
        Exceptions: none.
    """
    gathered = options.gathered(rows)
    owners = gathered.list_of_entries()
    matches = (gathered.card_rows == picks[owners]) & (picks[owners] != UNKNOWN_ROW)

    # The smallest matching place per pick; none left at the sentinel
    places = np.arange(len(owners), dtype=np.int64) - gathered.offsets[owners]
    result = np.full(len(rows), _NO_PLACE, dtype=np.int64)
    np.minimum.at(result, owners[matches], places[matches])
    result[result == _NO_PLACE] = -1
    return result


def _kept(rows: np.ndarray, values: np.ndarray, candidates: int) -> EncodedLabels:
    """EncodedLabels of rows and their values (no mask).

    Private helper - callers are the encoders.
    Inputs: rows, values, candidates. Output: EncodedLabels.
    Side effects: none. Exceptions: none.
    """
    return EncodedLabels(rows.astype(np.int64), ExampleLabels(values, None), candidates)


def _class_count_statistics(labels: ExampleLabels, classes: int) -> LabelStatistics:
    """Per class counts of int class labels.

    Private helper - callers are the class encoders.
    Inputs: labels, classes. Output: LabelStatistics. Side effects: none.
    Exceptions: none.
    """
    counts = np.bincount(labels.values.astype(np.int64), minlength=classes)
    return LabelStatistics(
        len(labels.values), None, None, tuple(float(count) for count in counts)
    )


def _summed_statistics(labels: ExampleLabels) -> LabelStatistics:
    """Per dimension sums of vector labels.

    Private helper - callers are the vector encoders.
    Inputs: labels. Output: LabelStatistics. Side effects: none.
    Exceptions: none.
    """
    sums = labels.values.sum(axis=0, dtype=np.float64)
    return LabelStatistics(
        len(labels.values), None, None, tuple(float(s) for s in sums)
    )


def _bucket_indices(
    batch: pa.RecordBatch, label: MaskedVectorLabel, offsets: np.ndarray
) -> np.ndarray:
    """Each list entry's bucket: its buckets_column value (null: -1, out of
    range), or its position in its list when there is no such column.

    Private helper - single caller is MaskedVectorEncoding.encoded.
    Inputs: batch, label, offsets (the value lists' CSR offsets).
    Output: int64 [entries]. Side effects: none. Exceptions: none.
    """
    if label.buckets_column is None:
        owners = entries_of_lists(offsets)
        return np.arange(len(owners), dtype=np.int64) - offsets[owners].astype(np.int64)
    buckets = list_parts_of(batch.column(label.buckets_column))[1]
    return np.nan_to_num(float_values_of(buckets), nan=-1.0).astype(np.int64)
