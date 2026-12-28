"""The packed slot layout's one writer, shared by today's StepBuffers and
the step program's BatchArrays: kept segments' cards and slots written
into fixed-shape host arrays (numpy views), then padding.

lay_out (with its checks) is StepBuffers.fill's body, moved here so both
layouts are written by the same code; PlannedSegment moved with it. The
layout's rules are step_buffers.py's module docstring.
"""

from dataclasses import dataclass

import numpy as np

from src.schema.game_id import game_index_of
from src.utils.step_planning.candidates import CandidateSegment
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_limits import StepLimits


@dataclass(frozen=True, eq=False)
class PlannedSegment:
    """One kept segment after the host stages: what lay_out writes.

    cards: its cards after stage 2 (ids and weights).
    vector_selections: per stage-3 mod of its chain, its vector mod
        table entry and its chosen slots (bool [len(cards.pointers.ids)]).
    """

    cards: HostCardChunks
    vector_selections: tuple[tuple[int, np.ndarray], ...] = ()


@dataclass(frozen=True, eq=False)
class SlotLayout:
    """Writable numpy views of a layout's arrays, with its maxima.

    limits (C and P), max_segments (S), vector_mods (V).
    chunk_ids int32 [P], weights float32 [P], card_offsets int32 [C + 1],
    vector_selections bool [V, P], rows int64 [C], copies float32 [C],
    group_ids int32 [C], absent bool [C], segment_bounds int64 [S + 1],
    segment_games int16 [S], segment_chains int32 [S], segment_count
    int32 [1].
    """

    limits: StepLimits
    max_segments: int
    vector_mods: int
    chunk_ids: np.ndarray
    weights: np.ndarray
    card_offsets: np.ndarray
    vector_selections: np.ndarray
    rows: np.ndarray
    copies: np.ndarray
    group_ids: np.ndarray
    absent: np.ndarray
    segment_bounds: np.ndarray
    segment_games: np.ndarray
    segment_chains: np.ndarray
    segment_count: np.ndarray


def lay_out(
    layout: SlotLayout,
    segments: tuple[CandidateSegment, ...],
    kept: list[PlannedSegment],
    pad_id: int,
) -> None:
    """Write the kept cards segment by segment, then padding cards: each
    segment's slots packed after the last (its pointers' ids and weights
    as they lie, vectorized), the card offsets, the vector mod masks,
    rows, copies, group ids, absent and the segment arrays.

    Inputs: layout, segments (the kept prefixes, CandidateSegment.prefix),
        kept (each one's planned cards and selections, index for index;
        every entry below V), pad_id.
    Output: none. Side effects: overwrites every array of layout.
    Exceptions: ValueError if segments and kept differ, the cards pass
        C or S, the slots pass P, or an entry is not below V.

    Example:
        >>> lay_out(bay.slot_layout(), kept_segments, planned, shapes.pad_id)
    """
    _require_fits(layout, segments, kept)

    # Padding everywhere first, then each segment's cards and slots over
    # it: card_bounds and slot_bounds are the running starts
    layout.chunk_ids.fill(pad_id)
    layout.weights.fill(0.0)
    layout.vector_selections.fill(False)
    layout.rows.fill(-1)
    layout.copies.fill(1.0)
    layout.group_ids.fill(-1)
    layout.absent.fill(True)
    card_bounds = running_starts([k.cards.card_count for k in kept])
    slot_bounds = running_starts([len(k.cards.pointers.ids) for k in kept])
    first_group = 0
    for segment, planned, card_start, slot_start in zip(
        segments, kept, card_bounds, slot_bounds
    ):
        _write_segment(
            layout, segment, planned, int(card_start), int(slot_start), first_group
        )
        first_group += len(segment.group_sizes)

    # Every padding card's range is empty at the last real slot
    layout.card_offsets[card_bounds[-1] :] = slot_bounds[-1]

    # The segment arrays: real segments, then unused ones
    layout.segment_count[0] = len(kept)
    layout.segment_bounds.fill(layout.limits.max_cards)
    layout.segment_bounds[: len(kept) + 1] = card_bounds
    layout.segment_games.fill(-1)
    layout.segment_chains.fill(-1)
    layout.segment_games[: len(kept)] = [game_index_of(s.game) for s in segments]
    layout.segment_chains[: len(kept)] = [s.chain_index for s in segments]


def running_starts(counts: list[int]) -> np.ndarray:
    """0 then the running totals of counts: each part's start, the last
    entry the total.

    Inputs: counts. Output: int64 [len(counts) + 1].
    Side effects: none. Exceptions: none.

    Example:
        >>> running_starts([2, 0, 3]).tolist()
        [0, 2, 2, 5]
    """
    result = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=result[1:])
    return result


def _write_segment(
    layout: SlotLayout,
    segment: CandidateSegment,
    planned: PlannedSegment,
    card_start: int,
    slot_start: int,
    first_group: int,
) -> None:
    """One segment's slots (ids, weights, each vector mod's choice), card
    offsets and card arrays, groups numbered from first_group.

    Private helper - single consumer is lay_out.
    Inputs: as named. Output: none. Side effects: writes layout.
    Exceptions: none.
    """
    cards_kept = planned.cards
    card_stop = card_start + cards_kept.card_count
    slot_stop = slot_start + len(cards_kept.pointers.ids)

    # Its slots: ids, weights, then each vector mod entry's choice
    layout.chunk_ids[slot_start:slot_stop] = cards_kept.pointers.ids
    layout.weights[slot_start:slot_stop] = cards_kept.weights
    for entry, chosen in planned.vector_selections:
        layout.vector_selections[entry, slot_start:slot_stop] = chosen

    # Its card offsets: its pointers' offsets shifted by slot_start
    layout.card_offsets[card_start:card_stop] = (
        slot_start + cards_kept.pointers.offsets[:-1]
    )

    # Its card arrays
    layout.rows[card_start:card_stop] = segment.rows
    layout.absent[card_start:card_stop] = cards_kept.absent
    if segment.copies is not None:
        layout.copies[card_start:card_stop] = segment.copies
    group_count = len(segment.group_sizes)
    layout.group_ids[card_start:card_stop] = first_group + np.repeat(
        np.arange(group_count), segment.group_sizes
    )


def _require_fits(
    layout: SlotLayout,
    segments: tuple[CandidateSegment, ...],
    kept: list[PlannedSegment],
) -> None:
    """Refuse kept not matching segments, cards past C or S, slots past P,
    or a vector mod entry not below V (or a selection not one bool per
    slot).

    Private helper - single consumer is lay_out. Inputs: layout,
    segments, kept. Output: none. Side effects: none. Exceptions: ValueError.
    """
    if len(segments) != len(kept) or any(
        s.game is not k.cards.game or len(s.rows) != k.cards.card_count
        for s, k in zip(segments, kept)
    ):
        raise ValueError("each kept segment needs its own cards' pointers")
    cards = sum(k.cards.card_count for k in kept)
    if cards > layout.limits.max_cards or len(kept) > layout.max_segments:
        raise ValueError(
            f"{cards} cards in {len(kept)} segments pass the buffers' "
            f"{layout.limits.max_cards} cards in {layout.max_segments} segments"
        )
    slots = sum(len(k.cards.pointers.ids) for k in kept)
    if slots > layout.limits.max_slots:
        raise ValueError(
            f"{slots} slots pass the buffers' P_max {layout.limits.max_slots}"
        )
    for planned in kept:
        for entry, chosen in planned.vector_selections:
            if not 0 <= entry < layout.vector_mods:
                raise ValueError(
                    f"vector mod entry {entry}, the buffers hold {layout.vector_mods}"
                )
            if (
                chosen.dtype != np.bool_
                or chosen.shape != planned.cards.pointers.ids.shape
            ):
                raise ValueError(
                    f"a selection of {chosen.dtype} {chosen.shape} for "
                    f"{len(planned.cards.pointers.ids)} slots"
                )
