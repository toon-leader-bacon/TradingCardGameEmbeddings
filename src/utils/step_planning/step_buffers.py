"""StepBuffers: one planned step's fixed-shape host arrays (what the
device copies), with the one writer of their layout.

Every field is a CPU torch tensor (pinned when asked), so the device
stage can copy it non-blocking field by field; fill() writes through
numpy views. Buffers are allocated once per bay, never per step; fill()
overwrites every field.

Row layout: the kept cards segment by segment (segment s holds rows
[segment_bounds[s], segment_bounds[s + 1])), then padding rows to B_max
(absent, weight 0, row -1, group -1, copies 1). Only the first
segment_count segments are real: a reader masks by it (the bounds after
the last real one are B_max, their game and chain -1).

Each vector mod entry's mask holds its segments' chosen slots (segments
own disjoint rows, so masks never collide); a slot of a segment whose
chain holds no mod for an entry is False there.

fill() must not run on a bay while a non-blocking copy from it is in
flight (the runway's bay states keep that).
"""

from dataclasses import dataclass

import numpy as np
import torch

from src.schema.game_id import game_index_of
from src.utils.step_planning.candidates import CandidateSegment
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_limits import StepLimits


@dataclass(frozen=True, eq=False)
class PlannedSegment:
    """One kept segment after the host stages: what fill() writes.

    cards: its cards after stage 2 (ids and weights).
    vector_selections: per stage-3 mod of its chain, its vector mod
        table entry and its chosen slots (bool [len(cards.pointers.ids)]).
    """

    cards: HostCardChunks
    vector_selections: tuple[tuple[int, np.ndarray], ...] = ()


@dataclass(frozen=True, eq=False)
class StepBuffers:
    """One bay's step part.

    limits: the planner's. max_segments: S_max. vector_mods: V, the
        run's vector mod table entries.
    chunk_ids: int32 [B_max, W_max], run-wide ids, the pad id where empty.
    weights: float32 [B_max, W_max]: each slot's weight after stage 2, 0
        where empty.
    vector_selections: bool [V, B_max, W_max]: each entry's chosen slots.
    rows: int64 [B_max]: card snapshot rows, -1 for padding rows.
    copies: float32 [B_max]. group_ids: int32 [B_max], -1 padding.
    absent: bool [B_max]: Unknown, drafter padding and padding rows.
    segment_bounds: int64 [S_max + 1]. segment_games: int16 [S_max]
        (game_index_of). segment_chains: int32 [S_max].
    segment_count: int32 [1].
    """

    limits: StepLimits
    max_segments: int
    vector_mods: int
    chunk_ids: torch.Tensor
    weights: torch.Tensor
    vector_selections: torch.Tensor
    rows: torch.Tensor
    copies: torch.Tensor
    group_ids: torch.Tensor
    absent: torch.Tensor
    segment_bounds: torch.Tensor
    segment_games: torch.Tensor
    segment_chains: torch.Tensor
    segment_count: torch.Tensor

    @classmethod
    def allocate(
        cls,
        limits: StepLimits,
        max_segments: int,
        pinned: bool,
        vector_mods: int = 0,
    ) -> "StepBuffers":
        """Every array, allocated once.

        Inputs: limits, max_segments (S_max >= 1), pinned (page-locked
            host memory, for non-blocking device copies; needs a GPU),
            vector_mods (V >= 0, the run's vector mod table entries).
        Output: StepBuffers. Side effects: allocates host memory.
        Exceptions: ValueError for max_segments < 1 or vector_mods < 0.

        Example:
            >>> bay = StepBuffers.allocate(limits, 2, pinned=torch.cuda.is_available())
        """
        if max_segments < 1:
            raise ValueError(f"a step holds >= 1 segment, got {max_segments}")
        if vector_mods < 0:
            raise ValueError(f"vector_mods must be >= 0, got {vector_mods}")
        cards, width = limits.max_cards, limits.max_width

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=pinned)

        return cls(
            limits=limits,
            max_segments=max_segments,
            vector_mods=vector_mods,
            chunk_ids=empty((cards, width), torch.int32),
            weights=empty((cards, width), torch.float32),
            vector_selections=empty((vector_mods, cards, width), torch.bool),
            rows=empty((cards,), torch.int64),
            copies=empty((cards,), torch.float32),
            group_ids=empty((cards,), torch.int32),
            absent=empty((cards,), torch.bool),
            segment_bounds=empty((max_segments + 1,), torch.int64),
            segment_games=empty((max_segments,), torch.int16),
            segment_chains=empty((max_segments,), torch.int32),
            segment_count=empty((1,), torch.int32),
        )

    def fill(
        self,
        segments: tuple[CandidateSegment, ...],
        kept: list[PlannedSegment],
        pad_id: int,
    ) -> None:
        """Write the kept cards segment by segment, then padding rows: chunk
        ids padded to W_max (vectorized), weights, the vector mod masks,
        rows, copies, group ids, absent and the segment arrays.

        Inputs: segments (the kept prefixes, CandidateSegment.prefix),
            kept (each one's planned cards and selections, index for index;
            every card within W_max, every entry below V), pad_id.
        Output: none. Side effects: overwrites every array.
        Exceptions: ValueError if segments and kept differ, the cards pass
            B_max or S_max, a card passes W_max, or an entry is not below V.

        Example:
            >>> bay.fill(kept_segments, planned, shapes.pad_id)
        """
        self._require_fits(segments, kept)
        chunk_ids, weights = self.chunk_ids.numpy(), self.weights.numpy()
        selections = self.vector_selections.numpy()
        rows, copies = self.rows.numpy(), self.copies.numpy()
        groups, absent = self.group_ids.numpy(), self.absent.numpy()

        # Padding everywhere first, then each segment's kept cards over it
        chunk_ids.fill(pad_id)
        weights.fill(0.0)
        selections.fill(False)
        rows.fill(-1)
        copies.fill(1.0)
        groups.fill(-1)
        absent.fill(True)
        bounds = np.concatenate([[0], np.cumsum([k.cards.card_count for k in kept])])
        first_group = 0
        for segment, planned, start in zip(segments, kept, bounds):
            cards_kept = planned.cards
            stop = start + cards_kept.card_count

            # Its slots: ids, weights, then each vector mod entry's choice
            card_rows, columns = _slot_positions(cards_kept, int(start))
            chunk_ids[card_rows, columns] = cards_kept.pointers.ids
            weights[card_rows, columns] = cards_kept.weights
            for entry, chosen in planned.vector_selections:
                selections[entry, card_rows[chosen], columns[chosen]] = True

            # Its card arrays
            rows[start:stop] = segment.rows
            absent[start:stop] = cards_kept.absent
            if segment.copies is not None:
                copies[start:stop] = segment.copies
            group_count = len(segment.group_sizes)
            groups[start:stop] = first_group + np.repeat(
                np.arange(group_count), segment.group_sizes
            )
            first_group += group_count

        # The segment arrays: real segments, then unused ones
        self.segment_count.numpy()[0] = len(kept)
        segment_bounds = self.segment_bounds.numpy()
        segment_bounds.fill(self.limits.max_cards)
        segment_bounds[: len(kept) + 1] = bounds
        games, chains = self.segment_games.numpy(), self.segment_chains.numpy()
        games.fill(-1)
        chains.fill(-1)
        games[: len(kept)] = [game_index_of(s.game) for s in segments]
        chains[: len(kept)] = [s.chain_index for s in segments]

    def _require_fits(
        self, segments: tuple[CandidateSegment, ...], kept: list[PlannedSegment]
    ) -> None:
        """Refuse kept not matching segments, cards past B_max or S_max, a
        card past W_max, or a vector mod entry not below V (or a selection
        not one bool per slot).

        Private helper - single consumer is fill. Inputs: segments, kept.
        Output: none. Side effects: none. Exceptions: ValueError.
        """
        if len(segments) != len(kept) or any(
            s.game is not k.cards.game or len(s.rows) != k.cards.card_count
            for s, k in zip(segments, kept)
        ):
            raise ValueError("each kept segment needs its own cards' pointers")
        cards = sum(k.cards.card_count for k in kept)
        if cards > self.limits.max_cards or len(kept) > self.max_segments:
            raise ValueError(
                f"{cards} cards in {len(kept)} segments pass the buffers' "
                f"{self.limits.max_cards} cards in {self.max_segments} segments"
            )
        for planned in kept:
            lengths = planned.cards.pointers.lengths
            if len(lengths) and lengths.max() > self.limits.max_width:
                raise ValueError(
                    f"a {planned.cards.game.value} card holds {lengths.max()} "
                    f"pointers, past W_max {self.limits.max_width}"
                )
            for entry, chosen in planned.vector_selections:
                if not 0 <= entry < self.vector_mods:
                    raise ValueError(
                        f"vector mod entry {entry}, the buffers hold {self.vector_mods}"
                    )
                if (
                    chosen.dtype != np.bool_
                    or chosen.shape != planned.cards.pointers.ids.shape
                ):
                    raise ValueError(
                        f"a selection of {chosen.dtype} {chosen.shape} for "
                        f"{len(planned.cards.pointers.ids)} slots"
                    )


def _slot_positions(cards: HostCardChunks, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Each slot's (row, column) in the step arrays, the cards
    left-aligned from row start (vectorized, no loop over cards).

    Private helper - single consumer is StepBuffers.fill.
    Inputs: cards (every card within the width, checked by _require_fits),
        start. Output: (rows int64 [slots], columns int64 [slots]).
    Side effects: none. Exceptions: none.
    """
    pointers = cards.pointers
    owners = pointers.owners()
    columns = np.arange(len(owners)) - pointers.offsets[:-1][owners]
    return start + owners, columns
