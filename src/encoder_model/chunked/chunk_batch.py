"""ChunkBatch: a batch of cards as weighted sets of chunk vectors over one
packed list of slots, the chunked model's whole input
(plans/archive/packed_slots.md, Part 1).

The batch is card-major: card i owns slots [card_offsets[i],
card_offsets[i + 1]). Slot p is vectors[p], with weight weights[p] in
[0, 1] (0: absent, dropped or padding; 1: full; between: dimmed) and key
key_ids[p] (a KeyRegistry id; NO_KEY for a whole-card chunk or padding).
Slots past card_offsets[B] are padding and belong to no card; a card may
own no slot. A card's slots are a set: no reader may depend on their
order.

card_offsets is the one source of the layout: slot_cards (each slot's
card, B for padding) and segment_offsets (the cards, then the padding cut
into PADDING_PIECE-slot pieces) are derived from it by the constructor,
on the device at fixed shape, so no batch can contradict its offsets.
Per-card reductions run over segment_offsets with torch.segment_reduce,
which is deterministic on the GPU (index_add's atomic adds are not, so a
run would not repeat bit for bit). segment_reduce works through each
segment serially, so the padding (often most of P) is cut into pieces:
as one segment it cost 3.6 ms a step at P 24,576 on the RX 6800, in
pieces 0.1 ms (plans/archive/step_program.md, "Measured"). The
offsets' values are checked where they are written (the planner's
StepBuffers, the model's embed), never on the device.
"""

from dataclasses import dataclass, field
from typing import Literal

import torch

# Padding slots per padding segment, at most (the piece count is fixed by
# P, so a batch's shape never depends on how many of its slots are real)
PADDING_PIECE = 64


@dataclass(frozen=True, eq=False)
class ChunkBatch:
    """B cards over P packed slots, width d. An edit makes its copy with
    dataclasses.replace, which derives slot_cards again.

    vectors: float32 [P, d].
    weights: float32 [P], each in [0, 1] (not checked: that would read the
        device); 0 for padding.
    key_ids: int32 [P], KeyRegistry ids.
    card_offsets: int32 [B + 1] (B >= 0), non-decreasing, [0] == 0,
        [B] <= P (not checked: that would read the device).
    slot_cards: int32 [P], each slot's card, B for a padding slot; derived
        (not a constructor argument).
    segment_offsets: int32 [B + 1 + K], card_offsets then the ends of K =
        max(1, ceil(P / PADDING_PIECE)) near-equal pieces of the padding
        (the last end is P); derived (not a constructor argument).

    Example:
        >>> batch = ChunkBatch(vectors, weights, key_ids,
        ...     torch.tensor([0, 2, 2, 5], dtype=torch.int32))
        >>> batch.slot_cards.tolist()  # P = 6: slot 5 is padding
        [0, 0, 2, 2, 2, 3]
    """

    vectors: torch.Tensor
    weights: torch.Tensor
    key_ids: torch.Tensor
    card_offsets: torch.Tensor
    slot_cards: torch.Tensor = field(init=False)
    segment_offsets: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        """Refuse parts whose shapes, dtypes or devices disagree (from
        metadata only: no device read), then derive slot_cards (one
        searchsorted at fixed shape) and segment_offsets (_padding_ends).

        Inputs: none. Output: none. Side effects: device work.
        Exceptions: ValueError naming every disagreement.
        """
        _require_parts_agree(
            self.vectors, self.weights, self.key_ids, self.card_offsets
        )
        slots = torch.arange(
            self.vectors.shape[0], dtype=torch.int32, device=self.vectors.device
        )
        # A slot's card is the count of card ends at or before it
        owners = torch.searchsorted(
            self.card_offsets[1:].contiguous(), slots, right=True, out_int32=True
        )
        object.__setattr__(self, "slot_cards", owners)
        ends = _padding_ends(self.card_offsets, slots.shape[0])
        object.__setattr__(
            self, "segment_offsets", torch.cat([self.card_offsets, ends])
        )

    @property
    def card_count(self) -> int:
        """B, from card_offsets' shape. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return int(self.card_offsets.shape[0]) - 1

    @property
    def slot_count(self) -> int:
        """P. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.vectors.shape[0])

    @property
    def width(self) -> int:
        """d. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.vectors.shape[1])

    def summed_by_card(self, values: torch.Tensor) -> torch.Tensor:
        """Each card's sum of values over its slots (padding slots reach
        no card), at fixed shape: one deterministic segment_reduce over
        segment_offsets, the padding segment dropped. A card with no slot
        sums to 0.

        Inputs: values ([P, ...], on the batch's device, any float dtype).
        Output: [B, ...] in values' dtype. Side effects: device work
            (autograd through values).
        Exceptions: ValueError if values' first dimension is not P.

        Example:
            >>> batch.summed_by_card(batch.weights).shape
            torch.Size([batch.card_count])
        """
        return self.reduced_by_segment(values, "sum")[: self.card_count]

    def reduced_by_segment(
        self, values: torch.Tensor, reduction: Literal["sum", "max"]
    ) -> torch.Tensor:
        """values reduced over each of the B + 1 segments (the cards, then
        the padding), deterministic and at fixed shape. An empty segment
        gives the reduction's identity (0 for "sum", -inf for "max"). The
        padding's pieces are reduced again into its one row.

        Inputs: values ([P, ...], on the batch's device), reduction ("sum"
            or "max", as torch.segment_reduce).
        Output: [B + 1, ...] in values' dtype. Side effects: device work
            (autograd through values).
        Exceptions: ValueError if values' first dimension is not P.

        Example:
            >>> batch.reduced_by_segment(scores, "max").shape
            torch.Size([batch.card_count + 1, num_queries])
        """
        if values.dim() == 0 or values.shape[0] != self.slot_count:
            raise ValueError(
                f"values are {tuple(values.shape)}, the batch has {self.slot_count} slots"
            )
        pieces = torch.segment_reduce(
            values, reduction, offsets=self.segment_offsets, axis=0
        )
        cards, padding = pieces[: self.card_count], pieces[self.card_count :]
        if reduction == "sum":
            padding_row = padding.sum(dim=0, keepdim=True)
        else:
            padding_row = padding.amax(dim=0, keepdim=True)
        return torch.cat([cards, padding_row])


def _padding_ends(card_offsets: torch.Tensor, slot_count: int) -> torch.Tensor:
    """The ends of the padding's K pieces, int32 [K] (K = max(1,
    ceil(slot_count / PADDING_PIECE))): K near-equal pieces of [card_offsets[B],
    slot_count), the last ending at slot_count. Computed on the device, so
    the real slot count is never read.

    Private helper - single consumer is ChunkBatch.__post_init__.
    Inputs: card_offsets (int32 [B + 1]), slot_count (P).
    Output: int32 [K] on card_offsets' device. Side effects: device work.
    Exceptions: none.
    """
    pieces = max(1, -(-slot_count // PADDING_PIECE))
    start = card_offsets[-1:].long()
    steps = torch.arange(1, pieces + 1, dtype=torch.int64, device=card_offsets.device)
    result = start + ((slot_count - start) * steps) // pieces
    return result.to(torch.int32)


def _require_parts_agree(
    vectors: torch.Tensor,
    weights: torch.Tensor,
    key_ids: torch.Tensor,
    card_offsets: torch.Tensor,
) -> None:
    """Raise unless vectors are float32 [P, d], weights float32 [P],
    key_ids int32 [P] and card_offsets int32 [B + 1], on one device.

    Private helper - single consumer is ChunkBatch.__post_init__.
    Inputs: the four parts. Output: none. Side effects: none.
    Exceptions: ValueError naming every disagreement.
    """
    problems: list[str] = []
    if vectors.dim() != 2 or vectors.dtype != torch.float32:
        problems.append(f"vectors are {vectors.dtype} {tuple(vectors.shape)}")
    slots = vectors.shape[:1]
    if weights.dtype != torch.float32 or weights.shape != slots:
        problems.append(f"weights are {weights.dtype} {tuple(weights.shape)}")
    if key_ids.dtype != torch.int32 or key_ids.shape != slots:
        problems.append(f"key_ids are {key_ids.dtype} {tuple(key_ids.shape)}")
    if (
        card_offsets.dtype != torch.int32
        or card_offsets.dim() != 1
        or not len(card_offsets)
    ):
        problems.append(
            f"card_offsets are {card_offsets.dtype} {tuple(card_offsets.shape)}"
        )
    devices = {vectors.device, weights.device, key_ids.device, card_offsets.device}
    if len(devices) > 1:
        problems.append(f"parts are on {sorted(map(str, devices))}")
    if problems:
        raise ValueError(
            "a ChunkBatch needs float32 vectors [P, d], float32 weights and int32 "
            f"key_ids [P], int32 card_offsets [B + 1], on one device: "
            f"{'; '.join(problems)}"
        )
