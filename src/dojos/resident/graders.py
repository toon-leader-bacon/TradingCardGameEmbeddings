"""Graders: what grades a step's lessons (plans/archive/step_program.md,
component 7). One grader per head shape's grader class (a metric readout
or a contrastive objective): it grades every lesson of its block in one
batched pass over the bank and returns each dojo's tallies; per-dojo
state lives in the bank, never on the grader.

A grader's per-lesson results are sums: a value, a baseline and a weight
(what the dojo's loss averages over: 1 per lesson for a mean over
examples, a masked vector's observed dims, a contrastive lesson's
anchors). tallies_of turns them into each head's mean value and
baseline, so every grader shares one normalisation (today's DojoLoss's
per-dojo means). Padding lessons (head -1, weight 0) fall into a spare
row that is dropped.

unit_vectors gathers what lessons read, in StepInput's read numbering:
a card read is its card's embedding, a deck read its deck's cards pooled
(rows alike, as today's UnitPool: copies reach the encoder, not the
pool; a mean, or attention with the head's query), EMPTY_UNIT_READ the
head's placeholder, -1 zeros. Nothing reads a device value on the host.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from src.dojos.resident.head_banks import HeadBank
from src.utils.step_planning.step_input import EMPTY_UNIT_READ, BatchArrays, LessonBlock

# Floors a weight sum before dividing (a head without lessons divides by it)
_TINY = 1e-12


class DojoTallies(NamedTuple):
    """One bank's grading of a step, per head (dojo) h.

    values, baselines: float32 [H], the dojo's mean value and baseline
        (baseline detached, >= 0; 0 for a dojo without lessons).
    weights: float32 [H], what the means are over (0: no lessons).
    finite: bool [H], the value is finite.
    """

    values: Tensor
    baselines: Tensor
    weights: Tensor
    finite: Tensor


class Grader(Protocol):
    """Grades one head shape's lesson block."""

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """Every lesson of the block in one batched pass.

        Inputs: bank (the shape's), lessons (its block, on the device),
            embeddings (float [C, D], one per card of the step), batch
            (the step's, on the device: deck ids, card ids).
        Output: DojoTallies over bank's heads. Side effects: none beyond
            autograd. Exceptions: none (no host checks per step).
        """
        ...


@dataclass(frozen=True)
class UnitPooling:
    """How a bank pools a deck read: queries float [H, D] for attention
    (None: a mean), placeholders float [H, D] for an EMPTY_UNIT_READ
    (None: the bank never reads an empty unit)."""

    queries: Tensor | None
    placeholders: Tensor | None


def unit_vectors(
    embeddings: Tensor,
    batch: BatchArrays,
    reads: Tensor,
    heads: Tensor,
    pooling: UnitPooling,
) -> Tensor:
    """Each read's vector, over flat reads (layout-agnostic: a grader
    flattens its own block's reads and reshapes the result, so a ragged
    layout reads through the same function).

    Inputs: embeddings (float [C, D]), batch (deck_ids), reads (int [m]:
        card indices, deck reads at C + deck, EMPTY_UNIT_READ, -1), heads
        (int64 [m], each read's lesson's head, >= 0: padding clamped),
        pooling (the bank's).
    Output: float [m, D] (zeros for -1). Side effects: none beyond
        autograd. Exceptions: none.

    Example:
        >>> unit_vectors(embeddings, batch, block.reads.reshape(-1), heads, pooling).shape
        torch.Size([1024, 768])
    """
    # The read kinds, at fixed shape
    cards = embeddings.shape[0]
    reads = reads.long()
    is_card = (reads >= 0) & (reads < cards)
    is_deck = reads >= cards
    is_empty = reads == EMPTY_UNIT_READ

    # Card reads gather rows; deck reads pool (mean or the read's query)
    card_vectors = embeddings[torch.where(is_card, reads, 0)]
    decks = torch.where(is_deck, reads - cards, 0)
    if pooling.queries is None:
        deck_vectors = _deck_means(embeddings, batch)[decks]
    else:
        deck_vectors = _attention_pooled(
            embeddings, batch, decks, pooling.queries[heads]
        )
    result = torch.where(is_card[:, None], card_vectors, 0.0)
    result = torch.where(is_deck[:, None], deck_vectors, result)

    # Empty units read the lesson's placeholder; unused reads are zeros
    if pooling.placeholders is not None:
        empty = pooling.placeholders[heads].to(embeddings.dtype)
        result = torch.where(is_empty[:, None], empty, result)
    return result


def block_units(
    embeddings: Tensor, batch: BatchArrays, lessons: LessonBlock, pooling: UnitPooling
) -> tuple[Tensor, Tensor]:
    """A rectangular block's unit vectors: its [N, R] reads flattened
    through unit_vectors and reshaped (the rectangle's one gather; a
    grader of another layout calls unit_vectors itself).

    Inputs: embeddings, batch, lessons (a LessonBlock), pooling.
    Output: (units float [N, R, D], heads int64 [N], padding clamped to 0).
    Side effects: none beyond autograd. Exceptions: none.

    Example:
        >>> units, heads = block_units(embeddings, batch, block, pooling)
    """
    heads = lessons.head_indices.long().clamp(min=0)
    count, width = lessons.reads.shape
    flat = unit_vectors(
        embeddings,
        batch,
        lessons.reads.reshape(-1),
        heads.repeat_interleave(width),
        pooling,
    )
    return flat.reshape(count, width, -1), heads


def tallies_of(
    heads: Tensor,
    values: Tensor,
    baselines: Tensor,
    weights: Tensor,
    head_count: int,
) -> DojoTallies:
    """Per-lesson sums -> each head's means.

    Inputs: heads (int32 or int64 [n], -1 padding), values, baselines,
        weights (float [n], each lesson's sums and weight; a padding
        lesson's are dropped), head_count (H).
    Output: DojoTallies: value_h = sum(values) / sum(weights) over head
        h's lessons (0 without), baseline likewise, detached and floored
        at 0. Side effects: none beyond autograd. Exceptions: none.

    Example:
        >>> tallies_of(heads, losses, baselines, ones, 3).values.shape
        torch.Size([3])
    """
    rows = torch.where(heads >= 0, heads.long(), head_count)
    device = values.device
    totals = torch.zeros(3, head_count + 1, device=device, dtype=torch.float32)
    totals = totals.index_add(
        1,
        rows,
        torch.stack([values.float(), baselines.detach().float(), weights.float()]),
    )
    value_sums, baseline_sums, weight_sums = totals[:, :head_count]
    has_weight = weight_sums > 0
    divisor = weight_sums.clamp(min=_TINY)
    mean_values = torch.where(has_weight, value_sums / divisor, 0.0)
    mean_baselines = torch.where(has_weight, baseline_sums / divisor, 0.0).clamp(
        min=0.0
    )
    return DojoTallies(
        mean_values,
        mean_baselines.detach(),
        weight_sums.detach(),
        torch.isfinite(mean_values),
    )


def _deck_means(embeddings: Tensor, batch: BatchArrays) -> Tensor:
    """Every deck's mean card embedding, by deck id ([K + C, D]: padding
    decks of one card each; an unused deck is zeros).

    Private helper - single consumer is unit_vectors.
    Inputs: embeddings, batch. Output: float [K + C, D]. Side effects:
        none beyond autograd. Exceptions: none.
    """
    decks = batch.deck_games.shape[0]
    owners = batch.deck_ids.long()
    sums = torch.zeros(
        decks, embeddings.shape[1], device=embeddings.device, dtype=embeddings.dtype
    )
    sums = sums.index_add(0, owners, embeddings)
    counts = torch.zeros(decks, device=embeddings.device, dtype=torch.float32)
    counts = counts.index_add(0, owners, torch.ones_like(owners, dtype=torch.float32))
    return sums * (1.0 / counts.clamp(min=1.0)).to(embeddings.dtype)[:, None]


def _attention_pooled(
    embeddings: Tensor, batch: BatchArrays, decks: Tensor, queries: Tensor
) -> Tensor:
    """Each (deck, query) pair's attention pool: the deck's cards
    weighted by softmax(card . query / sqrt(D)), as UnitPool does.

    Private helper - single consumer is unit_vectors.
    Inputs: embeddings (float [C, D]), batch, decks (int64 [m], deck
        ids), queries (float [m, D]). Output: float [m, D]. Side effects:
        none beyond autograd. Exceptions: none.
    Dense over [m, C] (fixed shape; attention-pooled banks only). A row
    whose deck holds no card (a read that is not a deck read) pools
    uniformly, never a softmax over nothing (NaN in backward).
    """
    scale = math.sqrt(embeddings.shape[1])
    scores = (queries.to(embeddings.dtype) @ embeddings.T).float() / scale
    mine = batch.deck_ids.long()[None, :] == decks[:, None]
    has_card = mine.any(dim=1, keepdim=True)
    masked = torch.where(mine, scores, float("-inf"))
    masked = torch.where(has_card, masked, 0.0)
    weights = torch.softmax(masked, dim=1).to(embeddings.dtype)
    return weights @ embeddings
