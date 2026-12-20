"""OrderComposer: a step's orders -> one model input.

Per segment it assembles the cards (CardAssembler: rows, chain), widens
the batch to the run-wide chunk width (the largest C_max over the run's
games plus the assembler's extra_slots) and concatenates; it builds the
CardGroups from the segments' groupings and copies, every segment's
group ids after the previous segment's (no two segments, so no two
orders, share a group); and it records the BatchLayout, each order's
dojo and [start, stop) rows. Every step's tensors have one shape for the
whole run, as long as every order fills the step's budget (the
trainer's check).

OrderComposer.batch_of composes bare segments (composed is it plus the
layout). embedded_segment runs one segment through a BatchEmbedder (the
model, or a final check control) in blocks of a fixed row count: how a
consumer that declared a segment (the round scorer) gets its cards'
embeddings without placing a dojo order.
"""

from typing import Any, NamedTuple, Protocol, Sequence, assert_never

import numpy as np
import torch

from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    DojoLoss,
    Groups,
    Singletons,
)
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.device_copy import to_device


class DojoOrder(NamedTuple):
    """One order of a step and the dojo that placed it."""

    dojo: str
    order: CardOrder[Any]


def require_fills(order: CardOrder[Any], budget: int, dojo: str) -> None:
    """Refuse an order that does not fill the step budget: every training
    and scoring batch has one shape, so one compiled graph serves them.

    Inputs: order, budget (B), dojo (its name, for the error).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo and both sizes.

    Example:
        >>> require_fills(dojo.train_order(1024, draws), 1024, "decks.mtg")
    """
    if order.size != budget:
        raise ValueError(
            f"dojo {dojo!r} placed an order of {order.size} cards; "
            f"every order must fill the budget of {budget}"
        )


class OrderSlice(NamedTuple):
    """One order's rows of the batch: [start, stop), host ints."""

    dojo: str
    start: int
    stop: int


BatchLayout = tuple[OrderSlice, ...]


class ComposedBatch(NamedTuple):
    """The model's input for one step, and where each order sits in it."""

    batch: ChunkBatch
    groups: CardGroups
    layout: BatchLayout


class OrderComposer:
    """Orders -> ComposedBatch (segments -> one model input by batch_of),
    over one run's CardAssembler."""

    def __init__(self, assembler: CardAssembler) -> None:
        """Inputs: assembler (the run's tables and extra_slots).
        Output: none (constructor). Side effects: none. Exceptions: none.

        Example:
            >>> composer = OrderComposer(CardAssembler(tables, extra_slots=4))
        """
        self._assembler = assembler
        self._width = _chunk_width(assembler.tables) + assembler.extra_slots

    @property
    def chunk_width(self) -> int:
        """C, every composed batch's chunk slots. Inputs: none.
        Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> OrderComposer(CardAssembler(tables, extra_slots=4)).chunk_width
            15
        """
        return self._width

    def composed(
        self, orders: Sequence[DojoOrder], generator: torch.Generator
    ) -> ComposedBatch:
        """orders' cards as one batch, in order: each segment assembled
        under its chain, widened to chunk_width, concatenated; its groups;
        and the layout.

        Inputs: orders (at least one; their segments' rows on the tables'
            device), generator (on the tables' device; the mods draw from
            it).
        Output: ComposedBatch of sum(order.size) cards.
        Side effects: advances generator; one host-to-device copy of the
            group ids.
        Exceptions: ValueError if orders is empty, a segment's game is not
            in the tables, or its rows are not on the tables' device;
            whatever a mod raises.

        Example:
            >>> step = composer.composed([DojoOrder("decks.mtg", order)], generator)
            >>> step.layout
            (OrderSlice(dojo='decks.mtg', start=0, stop=1024),)
        """
        if not orders:
            raise ValueError("a step needs at least one order")
        layout: list[OrderSlice] = []

        # Each order's rows in batch order, then its segments as one batch
        start = 0
        for dojo, order in orders:
            layout.append(OrderSlice(dojo, start, start + order.size))
            start += order.size
        segments = [segment for _, order in orders for segment in order.segments]
        batch, groups = self.batch_of(segments, generator)
        return ComposedBatch(batch, groups, tuple(layout))

    def batch_of(
        self, segments: Sequence[CardSegment], generator: torch.Generator
    ) -> tuple[ChunkBatch, CardGroups]:
        """segments' cards as one model input, in order: each assembled
        under its chain, widened to chunk_width, concatenated; and their
        groups, every segment's group ids after the previous segment's.

        Inputs: segments (at least one; rows on the tables' device),
            generator (on the tables' device; the mods draw from it).
        Output: (ChunkBatch, CardGroups) of sum(segment.size) cards.
        Side effects: advances generator; one host-to-device copy of the
            group ids.
        Exceptions: ValueError if segments is empty, a segment's game is
            not in the tables, or its rows are not on the tables' device;
            whatever a mod raises.

        Example:
            >>> batch, groups = composer.batch_of([segment], generator)
        """
        if not segments:
            raise ValueError("a batch needs at least one segment")
        device = self._assembler.tables.device
        batches: list[ChunkBatch] = []
        copies: list[torch.Tensor] = []

        # Each segment assembled under its chain and widened, in batch order
        for segment in segments:
            batch = self._assembler.assemble(
                segment.game,
                segment.rows,
                segment.chain.flat,
                generator,
                depth=segment.chain.base_depth,
            )
            batches.append(_widened(batch, self._width))
            copies.append(_copies_of(segment))

        # One batch and its groups (ids built on the host, one copy)
        groups = CardGroups(
            to_device(torch.from_numpy(_group_ids(segments)), device),
            torch.cat(copies),
        )
        return _concatenated(batches), groups


def _chunk_width(tables: ChunkTables) -> int:
    """The largest C_max over tables' games.

    Private helper - single caller is OrderComposer.__init__.
    Inputs: tables. Output: int >= 1. Side effects: none. Exceptions: none.
    """
    return max(int(chunks.card_chunks.shape[1]) for chunks in tables.games.values())


def _widened(batch: ChunkBatch, width: int) -> ChunkBatch:
    """batch with empty chunk slots appended up to width (zero vectors,
    weight 0, NO_KEY: what a gathered pad slot holds); batch itself when
    already that wide.

    Private helper - single caller is OrderComposer.batch_of.
    Inputs: batch (C <= width), width. Output: ChunkBatch [B, width, d].
    Side effects: allocates on batch's device. Exceptions: none.
    """
    cards, slots, dim = batch.vectors.shape
    missing = width - slots
    if missing == 0:
        return batch
    device = batch.vectors.device
    return ChunkBatch(
        torch.cat(
            [batch.vectors, batch.vectors.new_zeros((cards, missing, dim))], dim=1
        ),
        torch.cat([batch.weights, batch.weights.new_zeros((cards, missing))], dim=1),
        torch.cat(
            [
                batch.key_ids,
                torch.full(
                    (cards, missing),
                    KeyRegistry.NO_KEY,
                    dtype=torch.int32,
                    device=device,
                ),
            ],
            dim=1,
        ),
    )


def _copies_of(segment: CardSegment) -> torch.Tensor:
    """segment's copies, ones when None.

    Private helper - single caller is OrderComposer.batch_of.
    Inputs: segment. Output: float32 [segment.size] on its rows' device.
    Side effects: allocates when None. Exceptions: none.
    """
    if segment.copies is not None:
        return segment.copies
    return torch.ones(segment.size, dtype=torch.float32, device=segment.rows.device)


def _group_ids(segments: Sequence[CardSegment]) -> np.ndarray:
    """Every segment's group ids, consecutive across segments: Singletons
    takes one id per row, Groups one per group repeated over its rows.

    Private helper - single caller is OrderComposer.batch_of.
    Inputs: segments (in batch order).
    Output: int32 [total rows], host. Side effects: none. Exceptions: none.
    """
    parts: list[np.ndarray] = []
    first = 0
    for segment in segments:
        grouping = segment.grouping
        match grouping:
            case Groups(sizes=sizes):
                count = len(sizes)
                ids = np.repeat(np.arange(first, first + count), sizes)
            case Singletons():
                count = segment.size
                ids = np.arange(first, first + count)
            case _:
                assert_never(grouping)
        parts.append(ids)
        first += count
    return np.concatenate(parts).astype(np.int32)


def _concatenated(batches: Sequence[ChunkBatch]) -> ChunkBatch:
    """batches stacked along the card axis (one width).

    Private helper - single caller is OrderComposer.batch_of.
    Inputs: batches (non-empty). Output: ChunkBatch.
    Side effects: allocates. Exceptions: none.
    """
    if len(batches) == 1:
        return batches[0]
    return ChunkBatch(
        torch.cat([batch.vectors for batch in batches]),
        torch.cat([batch.weights for batch in batches]),
        torch.cat([batch.key_ids for batch in batches]),
    )


class BatchEmbedder(Protocol):
    """What embedded_segment runs blocks through: one float embedding row
    per card of a batch. A ChunkedCardModel is one; so are the final
    check's controls (final_encoders.FrozenMeanEmbedder)."""

    def __call__(self, batch: ChunkBatch, groups: CardGroups) -> torch.Tensor:
        """Inputs: batch, groups (one row per card). Output: float
        [batch.card_count, D]. Side effects: device work. Exceptions:
        the embedder's."""
        ...


def embedded_segment(
    model: BatchEmbedder,
    composer: OrderComposer,
    segment: CardSegment,
    embed_rows: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """segment's embeddings, embed_rows cards per model call, in the
    segment's row order: each block composed by composer.batch_of, run
    through model, and the blocks joined. The caller sets the model's
    mode and gradient context (scoring: eval, no_grad).

    Inputs: model (a BatchEmbedder on the tables' device); composer;
        segment (Singletons only: a group cannot be cut into blocks; at
        least one row);
        embed_rows (>= 1); generator (the chain's mods draw from it;
        EMPTY_CHAIN draws nothing).
    Output: float32 [segment.size, D] on the device.
    Side effects: device work; advances generator for a non-empty chain.
    Exceptions: ValueError for an empty segment, Groups, or embed_rows
        < 1; whatever composer or model raises.

    Example:
        >>> segment = CardSegment(GameId.MTG, rows, EMPTY_CHAIN, Singletons())
        >>> embedded_segment(model, composer, segment, 1024, generator).shape
        torch.Size([30000, 256])
    """
    blocks: list[torch.Tensor] = []

    # Validate inputs
    _require_embeddable(segment, embed_rows)

    # Each block of rows as one batch through the model
    for start in range(0, segment.size, embed_rows):
        block = _block_of(segment, start, min(start + embed_rows, segment.size))
        batch, groups = composer.batch_of([block], generator)
        blocks.append(model(batch, groups).float())
    return torch.cat(blocks)


def _require_embeddable(segment: CardSegment, embed_rows: int) -> None:
    """Private helper - single caller is embedded_segment.
    Inputs: segment, embed_rows. Output: none. Side effects: none.
    Exceptions: ValueError for an empty segment, Groups, or embed_rows < 1.
    """
    if embed_rows < 1:
        raise ValueError(f"embed_rows must be >= 1, got {embed_rows}")
    if segment.size == 0:
        raise ValueError(f"a {segment.game.value} segment to embed has no row")
    if not isinstance(segment.grouping, Singletons):
        raise ValueError(
            f"a {segment.game.value} segment to embed must be Singletons: a group "
            "cannot be cut into blocks"
        )


def _block_of(segment: CardSegment, start: int, stop: int) -> CardSegment:
    """Private helper - single caller is embedded_segment.
    segment's rows [start, stop) under its game, chain and grouping
    (Singletons; copies sliced alike when present).

    Inputs: segment, start, stop (0 <= start < stop <= size).
    Output: CardSegment. Side effects: none. Exceptions: none.
    """
    copies = None if segment.copies is None else segment.copies[start:stop]
    return CardSegment(
        segment.game, segment.rows[start:stop], segment.chain, segment.grouping, copies
    )


class OrderRunner:
    """One dojo order through the model: the part a training step and a
    scoring pass share (the budget check, composition, the forward pass,
    the dojo's loss on its slice)."""

    def __init__(
        self, model: ChunkedCardModel, composer: OrderComposer, budget: int
    ) -> None:
        """Inputs: model, composer, budget (B, >= 1; every order fills it).
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError if budget < 1.

        Example:
            >>> runner = OrderRunner(model, composer, 1024)
        """
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        self._model = model
        self._composer = composer
        self._budget = budget

    @property
    def budget(self) -> int:
        """B, the cards every order fills. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self._budget

    def loss_of(
        self, dojo: ResidentDojo[Any], order: CardOrder[Any], generator: torch.Generator
    ) -> DojoLoss:
        """dojo's loss on order: checked against the budget on the host,
        composed, embedded, sliced. Gradients flow unless the caller
        disables them; the model's mode is the caller's.

        Inputs: dojo, order (dojo's), generator (the mods draw from it, on
            the tables' device).
        Output: DojoLoss. Side effects: advances generator; autograd.
        Exceptions: ValueError if order does not fill the budget;
            whatever the composer, model or dojo raises.

        Example:
            >>> runner.loss_of(dojo, dojo.train_order(1024, draws), draws.device)
        """
        require_fills(order, self._budget, dojo.name)
        composed = self._composer.composed([DojoOrder(dojo.name, order)], generator)
        embeddings = self._model(composed.batch, composed.groups)
        slice_ = composed.layout[0]
        return dojo.loss(embeddings[slice_.start : slice_.stop], order)
