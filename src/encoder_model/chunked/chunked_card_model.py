"""ChunkedCardModel: a card as a weighted set of frozen chunk vectors ->
one embedding.

KeyNormalization (optional) -> ChunkReader -> EmbeddingHead ->
ContextStage. Two entry points:

- forward(batch, groups): the resident path; the batch comes from
  training's card assembler (X gathered, mods applied) and the groups
  from its order composer. The model never sees X, uuids or mods.
- embed(cards): the live path, for any card JSON: chunker -> texts ->
  FrozenChunkEncoder -> a ChunkBatch -> forward, every card a group of
  its own (the isolated view). Same contract as
  CardEmbeddingPipeline.embed (cards in, one embedding each out).

The chunker, the frozen encoder and the key registry are plain
attributes: never trained, not in state_dict (a checkpoint rebuilds them
from its spec). The normalization's buffers, the reader, the head and
the context stage are the model's state.
"""

import torch
import torch.nn as nn

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)
from src.data_refinement.card_chunking.chunkers import CardChunk, Chunker
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunk_readers import ChunkReader
from src.encoder_model.chunked.context_stages import ContextStage
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.embedding_head import EmbeddingHead
from src.encoder_model.precision import parameter_device
from src.schema.card import GenericCard


class ChunkedCardModel(nn.Module):
    """The chunked card model. A card sees the other cards of its group
    only through the context stage (none with NoContext)."""

    def __init__(
        self,
        chunker: Chunker,
        encoder: FrozenChunkEncoder,
        registry: KeyRegistry,
        normalization: KeyNormalization | None,
        reader: ChunkReader,
        head: EmbeddingHead,
        context: ContextStage,
        *,
        canonical_depth: FrontierDepth = FIELD_DEPTH,
    ) -> None:
        """Inputs: chunker and encoder (the live path's frozen input),
            registry (the run's key ids), normalization (None: none),
            reader, head, context (NoContext for the single-card model),
            canonical_depth (the base depth embed reads cards at).
        Output: none (constructor).
        Side effects: registers normalization, reader, head and context
            as submodules.
        Exceptions: ValueError if the widths do not chain (encoder.output_dim
            -> normalization's width -> reader.input_dim, reader.output_dim
            -> head.input_dim, head.output_dim -> context.input_dim), the
            normalization's rows are not the registry's length, or
            canonical_depth is 0 and the chunker has no roots.

        Example:
            >>> model = ChunkedCardModel(chunker_of(ChunkerKind.FIELD), encoder, registry,
            ...                          None, QueryChunkReader(768, 8), head,
            ...                          NoContext(head.output_dim))
        """
        super().__init__()
        # Validate: widths chain and the normalization covers the registry
        _require_chained(encoder, registry, normalization, reader, head, context)
        if canonical_depth == ROOT_DEPTH and not chunker.has_roots:
            raise ValueError(
                f"canonical depth 0 reads whole cards; the {chunker.kind.value} "
                f"chunker's cards have no root"
            )
        self.normalization = normalization
        self.reader = reader
        self.head = head
        self.context = context
        # Plain attributes: frozen, not part of the trained state
        self._chunker = chunker
        self._encoder = encoder
        self._registry = registry
        self._canonical_depth = canonical_depth

    @property
    def canonical_depth(self) -> FrontierDepth:
        """The base depth embed reads a card at (and the canonical readers
        over X). Inputs: none. Output: FrontierDepth. Side effects: none.
        Exceptions: none."""
        return self._canonical_depth

    @property
    def chunker(self) -> Chunker:
        """The live path's chunker. Inputs: none. Output: Chunker.
        Side effects: none. Exceptions: none."""
        return self._chunker

    @property
    def encoder(self) -> FrozenChunkEncoder:
        """The live path's frozen encoder (its fingerprint names the
        frozen stages). Inputs: none. Output: FrozenChunkEncoder.
        Side effects: none. Exceptions: none."""
        return self._encoder

    @property
    def registry(self) -> KeyRegistry:
        """The key ids this model reads. Inputs: none. Output: KeyRegistry.
        Side effects: none. Exceptions: none."""
        return self._registry

    @property
    def output_dim(self) -> int:
        """The embedding width D (the context stage's, equal to the
        head's). Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.context.output_dim

    def forward(self, batch: ChunkBatch, groups: CardGroups) -> torch.Tensor:
        """One embedding per card of batch, each depending only on the
        cards of its own group.

        Inputs: batch (on the model's device; width encoder.output_dim;
            key ids from this model's registry), groups (one row per
            card of batch, on its device).
        Output: float32 [batch.card_count, output_dim].
        Side effects: autograd only.
        Exceptions: ValueError if groups' card count or device differs
            from batch's (from metadata, no device read); whatever the
            stages raise.

        Example:
            >>> model(batch, CardGroups.singletons(1024, device)).shape
            torch.Size([1024, 256])
        """
        # Validate inputs: one group row per card
        _require_groups_fit(batch, groups)

        # Per-card stages, then the one stage that mixes rows
        if self.normalization is not None:
            batch = self.normalization(batch)
        embeddings = self.head(self.reader(batch))
        return self.context(embeddings, groups)

    def embed(self, cards: list[GenericCard]) -> torch.Tensor:
        """One embedding per card, same order, each independent of the
        others: the live path for any card.

        Inputs: cards (non-empty, any games; a key the registry lacks
            reads as NO_KEY).
        Output: float32 [len(cards), output_dim] on the model's device.
        Side effects: runs the frozen stages on chunk texts the encoder's
            cache lacks; the cache may keep them, except the texts of a
            card with the do-not-cache stamp (GenericCard.cacheable).
        Exceptions: ValueError if cards is empty, or the canonical depth
            is 0 and the chunker's trees have no root; TypeError for a
            non-JSON-serializable raw_content; whatever the stages raise.

        Example:
            >>> model.embed([card_a, card_b]).shape
            torch.Size([2, 256])
        """
        # Validate inputs
        if not cards:
            raise ValueError("embed needs at least one card")

        # Chunk every card at the canonical depth, then encode all their
        # texts at once; a stamped card's texts are never stored
        chunks = [
            self._chunker.frontier_chunks_of(card, self._canonical_depth)
            for card in cards
        ]
        texts = [chunk.text for card_chunks in chunks for chunk in card_chunks]
        cacheable = [
            card.cacheable
            for card, card_chunks in zip(cards, chunks)
            for _ in card_chunks
        ]
        device = parameter_device(self)
        vectors = self._encoder.encode(texts, device, cacheable=cacheable)

        # Lay the vectors out as a padded batch, then the resident path
        # with every card a group of its own
        batch = _padded_batch(cards, chunks, vectors, self._registry)
        return self.forward(batch, CardGroups.singletons(len(cards), device))


def _require_chained(
    encoder: FrozenChunkEncoder,
    registry: KeyRegistry,
    normalization: KeyNormalization | None,
    reader: ChunkReader,
    head: EmbeddingHead,
    context: ContextStage,
) -> None:
    """Raise unless the widths chain and the normalization has one row per
    registry id.

    Private helper - single consumer is ChunkedCardModel.__init__.
    Inputs: the parts. Output: none. Side effects: none.
    Exceptions: ValueError naming every mismatch.
    """
    problems: list[str] = []
    if reader.input_dim != encoder.output_dim:
        problems.append(
            f"the reader reads {reader.input_dim}-wide chunks, the encoder "
            f"makes {encoder.output_dim}"
        )
    if head.input_dim != reader.output_dim:
        problems.append(
            f"the head reads {head.input_dim}, the reader gives {reader.output_dim}"
        )
    if context.input_dim != head.output_dim:
        problems.append(
            f"the context stage reads {context.input_dim}, the head gives "
            f"{head.output_dim}"
        )
    if normalization is not None:
        if normalization.width != encoder.output_dim:
            problems.append(
                f"the normalization is {normalization.width} wide, the chunks "
                f"{encoder.output_dim}"
            )
        if normalization.key_count != len(registry):
            problems.append(
                f"the normalization has {normalization.key_count} key rows, the "
                f"registry {len(registry)} ids"
            )
    if problems:
        raise ValueError(
            "the chunked model's parts do not chain: " + "; ".join(problems)
        )


def _require_groups_fit(batch: ChunkBatch, groups: CardGroups) -> None:
    """Raise unless groups has one row per card of batch, on batch's
    device (metadata only, no device read).

    Private helper - single caller is ChunkedCardModel.forward.
    Inputs: batch, groups. Output: none. Side effects: none.
    Exceptions: ValueError naming the mismatch.
    """
    device = batch.vectors.device
    if groups.card_count != batch.card_count or groups.group_ids.device != device:
        raise ValueError(
            f"groups cover {groups.card_count} cards on {groups.group_ids.device}, "
            f"the batch has {batch.card_count} on {device}"
        )


def _padded_batch(
    cards: list[GenericCard],
    chunks: list[tuple[CardChunk, ...]],
    vectors: torch.Tensor,
    registry: KeyRegistry,
) -> ChunkBatch:
    """The cards' chunks as a ChunkBatch padded to the largest card (at
    least one slot): vectors in order, weight 1 per real chunk and 0 per
    pad, key ids from registry (NO_KEY for None or an unknown key).

    Private helper - single consumer is ChunkedCardModel.embed.
    Inputs: cards (for their games), chunks (each card's CardChunks),
        vectors ([total chunks, d], in the flattened chunk order),
        registry.
    Output: ChunkBatch on vectors' device, float32.
    Side effects: none. Exceptions: none.
    """
    device = vectors.device
    slots = max(1, max(len(card_chunks) for card_chunks in chunks))
    card_count = len(cards)

    # Each card's chunks fill its first slots, in order: one flat index
    # list, written once
    rows: list[int] = []
    columns: list[int] = []
    ids: list[int] = []
    for row, (card, card_chunks) in enumerate(zip(cards, chunks)):
        for column, chunk in enumerate(card_chunks):
            rows.append(row)
            columns.append(column)
            ids.append(registry.id_of(card.source_game, chunk.key))
    row_index = torch.tensor(rows, dtype=torch.int64, device=device)
    column_index = torch.tensor(columns, dtype=torch.int64, device=device)

    padded = torch.zeros(
        (card_count, slots, vectors.shape[1]), dtype=torch.float32, device=device
    )
    weights = torch.zeros((card_count, slots), dtype=torch.float32, device=device)
    key_ids = torch.full(
        (card_count, slots), KeyRegistry.NO_KEY, dtype=torch.int32, device=device
    )
    padded[row_index, column_index] = vectors.to(torch.float32)
    weights[row_index, column_index] = 1.0
    key_ids[row_index, column_index] = torch.tensor(
        ids, dtype=torch.int32, device=device
    )
    return ChunkBatch(padded, weights, key_ids)
