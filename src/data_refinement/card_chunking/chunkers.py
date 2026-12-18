"""Chunkers: how a card becomes the chunks that each get their own vector.

A chunk is one piece of a card's text (the retrieval-augmented-generation
term: a document split into separately embedded pieces, the whole
document as one chunk being a normal case). The field chunker gives one
chunk per top-level key-value pair; the whole-card chunker gives the
card's whole text as one chunk.

The chunk snapshot builder and the model's live path both call the same
Chunker, so a checkpoint embeds a new card exactly as training saw
cards. A chunker's version names the texts it produces: changing any
card's chunk texts bumps it, which makes its snapshots stale.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.data_refinement.card_chunking.card_text import (
    MASK_TOKEN,
    field_text,
    serialize_card_to_json,
)
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.schema.card import GenericCard


@dataclass(frozen=True)
class CardChunk:
    """One chunk of a card.

    key: the top-level key the chunk holds; None for a whole-card chunk.
    text: exactly the text the encoder reads.
    """

    key: str | None
    text: str


class Chunker(ABC):
    """Strategy: one way of splitting a card into chunks. Stateless;
    chunker_of hands out one shared instance per kind."""

    @property
    @abstractmethod
    def kind(self) -> ChunkerKind:
        """Which chunker this is. Inputs: none. Output: ChunkerKind.
        Side effects: none. Exceptions: none."""

    @property
    @abstractmethod
    def version(self) -> int:
        """The version of the texts this chunker produces (stamped into
        snapshots and checkpoints). Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""

    @abstractmethod
    def chunks_of(self, card: GenericCard) -> tuple[CardChunk, ...]:
        """card's chunks, in its key order; () for an empty raw_content.

        Inputs: card. Output: tuple[CardChunk, ...].
        Side effects: none.
        Exceptions: TypeError for a non-JSON-serializable raw_content value.
        """

    def masked_chunk_of(self, key: str) -> CardChunk:
        """The chunk a field of key becomes when its value is hidden:
        `"key":"[MASK]"`, spelt exactly like a real field chunk. The same
        for every chunker (a whole-card chunker's chunks have no key, so
        nothing asks it for one).

        Inputs: key. Output: CardChunk.
        Side effects: none. Exceptions: none.

        Example:
            >>> chunker_of(ChunkerKind.FIELD).masked_chunk_of("cost").text
            '"cost":"[MASK]"'
        """
        return CardChunk(key, field_text(key, MASK_TOKEN))


class FieldChunker(Chunker):
    """One chunk per top-level key: `"key":value`, key and value encoded
    together."""

    @property
    def kind(self) -> ChunkerKind:
        """ChunkerKind.FIELD. Inputs: none. Output: ChunkerKind.
        Side effects: none. Exceptions: none."""
        return ChunkerKind.FIELD

    @property
    def version(self) -> int:
        """1. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return 1

    def chunks_of(self, card: GenericCard) -> tuple[CardChunk, ...]:
        """One chunk per top-level key of card.raw_content, in its order.

        Inputs: card. Output: tuple[CardChunk, ...] (each key set).
        Side effects: none.
        Exceptions: TypeError for a non-JSON-serializable value.

        Example:
            >>> FieldChunker().chunks_of(card)
            (CardChunk(key='name', text='"name":"Bolt"'), CardChunk(key='cost', text='"cost":1'))
        """
        return tuple(
            CardChunk(key, field_text(key, value))
            for key, value in card.raw_content.items()
        )


class WholeCardChunker(Chunker):
    """One chunk per card: its whole text (serialize_card_to_json), key
    None. The control: today's whole-card X."""

    @property
    def kind(self) -> ChunkerKind:
        """ChunkerKind.WHOLE_CARD. Inputs: none. Output: ChunkerKind.
        Side effects: none. Exceptions: none."""
        return ChunkerKind.WHOLE_CARD

    @property
    def version(self) -> int:
        """1. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return 1

    def chunks_of(self, card: GenericCard) -> tuple[CardChunk, ...]:
        """(the whole card's text,), or () for an empty raw_content.

        Inputs: card. Output: tuple of 0 or 1 CardChunk, key None.
        Side effects: none.
        Exceptions: TypeError for a non-JSON-serializable value.

        Example:
            >>> WholeCardChunker().chunks_of(card)
            (CardChunk(key=None, text='{"name":"Bolt","cost":1}'),)
        """
        if not card.raw_content:
            return ()
        return (CardChunk(None, serialize_card_to_json(card)),)


_CHUNKERS: dict[ChunkerKind, Chunker] = {
    ChunkerKind.FIELD: FieldChunker(),
    ChunkerKind.WHOLE_CARD: WholeCardChunker(),
}


def chunker_of(kind: ChunkerKind) -> Chunker:
    """The chunker of kind (one shared, stateless instance).

    Inputs: kind. Output: Chunker.
    Side effects: none. Exceptions: none (every kind has a chunker).

    Example:
        >>> chunker_of(ChunkerKind.FIELD).kind
        <ChunkerKind.FIELD: 'field'>
    """
    return _CHUNKERS[kind]
