"""sample_scoring_decks: a fixed, seeded set of one split's decks from a
deck snapshot, as ScoringDecks over the snapshot's card rows.

EvaluationDeckSpec and deck_ordering_key are the one definition of "which
decks, in which order" for every deck-scoring path: the offline
`sample_evaluation_decks` (EmbeddingTable decks) imports both, so one seed
orders decks the same way everywhere.
"""

import hashlib
from dataclasses import dataclass
from typing import NamedTuple
from uuid import UUID

import numpy as np
import torch

from src.data_refinement.snapshots.deck_snapshot import DeckSnapshot
from src.evaluation.device_scoring.scoring_sets import ScoringDecks

# Decks gathered per pass over the seeded order: bounds the transient
# member arrays however large the split is
_DECK_CHUNK = 4096


@dataclass(frozen=True)
class EvaluationDeckSpec:
    """How many decks to score, and how they are chosen.

    count: decks wanted per game (fewer when it has fewer qualifying).
    seed: orders the candidates (deck_ordering_key).
    min_cards: eligible distinct known cards a deck needs (>= 2).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError if count < 1 or min_cards < 2.
    """

    count: int
    seed: int
    min_cards: int = 4

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"count must be >= 1, got {self.count}")
        if self.min_cards < 2:
            raise ValueError(f"min_cards must be >= 2, got {self.min_cards}")


def deck_ordering_key(seed: int, deck_uuid: UUID) -> bytes:
    """sha256 of f"{seed}:{deck_uuid}": a stable, seeded sort key, the
    same across box rebuilds, snapshot rebuilds and machines.

    Inputs: seed, deck_uuid. Output: 32-byte digest. Side effects: none.
    Exceptions: none.

    Example:
        >>> len(deck_ordering_key(0, UUID(int=1)))
        32
    """
    return hashlib.sha256(f"{seed}:{deck_uuid}".encode()).digest()


def sample_scoring_decks(
    snapshot: DeckSnapshot,
    deck_rows: np.ndarray,
    eligible: np.ndarray,
    spec: EvaluationDeckSpec,
) -> ScoringDecks | None:
    """Up to spec.count of deck_rows' decks, in deck_ordering_key order,
    each keeping only its eligible members and kept when at least
    spec.min_cards remain.

    Inputs: snapshot (its card_indices are the rows eligible indexes),
        deck_rows (int64, the split's deck rows, e.g.
        DeckSplitIndex.rows_of(split); the caller checks the index belongs
        to this snapshot and holdout), eligible (bool [n], n = the card
        snapshot's row count: rows a member may be), spec.
    Output: ScoringDecks on the CPU, in seeded order; None when no deck
        qualifies.
    Side effects: reads the mapped snapshot arrays.
    Exceptions: ValueError if eligible is not bool [n] or a deck row is
        outside the snapshot.

    Example:
        >>> decks = sample_scoring_decks(
        ...     snapshot, split_index.rows_of(Split.TEST), rows.visible[Split.TEST],
        ...     EvaluationDeckSpec(count=512, seed=0))
        >>> decks.deck_count
        512
    """
    result = _KeptDecks(spec.count)

    # Validate inputs: the mask fits the snapshot's rows, the decks exist
    _require_sampling_inputs(snapshot, deck_rows, eligible)

    # Rank every candidate deck once by its seeded key
    ordered = _seeded_order(snapshot, deck_rows, spec.seed)

    # Gather decks chunk by chunk in that order until enough qualify
    for start in range(0, len(ordered), _DECK_CHUNK):
        if result.full:
            break
        chunk = ordered[start : start + _DECK_CHUNK]
        result.add(_qualifying_decks(snapshot, chunk, eligible, spec.min_cards))
    return result.scoring_decks()


class _ChunkDecks(NamedTuple):
    """Private: one chunk's qualifying decks, in seeded order. sizes int64
    [k]; members int64 [sum(sizes)], deck by deck; uuids, one per deck."""

    sizes: np.ndarray
    members: np.ndarray
    uuids: tuple[UUID, ...]


class _KeptDecks:
    """Private: the decks kept so far, up to a wanted count; the one owner
    of the aligned sizes, members and uuids lists."""

    def __init__(self, wanted: int) -> None:
        """Inputs: wanted (>= 1). Output: none. Side effects: none.
        Exceptions: none."""
        self._wanted = wanted
        self._chunks: list[_ChunkDecks] = []
        self._count = 0

    @property
    def full(self) -> bool:
        """Inputs: none. Output: wanted decks are kept. Side effects: none.
        Exceptions: none."""
        return self._count >= self._wanted

    def add(self, chunk: _ChunkDecks) -> None:
        """Keep chunk's decks, in order, up to the wanted count.
        Inputs: chunk. Output: none. Side effects: appends (a prefix of)
        chunk. Exceptions: none."""
        take = min(len(chunk.uuids), self._wanted - self._count)
        if take <= 0:
            return
        member_count = int(chunk.sizes[:take].sum())
        self._chunks.append(
            _ChunkDecks(
                chunk.sizes[:take], chunk.members[:member_count], chunk.uuids[:take]
            )
        )
        self._count += take

    def scoring_decks(self) -> ScoringDecks | None:
        """Inputs: none. Output: one CSR over the kept decks, in kept
        order, on the CPU; None when none was kept. Side effects: none.
        Exceptions: none (ScoringDecks validates)."""
        if self._count == 0:
            return None
        sizes = np.concatenate([chunk.sizes for chunk in self._chunks])
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(sizes)
        members = np.concatenate([chunk.members for chunk in self._chunks])
        uuids = tuple(uuid for chunk in self._chunks for uuid in chunk.uuids)
        return ScoringDecks(
            torch.from_numpy(offsets), torch.from_numpy(members.astype(np.int64)), uuids
        )


def _require_sampling_inputs(
    snapshot: DeckSnapshot, deck_rows: np.ndarray, eligible: np.ndarray
) -> None:
    """Private helper - single consumer is sample_scoring_decks.

    Inputs: snapshot, deck_rows, eligible. Output: none.
    Side effects: none.
    Exceptions: ValueError if eligible is not bool [card rows] or a deck
        row is outside [0, snapshot.deck_count).
    """
    card_rows = snapshot.card_snapshot.card_count
    if eligible.dtype != np.bool_ or eligible.shape != (card_rows,):
        raise ValueError(
            f"eligible must be bool [{card_rows}], got {eligible.dtype} {eligible.shape}"
        )
    if len(deck_rows) and (
        deck_rows.min() < 0 or deck_rows.max() >= snapshot.deck_count
    ):
        raise ValueError(
            f"a deck row is outside the snapshot's {snapshot.deck_count} decks"
        )


def _seeded_order(
    snapshot: DeckSnapshot, deck_rows: np.ndarray, seed: int
) -> np.ndarray:
    """Private helper - single consumer is sample_scoring_decks. deck_rows
    sorted by deck_ordering_key of each deck's uuid.

    Inputs: snapshot (for the uuids), deck_rows, seed.
    Output: int64 deck rows in key order. Side effects: none.
    Exceptions: none.
    """
    uuid_bytes = snapshot.deck_uuid_bytes
    keys = [
        deck_ordering_key(seed, UUID(bytes=uuid_bytes[row].tobytes()))
        for row in deck_rows.tolist()
    ]
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return np.asarray(deck_rows, dtype=np.int64)[order]


def _qualifying_decks(
    snapshot: DeckSnapshot, chunk: np.ndarray, eligible: np.ndarray, min_cards: int
) -> _ChunkDecks:
    """Private helper - single consumer is sample_scoring_decks. The
    chunk's decks with at least min_cards eligible members, in chunk
    order, each keeping only its eligible members.

    Inputs: snapshot, chunk (deck rows, in seeded order), eligible,
        min_cards. Output: _ChunkDecks. Side effects: none.
    Exceptions: none.
    """
    offsets = snapshot.deck_offsets
    starts, stops = offsets[chunk].astype(np.int64), offsets[chunk + 1].astype(np.int64)

    # Every member slot of the chunk's decks, tagged with its deck
    lengths = stops - starts
    deck_of_slot = np.repeat(np.arange(len(chunk)), lengths)
    slot_starts = np.repeat(starts - np.cumsum(lengths) + lengths, lengths)
    slots = slot_starts + np.arange(int(lengths.sum()))
    cards = snapshot.card_indices[slots].astype(np.int64)

    # Eligible members only; decks with enough of them
    keep = eligible[cards]
    cards, deck_of_slot = cards[keep], deck_of_slot[keep]
    sizes = np.bincount(deck_of_slot, minlength=len(chunk))
    qualifying = sizes >= min_cards
    members = cards[qualifying[deck_of_slot]]
    uuids = tuple(
        UUID(bytes=snapshot.deck_uuid_bytes[row].tobytes()) for row in chunk[qualifying]
    )
    return _ChunkDecks(sizes[qualifying].astype(np.int64), members, uuids)
