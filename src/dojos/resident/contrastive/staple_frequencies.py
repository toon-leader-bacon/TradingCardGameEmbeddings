"""Staple subsampling for the resident deck source: each card's document
frequency over a deck table's TRAIN decks, and the keep weights a
threshold gives.

Base cards (Copper, basic lands) sit in most decks of a game, so they
fill same-deck positive pairs while saying little about the deck. The
object path (src/dojos/contrastive/staple_subsampling.py, after
word2vec's frequent-word subsampling) keeps each occurrence with
probability min(1, sqrt(t / df)), df the share of TRAIN decks holding
the card. Rolling each occurrence independently would make a deck's
size a device value, so the resident draw keeps k on the host instead:
it takes k distinct visible entries without replacement, each in
proportion to its keep weight min(1, sqrt(t / df)) (distinct_draws.py).
Staples are drawn less often, as in the object path, but a deck of
staples alone still yields a block row.

The frequencies are counted once per (deck table, holdout) and stored
in the run's TableStore (one .npz file), stamped by staple_stamp_of; the
threshold is applied when the source is built, so changing it never
recounts.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.resident.contrastive.host_spans import (
    entry_capped_blocks,
    span_positions,
)
from src.dojos.tensor_tables.deck_table import DeckTable
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split

# Bumped when the table's layout or meaning changes (rebuilds every entry)
STAPLE_FREQUENCIES_VERSION = 1


@dataclass(frozen=True, eq=False)
class StapleFrequencies:
    """Satisfies StoredTable: each card row's share of the TRAIN decks
    holding it.

    shares: float32 [card rows], in [0, 1] (0 for a card no TRAIN deck
        holds, and for the Unknown sentinel).
    deck_count: the TRAIN decks counted (>= 0).
    """

    shares: np.ndarray
    deck_count: int

    def save(self, path: Path) -> None:
        """Write the shares and count to one .npz file at path.

        Inputs: path (a file path that does not exist yet).
        Output: none. Side effects: writes path.
        Exceptions: OSError.

        Example:
            >>> frequencies.save(staging / "table")
        """
        with path.open("wb") as file:
            np.savez(file, shares=self.shares, deck_count=np.int64(self.deck_count))

    @classmethod
    def load(cls, path: Path) -> "StapleFrequencies":
        """Read a file save wrote (no pickle).

        Inputs: path. Output: StapleFrequencies.
        Side effects: reads path whole.
        Exceptions: OSError; ValueError for a file of another layout.

        Example:
            >>> StapleFrequencies.load(entry / "table").deck_count
            1289627
        """
        with path.open("rb") as file, np.load(file, allow_pickle=False) as data:
            if set(data.files) != {"shares", "deck_count"}:
                raise ValueError(f"a staple frequencies file holds {data.files}")
            shares = np.array(data["shares"])
            deck_count = int(data["deck_count"])
        shares.setflags(write=False)
        return cls(shares, deck_count)

    def keep_weights(self, threshold: float) -> np.ndarray:
        """Each card row's keep weight min(1, sqrt(threshold / share)), 1
        where the share is at most the threshold (and for unseen cards).

        Inputs: threshold (t, finite and > 0).
        Output: float32 [card rows] in (0, 1]. Side effects: none.
        Exceptions: ValueError for a threshold that is not finite and > 0.

        Example:
            >>> frequencies.keep_weights(0.25)[copper_row]   # share 1
            0.5
        """
        require_staple_threshold(threshold)
        result = np.ones_like(self.shares, dtype=np.float32)
        staples = self.shares > threshold
        result[staples] = np.sqrt(threshold / self.shares[staples])
        return result


def staple_frequencies_of(
    table: DeckTable, card_snapshot: CardSnapshot
) -> StapleFrequencies:
    """Count, for each card row, the TRAIN decks of table holding it
    (every entry, whatever its tier; entries are distinct within a deck),
    in entry-capped blocks of decks so no full-length temporary is made.

    A held-out-tier card's share also comes from TRAIN decks, where it
    is hidden; it then weights its VALIDATION and TEST draws. That leaks
    nothing: it is a sampling weight from TRAIN data, and the card is
    never drawn on TRAIN.

    Inputs: table (on any tier: reads only its host arrays),
        card_snapshot (the game's: its row count and Unknown sentinel).
    Output: StapleFrequencies.
    Side effects: none.
    Exceptions: none (no TRAIN deck gives all-zero shares).

    Example:
        >>> staple_frequencies_of(deck_table, cards).deck_count
        1289627
    """
    decks = np.asarray(table.split_decks[Split.TRAIN], dtype=np.int64)
    card_count = card_snapshot.card_count
    counts = np.zeros(card_count, dtype=np.int64)
    starts = table.host_offsets[decks]
    lengths = table.host_offsets[decks + 1] - starts

    # Each block of decks: its entries' card rows, counted
    for block in entry_capped_blocks(lengths):
        entries = span_positions(starts[block], lengths[block])
        counts += np.bincount(table.host_card_rows[entries], minlength=card_count)

    # Shares of the TRAIN decks; the sentinel is never a staple
    shares = counts.astype(np.float64) / max(len(decks), 1)
    shares[card_snapshot.unknown_index] = 0.0
    result = shares.astype(np.float32)
    result.setflags(write=False)
    return StapleFrequencies(result, len(decks))


def staple_stamp_of(table: DeckTable, holdout: HoldoutSpec) -> TableStamp:
    """The stamp of staple_frequencies_of(table, ...): the deck table's
    snapshot stamp (and its card snapshot's), the holdout (which decks
    are TRAIN), the builder's version.

    Inputs: table, holdout.
    Output: TableStamp. Side effects: none. Exceptions: none.

    Example:
        >>> staple_stamp_of(deck_table, holdout).builder_version
        1
    """
    return TableStamp(
        source_version="",
        card_snapshots={table.source.game: table.stamp.card_snapshot},
        deck_snapshots={table.source: table.stamp},
        holdout=holdout.to_json(),
        declaration="{}",
        builder_version=STAPLE_FREQUENCIES_VERSION,
    )


def require_staple_threshold(threshold: float) -> None:
    """Raise unless threshold is finite and > 0 (no subsampling is
    expressed by no threshold at all).

    Inputs: threshold. Output: none. Side effects: none.
    Exceptions: ValueError naming the value.

    Example:
        >>> require_staple_threshold(1e-3)
    """
    if not (math.isfinite(threshold) and threshold > 0):
        raise ValueError(f"staple threshold must be finite and > 0, got {threshold}")
