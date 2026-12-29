"""DeckBins: decks packed whole into fixed attention bins
(plans/archive/step_program.md, "Attention in bins").

Each bin holds BIN_WIDTH card positions. A deck of two or more cards goes
whole into one bin, first fit in the order decks are added; a single (a
deck of one) can sit in any free position, so singles are only counted
when added and take the gaps in bin order when positions are written.
Room for a batch of decks is therefore: every deck of two or more fits
first fit, and the cards in all fit the bins' positions.

First fit can waste up to half a bin (any two bins it uses hold more
than BIN_WIDTH cards between them), so bins_for_cards gives the bin
count that places any C cards in decks of at most BIN_WIDTH: with it a
step never refuses an add for the bins. Fewer bins (tighter attention)
may refuse adds the planner admitted.

Asking and recording are separate: placement_of only asks (and returns
the placement), record commits one, so a caller can make every other
check between the two and a refused batch changes nothing.
"""

from dataclasses import dataclass

import numpy as np

from src.utils.step_planning.step_input import BIN_WIDTH


def bins_for_cards(max_cards: int) -> int:
    """The bins that place any max_cards cards first fit, whatever their
    decks (each of at most BIN_WIDTH): 2 x ceil(C / BIN_WIDTH) + 1.

    Inputs: max_cards (C >= 1). Output: int. Side effects: none.
    Exceptions: none.

    Example:
        >>> bins_for_cards(1024)
        9
    """
    return 2 * -(-max_cards // BIN_WIDTH) + 1


@dataclass(frozen=True, eq=False)
class DeckPlacement:
    """Where a batch of decks would go: fill (each bin's deck cards after
    the batch, int64 [bins]), deck_bins (each deck's bin, -1 a single,
    int64 [decks]), deck_sizes (int64 [decks]), singles (the batch's),
    after (the batches recorded when it was asked: record refuses it once
    another was recorded)."""

    fill: np.ndarray
    deck_bins: np.ndarray
    deck_sizes: np.ndarray
    singles: int
    after: int


class DeckBins:
    """Which bin each deck of two or more cards sits in, and how full each
    bin is, for one step."""

    def __init__(self, bins: int) -> None:
        """Inputs: bins (>= 1). Output: none. Side effects: none.
        Exceptions: ValueError for bins < 1.

        Example:
            >>> packing = DeckBins(8)
        """
        if bins < 1:
            raise ValueError(f"a step has >= 1 bin, got {bins}")
        self._fill = np.zeros(bins, dtype=np.int64)
        self._deck_bins: list[np.ndarray] = []
        self._deck_sizes: list[np.ndarray] = []
        self._singles = 0

    def placement_of(self, deck_sizes: np.ndarray) -> DeckPlacement | None:
        """Where a batch of decks would go, after those recorded: every
        deck of two or more cards first fit into a bin, the singles
        counted. Asks only.

        Inputs: deck_sizes (int64 [decks], each in [1, BIN_WIDTH], in the
            batch's deck order).
        Output: DeckPlacement, or None if the batch does not fit.
        Side effects: none.
        Exceptions: ValueError for a deck of 0 or more than BIN_WIDTH cards.

        Example:
            >>> placement = packing.placement_of(np.array([60, 1, 1, 40]))
            >>> packing.record(placement)
        """
        # Validate inputs
        _require_deck_sizes(deck_sizes)

        # First fit on a copy of the bins' fill
        fill = self._fill.copy()
        deck_bins = np.full(len(deck_sizes), -1, dtype=np.int64)
        for index, size in enumerate(deck_sizes.tolist()):
            if size == 1:
                continue  # a single: any gap, at positions()
            bin_index = _first_fit(fill, size)
            if bin_index is None:
                return None
            fill[bin_index] += size
            deck_bins[index] = bin_index

        # Every card, singles included, needs a position
        singles = int((deck_sizes == 1).sum())
        if int(fill.sum()) + self._singles + singles > len(fill) * BIN_WIDTH:
            return None
        return DeckPlacement(
            fill, deck_bins, deck_sizes.astype(np.int64), singles, len(self._deck_sizes)
        )

    def record(self, placement: DeckPlacement) -> None:
        """Commit a placement this packing gave since its last record.

        Inputs: placement. Output: none. Side effects: the packing's state.
        Exceptions: ValueError for a placement asked before another was
            recorded (it would drop that one's cards).

        Example:
            >>> packing.record(placement)
        """
        if placement.after != len(self._deck_sizes):
            raise ValueError("the placement was asked before the last record")
        self._fill = placement.fill
        self._deck_bins.append(placement.deck_bins)
        self._deck_sizes.append(placement.deck_sizes)
        self._singles += placement.singles

    @property
    def cards(self) -> int:
        """Cards placed so far (singles included). Inputs: none.
        Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> packing.cards
            102
        """
        return int(self._fill.sum()) + self._singles

    @property
    def deck_sizes(self) -> np.ndarray:
        """Every recorded deck's size, in order (int64 [decks]).
        Inputs: none. Output: np.ndarray. Side effects: none.
        Exceptions: none.

        Example:
            >>> packing.deck_sizes.tolist()
            [60, 1, 1, 40]
        """
        return _joined(self._deck_sizes)

    @property
    def bins_used(self) -> int:
        """Bins holding any card once the singles take the gaps in bin
        order. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> packing.bins_used
            1
        """
        occupied = self._fill + _singles_by_bin(self._fill, self._singles)
        return int((occupied > 0).sum())

    def positions(self, card_count: int) -> np.ndarray:
        """Every card's bin position: each recorded deck's cards
        consecutive in its bin (decks in a bin in record order), the
        singles in the gaps in bin order, then the padding cards in the
        positions left. Cards are deck-major, so card order is deck order.

        Inputs: card_count (C, the step's maximum: padding cards get
            positions too; at most bins x BIN_WIDTH).
        Output: int32 [card_count], distinct values in [0, bins x
            BIN_WIDTH).
        Side effects: none.
        Exceptions: ValueError if card_count is below the cards recorded
            or past the bins' positions.

        Example:
            >>> packing.positions(1024)[:3].tolist()
            [0, 1, 2]
        """
        result = np.empty(card_count, dtype=np.int32)

        # Validate: room for every card, none recorded left out
        capacity = len(self._fill) * BIN_WIDTH
        if not self.cards <= card_count <= capacity:
            raise ValueError(
                f"{card_count} cards for {self.cards} recorded and {capacity} positions"
            )

        # Each deck of two or more: consecutive positions in its bin
        taken = np.zeros(capacity, dtype=bool)
        next_free = np.zeros(len(self._fill), dtype=np.int64)
        sizes, deck_bins = self.deck_sizes, _joined(self._deck_bins)
        starts = np.concatenate([[0], np.cumsum(sizes)])
        for deck, (size, bin_index) in enumerate(
            zip(sizes.tolist(), deck_bins.tolist())
        ):
            if bin_index < 0:
                continue
            first = bin_index * BIN_WIDTH + next_free[bin_index]
            result[starts[deck] : starts[deck] + size] = np.arange(first, first + size)
            taken[first : first + size] = True
            next_free[bin_index] += size

        # Singles, then padding cards, in the free positions in bin order
        free = np.flatnonzero(~taken)
        singles = starts[:-1][deck_bins < 0]  # a single's card is its deck's start
        others = np.concatenate([singles, np.arange(starts[-1], card_count)])
        result[others] = free[: len(others)]
        return result


def _first_fit(fill: np.ndarray, size: int) -> int | None:
    """The first bin with room for size more cards, or None.

    Private helper - single consumer is DeckBins.placement_of.
    Inputs: fill (int64 [bins]), size. Output: int or None.
    Side effects: none. Exceptions: none.
    """
    fits = np.flatnonzero(fill + size <= BIN_WIDTH)
    return int(fits[0]) if len(fits) else None


def _singles_by_bin(fill: np.ndarray, singles: int) -> np.ndarray:
    """How many singles each bin takes when they fill the gaps in bin
    order.

    Private helper - single consumer is DeckBins.bins_used.
    Inputs: fill (each bin's deck cards), singles. Output: int64 [bins].
    Side effects: none. Exceptions: none.
    """
    gaps = BIN_WIDTH - fill
    before = np.concatenate([[0], np.cumsum(gaps)[:-1]])
    return np.clip(singles - before, 0, gaps)


def _joined(parts: list[np.ndarray]) -> np.ndarray:
    """parts concatenated (int64; empty when none).

    Private helper - consumers DeckBins.deck_sizes and positions.
    Inputs: parts. Output: np.ndarray. Side effects: none.
    Exceptions: none.
    """
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _require_deck_sizes(deck_sizes: np.ndarray) -> None:
    """Refuse a deck of 0 cards or of more than BIN_WIDTH.

    Private helper - single consumer is DeckBins.placement_of.
    Inputs: deck_sizes. Output: none. Side effects: none.
    Exceptions: ValueError naming the widest or empty deck.
    """
    if len(deck_sizes) and (deck_sizes.min() < 1 or deck_sizes.max() > BIN_WIDTH):
        raise ValueError(
            f"decks hold 1 to {BIN_WIDTH} cards, got {int(deck_sizes.min())} to "
            f"{int(deck_sizes.max())}"
        )
