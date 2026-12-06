"""DeckPositives: a game's main-box decks as positives. A block row is k
distinct visible entries of one deck.

On split S a deck is usable when it is one of the table's
split_decks[S] and holds at least k visible entries
(host_visible_counts[S]); the usable deck ids are this source's own
tables (SplitIds). The example on S is the deck, so every visible entry
of an S deck may be drawn, lower-tier cards included (a VALIDATION
deck's TRAIN-tier cards); cards of a higher tier than S are never
visible on S, so nothing leaks downward.

A draw takes G usable decks uniformly with replacement, then k distinct
positions in each deck's visible prefix, uniform over entries (not
weighted by copies), with Floyd's algorithm run for every deck at once
on the device: k steps, each one uniform draw per deck. The Unknown
sentinel is never visible, so never drawn. The shared DeckTable is read
through the table at each draw (its tensors move with the StageManager).
"""

import numpy as np
import torch

from src.dojos.resident.contrastive.positive_source import BlockDraw, PositiveLayout
from src.dojos.resident.contrastive.split_tensors import SplitIds
from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentFootprint
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.game_id import GameId
from src.schema.splits import Split

# Visible entries per block when marking covered rows (bounds the
# temporaries, as DeckTable's build blocks do)
_COVERAGE_BLOCK_ENTRIES = 1 << 24


class DeckPositives:
    """Satisfies PositiveSource: decks of one deck table."""

    def __init__(
        self, table: DeckTable, card_count: int, per_group: int, device: torch.device
    ) -> None:
        """Choose each split's usable decks and the rows they cover.

        Inputs: table (the game's main-box table), card_count (rows of
            the game's card snapshot), per_group (k >= 1), device.
        Output: none. Side effects: reads the table's host arrays once.
        Exceptions: ValueError for k < 1.

        Example:
            >>> DeckPositives(context.deck_tables.table_of(source), cards.card_count, 2, device)
        """
        # Validate inputs
        if per_group < 1:
            raise ValueError(f"per_group must be >= 1, got {per_group}")
        self._table = table
        self._per_group = per_group

        # Per split: the decks with at least k visible entries, and the
        # card rows their visible entries cover
        usable = {split: _usable_decks(table, split, per_group) for split in Split}
        self._decks = SplitIds(usable, device)
        self._covered = {
            split: _covered_rows(table, split, decks, card_count)
            for split, decks in usable.items()
        }

    @property
    def game(self) -> GameId:
        """See PositiveSource.

        Example:
            >>> source.game
            <GameId.MTG: 'mtg'>
        """
        return self._table.source.game

    @property
    def layout(self) -> PositiveLayout:
        """See PositiveSource: CLIQUE (any two cards of a deck).

        Example:
            >>> source.layout
            <PositiveLayout.CLIQUE: 'clique'>
        """
        return PositiveLayout.CLIQUE

    @property
    def per_group(self) -> int:
        """See PositiveSource.

        Example:
            >>> source.per_group
            2
        """
        return self._per_group

    def draw(self, split: Split, groups: int, draws: StepDraws) -> BlockDraw:
        """See PositiveSource: G usable decks with replacement, k distinct
        visible entries of each.

        Example:
            >>> source.draw(Split.TRAIN, 512, draws).rows.shape
            torch.Size([512, 2])
        """
        generator = draws.device

        # G decks, uniformly with replacement
        deck_ids = self._decks.drawn(split, groups, generator)

        # k distinct positions in each deck's visible prefix
        visible = self._table.visible_counts(split)[deck_ids].long()
        positions = _distinct_positions(visible, self._per_group, generator)

        # Positions -> entries -> card rows
        starts = self._table.offsets[deck_ids].unsqueeze(1)
        return BlockDraw(self._table.card_rows[starts + positions].long())

    def example_count(self, split: Split) -> int:
        """See PositiveSource: usable decks.

        Example:
            >>> source.example_count(Split.TRAIN)
            1289627
        """
        return self._decks.count(split)

    def card_rows_used(self, split: Split) -> np.ndarray:
        """See PositiveSource: rows in a usable deck's visible prefix.

        Example:
            >>> source.card_rows_used(Split.TRAIN).sum()
            21004
        """
        return self._covered[split]

    def deck_sources(self) -> frozenset[DeckSourceId]:
        """See PositiveSource: its one table's source.

        Example:
            >>> source.deck_sources()
            frozenset({DeckSourceId(game=<GameId.MTG: 'mtg'>, box='main')})
        """
        return frozenset({self._table.source})

    def footprint(self) -> ResidentFootprint:
        """See PositiveSource: its usable deck ids (the deck table is a
        unit of its own).

        Example:
            >>> source.footprint().train_table_bytes
            10317016
        """
        return self._decks.footprint()

    def move_to(self, tier: StageTier, parts: frozenset[DojoPart]) -> None:
        """See PositiveSource.

        Example:
            >>> source.move_to(StageTier.DEVICE, frozenset(DojoPart))
        """
        self._decks.move_to(tier, parts)


def _usable_decks(table: DeckTable, split: Split, per_group: int) -> np.ndarray:
    """split's deck ids with at least per_group visible entries.

    Private helper - single caller is DeckPositives.__init__.
    Inputs: table, split, per_group. Output: int64 [n] (ascending).
    Side effects: none. Exceptions: none.
    """
    decks = np.asarray(table.split_decks[split], dtype=np.int64)
    visible = table.host_visible_counts[split][decks]
    return decks[visible >= per_group]


def _covered_rows(
    table: DeckTable, split: Split, decks: np.ndarray, card_count: int
) -> np.ndarray:
    """Which card rows appear in the visible prefix of any of decks,
    marked in blocks of decks holding about _COVERAGE_BLOCK_ENTRIES
    visible entries (one deck alone may exceed it).

    Private helper - single caller is DeckPositives.__init__.
    Inputs: table, split, decks (int64 ids), card_count.
    Output: bool [card_count]. Side effects: none. Exceptions: none.
    """
    result = np.zeros(card_count, dtype=bool)
    card_rows = table.host_card_rows
    all_lengths = table.host_visible_counts[split][decks].astype(np.int64)

    # Block edges: where the running entry count crosses each budget
    ends = np.cumsum(all_lengths)
    budgets = np.arange(
        _COVERAGE_BLOCK_ENTRIES,
        int(ends[-1]) if len(ends) else 0,
        _COVERAGE_BLOCK_ENTRIES,
    )
    edges = np.unique(
        np.concatenate(([0], np.searchsorted(ends, budgets) + 1, [len(decks)]))
    )
    for first, last in zip(edges[:-1], edges[1:]):
        block = decks[first:last]
        starts = table.host_offsets[block]
        lengths = all_lengths[first:last]

        # Each visible entry: its deck's start plus its place in the prefix
        firsts = np.cumsum(lengths) - lengths
        places = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(
            firsts, lengths
        )
        result[card_rows[np.repeat(starts, lengths) + places]] = True
    return result


def _distinct_positions(
    counts: torch.Tensor, k: int, generator: torch.Generator
) -> torch.Tensor:
    """k distinct positions in [0, counts[g]) for every g, uniform over
    k-subsets, by Floyd's algorithm vectorized over g: for step i, with
    j = counts - k + i, draw t uniform in [0, j]; take j if t is already
    chosen, else t.

    The subset is uniform, but the order within a row is not a uniform
    permutation (later slots lean high, and entries are tier-ordered): a
    style that reads slot order (missing card, odd one out) must shuffle.

    Private helper - single caller is DeckPositives.draw.
    Inputs: counts (int64 [G], each >= k, on generator's device), k,
        generator.
    Output: int64 [G, k] on counts' device. Side effects: advances
        generator (k uniform draws of G). Exceptions: none.
    """
    result = torch.empty((counts.shape[0], k), dtype=torch.int64, device=counts.device)
    for step in range(k):
        top = counts - k + step
        uniform = torch.rand(counts.shape, generator=generator, device=counts.device)
        # floor(u (top + 1)) is in [0, top]; the clamp guards float rounding
        pick = torch.minimum((uniform * (top + 1)).long(), top)
        taken = (result[:, :step] == pick.unsqueeze(1)).any(dim=1)
        result[:, step] = torch.where(taken, top, pick)
    return result
