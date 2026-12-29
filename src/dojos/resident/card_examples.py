"""Serving from the step: a dojo's examples that cards already in a step
answer (plans/archive/step_program.md, component 2: serve_from_step).

CardExampleIndex maps card codes ((game index << 32) | snapshot row, as
StepCards.codes) to a window's resident examples about that card.
serve_picks chooses which examples a step serves: at most per_card per
distinct card (the popularity cap: staples are in most steps), at most
limit in all, drawn from the step's seeds, each read at the card's first
readable place in the step (the first deck added; under attention a
card's embedding depends on its deck, so a random place is a cheap
alternative if that bias shows). CardServer is what a dojo offers a
feed to serve: the index for a window and the served examples' lessons.

A served card went through the adding dojo's chains (its augmentation
and task mods, a self-pair variant's mask among them), so a served
lesson may read a card with a field masked or jittered: a harder or
shifted example, never a leak (hidden cards are never read).

v1 serves single-card metric dojos without masked fields: their example
is one card, read as itself. A masked-field dojo reads only cards masked
for it (decided 2026-12-27), and deck, pair, option and contrastive
examples are not one card, so they do not serve.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.planned_dojo import DrafterView
from src.utils.step_planning.step_builder import LessonRows
from src.utils.step_planning.step_input import StepShape


@dataclass(frozen=True, eq=False)
class CardExampleIndex:
    """codes: int64 [m], ascending; example_ids: int64 [m], codes[i]'s
    example (an example appears once; a card may own many).

    Example:
        >>> index = CardExampleIndex.of(codes_per_example, resident_ids)
    """

    codes: np.ndarray = field(repr=False)
    example_ids: np.ndarray = field(repr=False)

    @classmethod
    def of(cls, codes: np.ndarray, example_ids: np.ndarray) -> "CardExampleIndex":
        """Index examples by their card's code (negative codes, cards the
        step never holds, dropped).

        Inputs: codes (int64 [n], each example's card), example_ids
            (int64 [n], distinct). Output: CardExampleIndex.
        Side effects: none.
        Exceptions: ValueError for lengths that differ or repeated ids.

        Example:
            >>> CardExampleIndex.of(np.array([7, -1, 7]), np.array([0, 1, 2])).codes
            array([7, 7])
        """
        if codes.shape != example_ids.shape or codes.ndim != 1:
            raise ValueError(f"{codes.shape} codes for {example_ids.shape} examples")
        if len(np.unique(example_ids)) != len(example_ids):
            raise ValueError("an example is indexed once")
        known = codes >= 0
        kept_codes, kept_ids = codes[known].astype(np.int64), example_ids[known]
        order = np.argsort(kept_codes, kind="stable")
        return cls(kept_codes[order], kept_ids[order].astype(np.int64))

    def matches(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every (query, example) pair whose codes agree.

        Inputs: codes (int64 [q], query cards; -1 matches nothing).
        Output: (queries int64 [p], example_ids int64 [p]), queries
            ascending, each query's examples in index order.
        Side effects: none. Exceptions: none.

        Example:
            >>> index.matches(np.array([7, 3]))
            (array([0, 0]), array([0, 2]))
        """
        starts = np.searchsorted(self.codes, codes, side="left")
        stops = np.searchsorted(self.codes, codes, side="right")
        counts = np.where(codes >= 0, stops - starts, 0)
        queries = np.repeat(np.arange(len(codes), dtype=np.int64), counts)
        first = np.repeat(starts - np.cumsum(counts) + counts, counts)
        positions = first + np.arange(int(counts.sum()), dtype=np.int64)
        return queries, self.example_ids[positions]


@dataclass(frozen=True, eq=False)
class ServedPicks:
    """Which examples a step serves: example_ids int64 [s] and the step
    card index each reads, int32 [s], in step card order."""

    example_ids: np.ndarray
    card_indices: np.ndarray

    @property
    def count(self) -> int:
        """s. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.example_ids)


def serve_picks(
    index: CardExampleIndex,
    codes: np.ndarray,
    excluded: np.ndarray,
    limit: int,
    per_card: int,
    rng: np.random.Generator,
) -> ServedPicks:
    """The examples a step's cards serve.

    Inputs: index (the dojo's window's), codes (int64 [C], StepCards'),
        excluded (bool [C], cards not to read: hidden ones, and every
        place of a card the dojo drew),
        limit (>= 0, the most in all), per_card (>= 1, the most per
        distinct card), rng (this serve's).
    Output: ServedPicks: each distinct card (its first place not
        excluded) serves up to per_card of its examples, drawn uniformly
        without replacement; past limit, a uniform subset of limit;
        kept in step card order.
    Side effects: draws from rng.
    Exceptions: ValueError for limit < 0, per_card < 1 or excluded of
        another length.

    Example:
        >>> picks = serve_picks(index, cards.codes, own, 256, 2, rng)
    """
    # Validate inputs
    _require_serve_knobs(codes, excluded, limit, per_card)

    # Each distinct card at its first readable place, then its matches
    places = _first_places(codes, excluded)
    queries, example_ids = index.matches(codes[places])

    # The popularity cap per card, then the step's limit
    capped = _capped_per_query(queries, per_card, rng)
    kept = _subset_of(capped, limit, rng)
    result = ServedPicks(
        example_ids=example_ids[kept],
        card_indices=places[queries[kept]].astype(np.int32),
    )
    return result


class CardServer(Protocol):
    """What a dojo offers a feed to serve from the step's cards."""

    @property
    def head_shape(self) -> HeadShape:
        """The dojo's head shape: the block its served lessons go to (the
        feed refuses a server whose shape is not its writer's). Inputs:
        none. Output: HeadShape. Side effects: none. Exceptions: none."""
        ...

    def card_index(self, view: DrafterView) -> CardExampleIndex:
        """The view's resident TRAIN examples by their card.

        Inputs: view (the window's). Output: CardExampleIndex.
        Side effects: none. Exceptions: none.
        """
        ...

    def served_lessons(
        self, picks: ServedPicks, step: StepShape, head_index: int
    ) -> LessonRows:
        """picks as lessons: each reads its card index; its answer the
        example's TRAIN label.

        Inputs: picks, step (its shape: the block's R), head_index.
        Output: LessonRows, one per pick, in picks' order.
        Side effects: none. Exceptions: KeyError without a block.
        """
        ...


def _require_serve_knobs(
    codes: np.ndarray, excluded: np.ndarray, limit: int, per_card: int
) -> None:
    """Private helper - single consumer is serve_picks. Inputs: as it.
    Output: none. Side effects: none. Exceptions: ValueError."""
    if limit < 0 or per_card < 1:
        raise ValueError(
            f"serving needs limit >= 0 and per_card >= 1, got {limit}, {per_card}"
        )
    if excluded.shape != codes.shape:
        raise ValueError(f"{excluded.shape} exclusions for {codes.shape} cards")


def _first_places(codes: np.ndarray, excluded: np.ndarray) -> np.ndarray:
    """Each distinct present code's first place not excluded, ascending.

    Private helper - single consumer is serve_picks.
    Inputs: codes (int64 [C]), excluded (bool [C]). Output: int64 [d].
    Side effects: none. Exceptions: none.
    """
    readable = np.flatnonzero((codes >= 0) & ~excluded)
    _, first = np.unique(codes[readable], return_index=True)
    return np.sort(readable[first])


def _capped_per_query(
    queries: np.ndarray, per_card: int, rng: np.random.Generator
) -> np.ndarray:
    """Positions into the matches keeping at most per_card per query,
    drawn uniformly (a random key per match, ranked within its query).

    Private helper - single consumer is serve_picks.
    Inputs: queries (int64 [p], ascending), per_card, rng.
    Output: int64 positions, ascending. Side effects: draws from rng.
    Exceptions: none.
    """
    keys = rng.random(len(queries))
    order = np.lexsort((keys, queries))
    starts = np.searchsorted(queries, queries, side="left")
    ranks = np.empty(len(queries), dtype=np.int64)
    ranks[order] = np.arange(len(queries)) - starts[order]
    return np.flatnonzero(ranks < per_card)


def _subset_of(
    positions: np.ndarray, limit: int, rng: np.random.Generator
) -> np.ndarray:
    """positions whole when at most limit, else a uniform subset of limit,
    ascending.

    Private helper - single consumer is serve_picks.
    Inputs: positions (ascending), limit, rng. Output: int64, ascending.
    Side effects: draws from rng when cutting. Exceptions: none.
    """
    if len(positions) <= limit:
        return positions
    return np.sort(rng.choice(positions, size=limit, replace=False))
