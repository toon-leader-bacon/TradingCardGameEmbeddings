"""Stage 1 on the host: the two-step Strategy every size-changing mod's
host form follows (SizeMod: decide, then write), its decisions
(ModDecisions). The forms themselves live in ../chunk_mods/.

The planner decides every mod of a chain in turn on every peeked card
(the slot budget prices them), then writes each mod in chain order on
the admitted cards, expansions only where the budget admitted them, and
checks each written size against what was decided (the refund check).
Every mod decides before any writes, so a mod decides only on ids known
at its turn: its input cards plus the ids earlier mods will add (drawn
when they decided).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.schema.game_id import GameId
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks


@dataclass(frozen=True)
class ModDecisions:
    """One mod's choices for a segment's cards.

    added: CsrIds, one row per card: the run-wide chunk ids this mod will
        add (known when it decides; later mods read them, e.g. key
        presence). Empty rows for absent cards.
    expansion: int64 [cards]: slots this mod's expansions add net
        (ExpandFields; 0 for every other mod): the card's optional slots,
        which the slot budget may refuse.
    opened: CsrIds, one row per card: the positions, among the card's
        pointers before stage 1, of the ids this mod expands (empty rows
        for every mod but ExpandFields). Stage-1 mods only add after a
        card's own ids, so the positions hold through earlier writes.
    """

    added: CsrIds
    expansion: np.ndarray
    opened: CsrIds

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if expansion is not int64 [added rows] or
            opened has another row count."""
        if self.opened.row_count != self.added.row_count:
            raise ValueError(
                f"opened has {self.opened.row_count} rows for "
                f"{self.added.row_count} cards"
            )
        if self.expansion.dtype != np.int64 or self.expansion.shape != (
            self.added.row_count,
        ):
            raise ValueError(
                f"expansion is {self.expansion.dtype} {self.expansion.shape} "
                f"for {self.added.row_count} cards"
            )

    @classmethod
    def adding(cls, added: CsrIds) -> "ModDecisions":
        """Decisions that only add ids (no expansion).

        Inputs: added. Output: ModDecisions. Side effects: none.
        Exceptions: none.

        Example:
            >>> ModDecisions.adding(CsrIds.of_lengths(counts, ids))
        """
        rows = added.row_count
        return cls(added, np.zeros(rows, dtype=np.int64), CsrIds.empty(rows))

    @classmethod
    def opening(cls, opened: CsrIds, expansion: np.ndarray) -> "ModDecisions":
        """Decisions that only expand ids (no additions).

        Inputs: opened, expansion (as the fields). Output: ModDecisions.
        Side effects: none. Exceptions: as the constructor.

        Example:
            >>> ModDecisions.opening(opened, expansion)
        """
        return cls(CsrIds.empty(opened.row_count), expansion, opened)

    def prefix(self, cards: int) -> "ModDecisions":
        """The decisions of the first cards cards (an admitted prefix of
        the cards they were decided for).

        Inputs: cards (0 to the row count). Output: ModDecisions.
        Side effects: none. Exceptions: ValueError past the row count.

        Example:
            >>> kept = decisions.prefix(len(segment.rows))
        """
        return ModDecisions(
            self.added.prefix(cards), self.expansion[:cards], self.opened.prefix(cards)
        )


class SizeMod(Protocol):
    """A size-changing mod's host form."""

    @property
    def draws_randomly(self) -> bool:
        """False when decided gives the same decisions for any generator
        (a self-pair dojo refuses a variants chain of none that do).
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        """The base depths whose card pointers it reads from the shapes
        (checked at assembly). Inputs: none. Output: frozenset.
        Side effects: none. Exceptions: none."""
        ...

    def max_added(self, game: GameId) -> int:
        """The most ids it adds to one of game's cards, expansions aside
        (a card's widest mandatory slots, for the assembly check).

        Inputs: game. Output: int >= 0. Side effects: none.
        Exceptions: none.
        """
        ...

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        """This mod's choices for every card, given the cards' pointers
        before any stage-1 mod and the earlier mods' decisions (absent
        cards get none). Cheap: table lookups and draws, nothing written.
        Each card's choice is its own (no count shared across cards): the
        planner decides for every peeked card and keeps the decisions of
        the admitted prefix only (ModDecisions.prefix).

        Inputs: cards (the segment's kept cards at base depth), earlier
            (this chain's earlier mods' decisions, in order), shapes,
            generator (this segment's stage-1 generator).
        Output: ModDecisions over cards.
        Side effects: advances generator.
        Exceptions: ValueError if it cannot run on cards' game.
        """
        ...

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        """cards (the previous mod's written output) with decisions
        applied: added ids after each card's own, expansions only where
        expanded (bool [cards], the cards the slot budget expanded).

        Inputs: cards, decisions (this mod's, from decided), expanded,
            shapes (the frontiers an expansion writes).
        Output: HostCardChunks (a new value).
        Side effects: none. Exceptions: none.
        """
        ...
