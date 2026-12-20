"""Stage 1 on the host: the two-step Strategy every size-changing mod's
host form follows (PlannedMod: decide, then write), its decisions
(ModDecisions), and SizeMod, the device mod that has a host form.

The planner decides every mod of a chain in turn on the kept cards, then
applies the width clamp, then writes each mod in chain order, and
checks each written size against what was decided (the refund check).
Every mod decides before any writes, so a mod decides only on ids known
at its turn: its input cards plus the ids earlier mods will add (drawn
when they decided).
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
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
        (ExpandFields; 0 for every other mod), refused by the width clamp.
    """

    added: CsrIds
    expansion: np.ndarray

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if expansion is not int64 [added rows]."""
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
        return cls(added, np.zeros(added.row_count, dtype=np.int64))


class PlannedMod(Protocol):
    """A size-changing mod's host form."""

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        """The base depths whose card pointers it reads from the shapes
        (checked at assembly). Inputs: none. Output: frozenset.
        Side effects: none. Exceptions: none."""
        ...

    def max_added(self, game: GameId) -> int:
        """The most ids it adds to one of game's cards, expansions aside
        (for the assembly width check).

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

        Inputs: cards (the segment's kept cards at base depth), earlier
            (this chain's earlier mods' decisions, in order), shapes,
            generator (this segment's stage-1 generator).
        Output: ModDecisions over cards.
        Side effects: advances generator.
        Exceptions: ValueError if it cannot run on cards' game.
        """
        ...

    def written(
        self, cards: HostCardChunks, decisions: ModDecisions, expanded: np.ndarray
    ) -> HostCardChunks:
        """cards (the previous mod's written output) with decisions
        applied: added ids after each card's own, expansions only where
        expanded (bool [cards], the cards the clamp spared).

        Inputs: cards, decisions (this mod's, from decided), expanded.
        Output: HostCardChunks (a new value).
        Side effects: none. Exceptions: none.
        """
        ...


@runtime_checkable
class SizeMod(Protocol):
    """A stage-1 device mod with a host form."""

    def planned(self, tables: ChunkTables) -> PlannedMod:
        """Its host form over the run's tables (built once per run).

        Inputs: tables. Output: PlannedMod. Side effects: one host read
            of the tensors it needs. Exceptions: none.
        """
        ...
