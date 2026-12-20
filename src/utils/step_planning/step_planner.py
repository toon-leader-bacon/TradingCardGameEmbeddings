"""StepPlanner: one dojo's candidate examples for a step, priced, cut to
the step's limits and written as card pointers into a bay's step
buffers. Host only; a fixed number of array operations per step (a loop
over segments, never over cards or examples).

This slice plans base-depth pointers only; the chains' stage-1 and
stage-2 host forms and the stage-3 selections come next
(plans/step_planner.md, build step 2, slices 2c and 2d).
"""

from dataclasses import dataclass
import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.utils.step_planning.candidates import CandidateSegment, Candidates, DrawT
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits


@dataclass(frozen=True)
class PlannedChain:
    """One chain-table entry's host form. base_depth: where its cards'
    pointers start (the StagedChain's base depth)."""

    base_depth: FrontierDepth


@dataclass(frozen=True)
class StepFill:
    """What plan() put into a step: examples_kept and examples_peeked,
    cards (kept card rows, absent ones included), slots (real pointers)."""

    examples_kept: int
    examples_peeked: int
    cards: int
    slots: int


class StepPlanner:
    """Plans steps over one run's forest and chain table.

    Example:
        >>> planner = StepPlanner(shapes, (PlannedChain(FIELD_DEPTH),), limits)
        >>> fill = planner.plan(cursor.peek(limits.examples_to_peek(1)), bay)
        >>> cursor.advance(fill.examples_kept)
    """

    def __init__(
        self, shapes: ForestShapes, chains: tuple[PlannedChain, ...], limits: StepLimits
    ) -> None:
        """Inputs: shapes (the run's ForestShapes, every chain's base depth
            among its card pointers), chains (indexed like the run's chain
            table), limits.
        Output: none. Side effects: none.
        Exceptions: ValueError if a chain's base depth is not one of
            shapes', or a card at a chain's base depth is wider than
            W_max (the assembly check).
        """
        for index, chain in enumerate(chains):
            pointers = shapes.card_pointers.get(chain.base_depth)
            if pointers is None:
                raise ValueError(
                    f"chain {index}'s base depth {chain.base_depth} is not one "
                    "of the run's"
                )
            widest = int(pointers.lengths.max()) if pointers.row_count else 0
            if widest > limits.max_width:
                raise ValueError(
                    f"a card holds {widest} pointers at chain {index}'s base "
                    f"depth, past W_max {limits.max_width}"
                )
        self._shapes = shapes
        self._chains = chains
        self._limits = limits

    def plan(self, candidates: Candidates[DrawT], into: StepBuffers) -> StepFill:
        """Price candidates, keep the longest example prefix within the
        limits and the bounds, and write the kept cards' pointers at
        their chains' base depths into into.

        Inputs: candidates (a peek), into (a bay's buffers, this
            planner's limits).
        Output: StepFill.
        Side effects: overwrites every field of into.
        Exceptions: ValueError if a segment's chain, game or rows are not
            the run's, fewer than bounds.min_examples fit although the peek
            held them, or into has other limits or too few segments.

        Example:
            >>> fill = planner.plan(cursor.peek(limits.examples_to_peek(1)), bay)
        """
        # Validate: the buffers fit this planner, every segment is the run's
        self._require_fits(candidates, into)

        # Price each example (cards), cut the longest prefix that fits
        kept_examples = self._kept_examples(candidates)

        # The kept cards of each segment at its base depth, laid out
        kept = tuple(segment.prefix(kept_examples) for segment in candidates.segments)
        pointers = [self._base_pointers(segment) for segment in kept]
        into.fill(kept, pointers, self._shapes.pad_id)
        return StepFill(
            examples_kept=kept_examples,
            examples_peeked=candidates.example_count,
            cards=sum(p.card_count for p in pointers),
            slots=sum(int(p.pointers.lengths.sum()) for p in pointers),
        )

    def _require_fits(self, candidates: Candidates[DrawT], into: StepBuffers) -> None:
        """Refuse buffers of other limits or too few segments, and a
        segment whose chain or game is not the run's.

        Private helper - single consumer is plan. Inputs: candidates,
        into. Output: none. Side effects: none. Exceptions: ValueError.
        """
        if into.limits != self._limits:
            raise ValueError(
                f"the buffers are for {into.limits}, the planner {self._limits}"
            )
        if len(candidates.segments) > into.max_segments:
            raise ValueError(
                f"{len(candidates.segments)} segments, the buffers hold {into.max_segments}"
            )
        for segment in candidates.segments:
            if not 0 <= segment.chain_index < len(self._chains):
                raise ValueError(
                    f"chain {segment.chain_index} is not in the chain table"
                )
            if segment.game not in self._shapes.card_starts:
                raise ValueError(f"{segment.game.value} is not one of the run's games")

    def _kept_examples(self, candidates: Candidates[DrawT]) -> int:
        """The longest example prefix whose cards fit B_max, at most
        bounds.max_examples; refused below bounds.min_examples when the
        peek held that many (a peek shorter than min_examples is a
        cursor's end: a drafter's min_examples x min_rows must fit B_max,
        checked at assembly).

        Private helper - single consumer is plan. Inputs: candidates.
        Output: int. Side effects: none. Exceptions: ValueError.
        """
        bounds = candidates.bounds
        cards_so_far = np.cumsum(candidates.cards_per_example())
        result = int(
            np.searchsorted(cards_so_far, self._limits.max_cards, side="right")
        )
        if bounds.max_examples is not None:
            result = min(result, bounds.max_examples)
        if result < min(bounds.min_examples, candidates.example_count):
            raise ValueError(
                f"{result} examples fit B_max {self._limits.max_cards}, the "
                f"drafter needs {bounds.min_examples}"
            )
        return result

    def _base_pointers(self, segment: CandidateSegment) -> HostCardChunks:
        """segment's cards at its chain's base depth (absent cards have
        none).

        Private helper - single consumer is plan. Inputs: segment (a kept
        prefix). Output: HostCardChunks. Side effects: none.
        Exceptions: ValueError for rows outside the game (cards_of).
        """
        absent = segment.absent
        cards = self._shapes.cards_of(segment.game, segment.rows)
        depth = self._chains[segment.chain_index].base_depth
        pointers = self._shapes.pointers_at(depth, cards)
        if absent.any():
            pointers = _emptied(pointers, absent)
        return HostCardChunks(segment.game, pointers, absent)


def _emptied(pointers: CsrIds, rows: np.ndarray) -> CsrIds:
    """pointers with the given rows emptied (vectorized).

    Private helper - single consumer is StepPlanner._base_pointers.
    Inputs: pointers, rows (bool [row_count]). Output: CsrIds.
    Side effects: none. Exceptions: none.
    """
    keep = ~np.repeat(rows, pointers.lengths)
    return CsrIds.of_lengths(np.where(rows, 0, pointers.lengths), pointers.ids[keep])
