"""StepPlanner: one dojo's candidate examples for a step, priced, cut to
the step's limits and written as card pointers into a bay's step
buffers. Host only; a fixed number of array operations per step (a loop
over segments, never over cards or examples).

Stage 1 runs on the kept cards (the padded layout prices rows only, so
the cut comes first): every size mod decides, the width clamp refuses
the expansions of cards that would pass W_max, then every mod writes and
each written size is checked against its decisions. Stage 2 and the
stage-3 selections come next (plans/step_planner.md, slice 2d).
"""

from dataclasses import dataclass
import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.utils.step_planning.candidates import CandidateSegment, Candidates, DrawT
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.mod_stage import ModStage
from src.utils.chunk_inputs.staged_chain import StagedChain
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.size_mods import ModDecisions, PlannedMod, SizeMod
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits


@dataclass(frozen=True)
class PlannedChain:
    """One chain-table entry's host form.

    base_depth: where its cards' pointers start (the StagedChain's).
    size_mods: its stage-1 mods' host forms, in chain order.
    """

    base_depth: FrontierDepth
    size_mods: tuple[PlannedMod, ...] = ()

    @classmethod
    def of(cls, chain: StagedChain, tables: ChunkTables) -> "PlannedChain":
        """chain's host form over the run's tables.

        Inputs: chain, tables. Output: PlannedChain.
        Side effects: none.
        Exceptions: ValueError if chain holds a stage-2 or stage-3 mod
            (their host forms land in slice 2d) or a size mod with no
            host form.

        Example:
            >>> PlannedChain.of(staged_chain_of(mods), tables)
        """
        if chain.pointer_mods or chain.vector_mods:
            raise ValueError("stage-2 and stage-3 host forms land in slice 2d")
        result: list[PlannedMod] = []
        for mod in chain.size_mods:
            if not isinstance(mod, SizeMod):
                raise ValueError(f"{type(mod).__name__} has no host form")
            result.append(mod.planned(tables))
        return cls(chain.base_depth, tuple(result))


@dataclass(frozen=True)
class StepFill:
    """What plan() put into a step: examples_kept and examples_peeked,
    cards (kept card rows, absent ones included), slots (real pointers),
    cards_clamped (cards whose expansions the width clamp refused)."""

    examples_kept: int
    examples_peeked: int
    cards: int
    slots: int
    cards_clamped: int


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
            and every depth its mods read among its card pointers), chains
            (indexed like the run's chain table), limits.
        Output: none. Side effects: none.
        Exceptions: ValueError if a chain's base depth or a depth its
            mods read is not one of shapes', or a card of some game at a
            chain's base depth plus the chain's most added ids for that
            game passes W_max (the assembly width check; expansions are
            clamped instead).
        """
        for index, chain in enumerate(chains):
            _require_chain_fits(shapes, chain, limits, index)
        self._shapes = shapes
        self._chains = chains
        self._limits = limits

    def plan(
        self,
        candidates: Candidates[DrawT],
        seeds: np.random.SeedSequence,
        into: StepBuffers,
    ) -> StepFill:
        """Price candidates, keep the longest example prefix within the
        limits and the bounds, run stage 1 on the kept cards from their
        chains' base depths, and write their pointers into into.

        Inputs: candidates (a peek), seeds (this step's: each segment's
            stage-1 generator derives from it and the segment's index,
            without spawning, so the same seeds plan the same step), into
            (a bay's buffers, this planner's limits).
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

        # Each segment's kept cards: base-depth pointers, then stage 1
        kept = tuple(segment.prefix(kept_examples) for segment in candidates.segments)
        pointers: list[HostCardChunks] = []
        clamped = 0
        for index, segment in enumerate(kept):
            chain = self._chains[segment.chain_index]
            generator = _stage_generator(seeds, index, ModStage.SIZE_CHANGING)
            cards, segment_clamped = self._stage_one(
                self._base_pointers(segment), chain, generator
            )
            pointers.append(cards)
            clamped += segment_clamped

        # Lay the step out
        into.fill(kept, pointers, self._shapes.pad_id)
        return StepFill(
            examples_kept=kept_examples,
            examples_peeked=candidates.example_count,
            cards=sum(p.card_count for p in pointers),
            slots=sum(int(p.pointers.lengths.sum()) for p in pointers),
            cards_clamped=clamped,
        )

    def _stage_one(
        self, cards: HostCardChunks, chain: PlannedChain, generator: np.random.Generator
    ) -> tuple[HostCardChunks, int]:
        """cards after chain's size mods: every mod decides in chain order,
        the width clamp refuses the expansions of cards that would pass
        W_max, then every mod writes, each written size checked against
        its decisions (less the refused expansions).

        Private helper - single consumer is plan.
        Inputs: cards (base depth), chain, generator.
        Output: (cards after stage 1, cards clamped).
        Side effects: advances generator.
        Exceptions: ValueError if a mod writes another size than it
            decided (a host form bug), or as the mods' decided.
        """
        result = cards
        decisions: list[ModDecisions] = []

        # Every mod decides, seeing the earlier mods' decisions
        for mod in chain.size_mods:
            decisions.append(
                mod.decided(cards, tuple(decisions), self._shapes, generator)
            )

        # The width clamp: a card that would pass W_max keeps no expansion
        every = np.ones(cards.card_count, dtype=bool)
        expanded = _sizes_after(cards, decisions, every)[-1] <= self._limits.max_width

        # Every mod writes; each size checked against what it decided
        expected = _sizes_after(cards, decisions, expanded)[1:]
        for mod, mod_decisions, size in zip(chain.size_mods, decisions, expected):
            result = mod.written(result, mod_decisions, expanded)
            _require_size(result, size, mod)
        return result, int((~expanded).sum())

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
        """segment's cards at its chain's base depth (absent cards, the
        Unknown row among them, have none).

        Private helper - single consumer is plan. Inputs: segment (a kept
        prefix). Output: HostCardChunks. Side effects: none.
        Exceptions: ValueError for rows outside the game (cards_of).
        """
        cards = self._shapes.cards_of(segment.game, segment.rows)
        absent = segment.absent | self._shapes.unknown_cards[cards]
        depth = self._chains[segment.chain_index].base_depth
        pointers = self._shapes.pointers_at(depth, cards)
        if absent.any():
            pointers = pointers.kept(~np.repeat(absent, pointers.lengths))
        return HostCardChunks(segment.game, pointers, absent)


def _require_chain_fits(
    shapes: ForestShapes, chain: PlannedChain, limits: StepLimits, index: int
) -> None:
    """Refuse a chain whose depths the shapes lack, or under which a
    game's widest base-depth card plus the chain's most added ids for
    that game passes W_max.

    Private helper - single consumer is StepPlanner.__init__.
    Inputs: shapes, chain, limits, index (for the message).
    Output: none. Side effects: none. Exceptions: ValueError.
    """
    if chain.base_depth not in shapes.card_pointers:
        raise ValueError(
            f"chain {index}'s base depth {chain.base_depth} is not one of the run's"
        )
    for mod in chain.size_mods:
        for depth in mod.depths_read - shapes.card_pointers.keys():
            raise ValueError(
                f"chain {index}'s {type(mod).__name__} reads depth {depth}, "
                "not one of the run's base depths"
            )
    widths = shapes.card_pointers[chain.base_depth].lengths
    for game, start in shapes.card_starts.items():
        game_widths = widths[start : start + shapes.card_counts[game]]
        widest = int(game_widths.max()) if len(game_widths) else 0
        added = sum(mod.max_added(game) for mod in chain.size_mods)
        if widest + added > limits.max_width:
            raise ValueError(
                f"a {game.value} card holds {widest} pointers at chain {index}'s "
                f"base depth and its mods add up to {added}, past W_max "
                f"{limits.max_width}"
            )


def _stage_generator(
    seeds: np.random.SeedSequence, segment: int, stage: ModStage
) -> np.random.Generator:
    """The generator of one segment's stage: seeds' entropy with the
    segment and stage appended to its spawn key (no spawning: seeds is
    not advanced, so the same seeds give the same generators). The key is
    the one seeds.spawn() would give a child's child, so seeds must never
    also be spawned from; every host stage goes through here.

    Private helper - single consumer is StepPlanner.plan.
    Inputs: seeds, segment (its index in the step), stage.
    Output: np.random.Generator. Side effects: none. Exceptions: none.
    """
    key = (*seeds.spawn_key, segment, int(stage))
    sequence = np.random.SeedSequence(
        seeds.entropy, spawn_key=key, pool_size=seeds.pool_size
    )
    return np.random.default_rng(sequence)


def _sizes_after(
    cards: HostCardChunks,
    decisions: list[ModDecisions],
    expanded: np.ndarray,
) -> list[np.ndarray]:
    """Each card's size before stage 1 and after each mod: its base
    pointers plus every decided addition so far, plus the expansions so
    far where expanded (all True, for the clamp).

    Private helper - single consumer is StepPlanner._stage_one.
    Inputs: cards, decisions (in chain order), expanded (bool [cards]).
    Output: len(decisions) + 1 int64 [cards]: the base sizes, then one
        per mod. Side effects: none.
    Exceptions: none.
    """
    result = [cards.pointers.lengths.astype(np.int64)]
    for decisions_of_mod in decisions:
        grown = decisions_of_mod.added.lengths + decisions_of_mod.expansion * expanded
        result.append(result[-1] + grown)
    return result


def _require_size(cards: HostCardChunks, expected: np.ndarray, mod: PlannedMod) -> None:
    """The refund check: refuse when a mod's written sizes are not the
    ones it decided.

    Private helper - single consumer is StepPlanner._stage_one.
    Inputs: cards (mod's output), expected (int64 [cards]), mod.
    Output: none. Side effects: none.
    Exceptions: ValueError naming the mod and the first card off.
    """
    off = np.flatnonzero(cards.pointers.lengths != expected)
    if len(off):
        card = int(off[0])
        raise ValueError(
            f"{type(mod).__name__} wrote {cards.pointers.lengths[card]} pointers "
            f"for card {card}, it decided {expected[card]}"
        )
