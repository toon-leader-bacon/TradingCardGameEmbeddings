"""StepPlanner: one dojo's candidate examples for a step, priced, cut to
the step's slot budget and written as card pointers into a bay's step
buffers. Host only; a fixed number of array operations per step (a loop
over segments, never over cards or examples).

Every peeked card is priced first: its base-depth pointers and every
size mod's decisions (plans/archive/packed_slots.md, "Mandatory and optional
slots"). The run's SlotBudgetPolicy admits a prefix of the examples and
some of their expansions; then, on the admitted cards only, every mod
writes and each written size is checked against its decisions (the
refund check). Then stage 2: each pointer mod edits ids and weights in
chain order, every card keeping its slots. Then stage 3's host half:
each vector mod's selection chooses slots for its entry of the run's
vector mod table, which the device edits under that mask
(plans/step_planner.md, "Stages 2 and 3").
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.utils.step_planning.candidates import CandidateSegment, Candidates, DrawT
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.mod_stage import ModStage
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.pointer_mods import HostPointerMod
from src.utils.step_planning.size_mods import ModDecisions, SizeMod
from src.utils.step_planning.slot_budget import Admission, SlotBudgetPolicy, SlotDemand
from src.utils.step_planning.slot_layout import PlannedSegment
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits

# The admission generator's one appended spawn key element
ADMISSION_KEY = 0


@dataclass(frozen=True)
class PlannedChain:
    """One chain-table entry's host form (built by
    chunk_mods.chain_planning.planned_chains_of).

    base_depth: where its cards' pointers start (the StagedChain's).
    size_mods: its stage-1 mods' host forms, in chain order.
    pointer_mods: its stage-2 mods' host forms, in chain order.
    vector_selections: per stage-3 mod, its host selection and its
        entry in the run's vector mod table (an index >= 0; each entry at
        most once per chain).
    """

    base_depth: FrontierDepth
    size_mods: tuple[SizeMod, ...] = ()
    pointer_mods: tuple[HostPointerMod, ...] = ()
    vector_selections: tuple[tuple[HostSelection, int], ...] = ()


@dataclass(frozen=True)
class StepFill:
    """What a plan (plan or planned_examples) put into a step.

    examples_kept, examples_peeked: the cursor advances by the first.
    examples_topped_up: of the kept, those admitted after the expansions
        (unexpanded).
    cards: kept card rows, absent ones included.
    slots: real slots after stage 2 (weight > 0).
    slots_left: the room's slots (P_max under plan) less every slot laid
        out (a weight-0 slot a stage-2 mod dimmed still takes its place).
    expansions_refused: first-pass cards whose expansions the budget
        refused.
    """

    examples_kept: int
    examples_peeked: int
    examples_topped_up: int
    cards: int
    slots: int
    slots_left: int
    expansions_refused: int


@dataclass(frozen=True, eq=False)
class PlannedExamples:
    """A peek planned against some room but not yet laid out: segments
    (each one's admitted prefix), planned (each one's cards after the host
    stages, index for index) and fill (fill.slots_left against the room)."""

    segments: tuple[CandidateSegment, ...]
    planned: tuple[PlannedSegment, ...]
    fill: StepFill


@dataclass(frozen=True, eq=False)
class _PricedSegment:
    """One peeked segment priced: its cards at base depth, the stage-1
    decisions over every one of them, and each card's mandatory and
    optional slots (SlotDemand's parts)."""

    cards: HostCardChunks
    decisions: tuple[ModDecisions, ...]
    mandatory: np.ndarray
    optional: np.ndarray


class StepPlanner:
    """Plans steps over one run's forest and chain table.

    Example:
        >>> planner = StepPlanner(shapes, chains, limits, ReservedExpansion(0.2))
        >>> fill = planner.plan(cursor.peek(planner.examples_to_peek(1)), seeds, bay)
        >>> cursor.advance(fill.examples_kept)
    """

    def __init__(
        self,
        shapes: ForestShapes,
        chains: tuple[PlannedChain, ...],
        limits: StepLimits,
        policy: SlotBudgetPolicy,
    ) -> None:
        """Inputs: shapes (the run's ForestShapes, every chain's base depth
            and every depth its mods read among its card pointers), chains
            (indexed like the run's chain table), limits, policy (how a
            step's slots are spent).
        Output: none. Side effects: none.
        Exceptions: ValueError if a chain's base depth or a depth its mods
            read is not one of shapes', or a chain names a vector mod entry
            below 0 or twice. A card too wide to plan is the callers' check
            (widest_card against example_slots), where its owner is known.
        """
        for index, chain in enumerate(chains):
            _require_chain_depths(shapes, chain, index)
            _require_vector_entries(chain, index)
        self._shapes = shapes
        self._chains = chains
        self._limits = limits
        self._policy = policy
        # The fewest vector mod entries a bay must hold: one past the highest
        self._vector_entries = _vector_entries_of(chains)
        # Per chain, its widest card's mandatory slots; the run's narrowest
        # base-depth card (the peek cap's)
        self._widest = tuple(_widest_card_of(shapes, chain) for chain in chains)
        self._narrowest = min(
            (shapes.narrowest_card(chain.base_depth) for chain in chains), default=1
        )

    @property
    def example_slots(self) -> int:
        """The slots a step's whole examples are sure of (the policy's).
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._policy.example_slots(self._limits)

    def widest_card(self, chain_index: int) -> int:
        """The most mandatory slots one card can take under a chain: a
        game's widest card at its base depth plus its mods' most added ids
        for that game, over the run's games (expansions are optional).

        Inputs: chain_index (into the chain table). Output: int >= 1.
        Side effects: none. Exceptions: IndexError outside the table.

        Example:
            >>> planner.widest_card(0) * rows <= planner.example_slots
        """
        return self._widest[chain_index]

    def examples_to_peek(
        self, min_rows_per_example: int, within: StepLimits | None = None
    ) -> int:
        """How many examples a step peeks: min(B_max // min_rows, P_max //
        (min_rows x the run's narrowest base-depth card)), at least 1, so
        a high B_max does not grow the pricing work past what P_max can
        admit.

        An absent card takes a row but no slot, so a dojo of many absent
        cards may peek fewer examples than B_max would admit (throughput
        only: the rest wait for the next step).

        Inputs: min_rows_per_example (a drafter's, >= 1), within (a room
            of at most the limits, B_max and P_max read from it; None: the
            limits). Output: int. Side effects: none.
        Exceptions: ValueError below 1.

        Example:
            >>> # narrowest card 2 slots: min(1024 // 1, 4096 // 2)
            >>> StepPlanner(shapes, chains, StepLimits(1024, 4096), policy).examples_to_peek(1)
            1024
        """
        if min_rows_per_example < 1:
            raise ValueError(f"an example holds >= 1 row, got {min_rows_per_example}")
        limits = self._limits if within is None else within
        by_cards = limits.max_cards // min_rows_per_example
        by_slots = limits.max_slots // (min_rows_per_example * self._narrowest)
        return max(1, min(by_cards, by_slots))

    def plan(
        self,
        candidates: Candidates[DrawT],
        seeds: np.random.SeedSequence,
        into: StepBuffers,
    ) -> StepFill:
        """Price every peeked card, admit the examples and expansions the
        policy spends the slots on, run stages 1 to 3's host halves on the
        admitted cards from their chains' base depths, and write them into
        into.

        Inputs: candidates (a peek), seeds (this step's: each segment's
            stage generators and the admission's derive from it without
            spawning, so the same seeds plan the same step), into (a bay's
            buffers, this planner's limits).
        Output: StepFill.
        Side effects: overwrites every field of into.
        Exceptions: ValueError if a segment's chain, game or rows are not
            the run's, min_examples cannot fit although the peek held them,
            into has other limits, too few segments or too few vector mod
            entries, or a host form writes another size than it decided or
            was given.

        Example:
            >>> fill = planner.plan(cursor.peek(planner.examples_to_peek(1)), seeds, bay)
        """
        # Validate: the buffers fit this planner
        self._require_bay(candidates, into)

        # Plan against the whole step, then lay it out
        result = self.planned_examples(candidates, seeds, self._limits)
        into.fill(result.segments, list(result.planned), self._shapes.pad_id)
        return result.fill

    @property
    def limits(self) -> StepLimits:
        """The planner's limits (B_max, P_max). Inputs: none.
        Output: StepLimits. Side effects: none. Exceptions: none."""
        return self._limits

    @property
    def shapes(self) -> ForestShapes:
        """The run's forest shapes (pad id, run-wide card indices).
        Inputs: none. Output: ForestShapes. Side effects: none.
        Exceptions: none."""
        return self._shapes

    @property
    def vector_entries(self) -> int:
        """The vector mod table entries the chains name (the highest entry
        plus one; 0 for none): what a layout's V must reach.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self._vector_entries

    def planned_examples(
        self,
        candidates: Candidates[DrawT],
        seeds: np.random.SeedSequence,
        room: StepLimits,
    ) -> PlannedExamples:
        """plan's work without the layout: price every peeked card, admit
        what the policy spends room on, and run the host stages on the
        admitted cards. plan is this against the planner's own limits,
        then the bay's layout; StepBuilder calls it once per add with the
        step's room left.

        Inputs: candidates (a peek), seeds (as plan's: a second plan into
            the same step needs seeds of its own, or it repeats the first's
            mod draws), room (the cards and slots this plan may use: at most
            the planner's limits; the policy spends its reserve of room,
            so a later add into a step reserves part of what is left).
        Output: PlannedExamples (fill.examples_kept may be 0 when nothing
            fits; fill.slots_left is against room).
        Side effects: none.
        Exceptions: ExamplesDoNotFit (a ValueError) when min_examples do
            not fit room although peeked; ValueError if a segment's chain,
            game or rows are not the run's, room passes the limits, or a
            host form writes another size than it decided or was given.

        Example:
            >>> planned = planner.planned_examples(peek, seeds, StepLimits(960, 20000))
        """
        # Validate: every segment is the run's, the room within the limits
        self._require_run_segments(candidates)
        _require_room(room, self._limits)

        # Price every peeked card: base pointers and every size mod's decisions
        priced = tuple(
            self._priced(segment, index, seeds)
            for index, segment in enumerate(candidates.segments)
        )
        demand = _demand_of(candidates, priced)

        # The policy spends the room: an example prefix and its expansions
        admission = self._policy.admitted(demand, room, _admission_generator(seeds))
        demand.require_admits(admission)

        # Each segment's admitted cards through the host stages
        kept = tuple(
            segment.prefix(admission.kept_examples) for segment in candidates.segments
        )
        expanded = _split_by_segment(admission.expanded, candidates)
        planned = tuple(
            self._planned_segment(
                segment, index, segment_priced, segment_expanded, seeds
            )
            for index, (segment, segment_priced, segment_expanded) in enumerate(
                zip(kept, priced, expanded)
            )
        )
        result = PlannedExamples(
            kept, planned, _fill_of(candidates, demand, admission, list(planned), room)
        )
        return result

    def _priced(
        self, segment: CandidateSegment, index: int, seeds: np.random.SeedSequence
    ) -> _PricedSegment:
        """One peeked segment priced: every size mod decides on all its
        cards from its stage-1 generator, and each card's mandatory slots
        (base pointers plus additions) and optional ones (expansions).

        Private helper - single consumer is planned_examples.
        Inputs: segment (as peeked), index (its place in the step), seeds.
        Output: _PricedSegment. Side effects: none (its generator is its
            own). Exceptions: ValueError as the mods' decided and
            _base_pointers.
        """
        chain = self._chains[segment.chain_index]
        cards = self._base_pointers(segment)
        decisions = self._decided(
            cards, chain, _stage_generator(seeds, index, ModStage.SIZE_CHANGING)
        )
        unexpanded = np.zeros(cards.card_count, dtype=bool)
        optional = np.zeros(cards.card_count, dtype=np.int64)
        for mod_decisions in decisions:
            optional += mod_decisions.expansion
        return _PricedSegment(
            cards=cards,
            decisions=decisions,
            mandatory=_sizes_after(cards, decisions, unexpanded)[-1],
            optional=optional,
        )

    def _planned_segment(
        self,
        segment: CandidateSegment,
        index: int,
        priced: _PricedSegment,
        expanded: np.ndarray,
        seeds: np.random.SeedSequence,
    ) -> PlannedSegment:
        """One admitted segment through every host stage: its decisions'
        prefix written (stage 1), then stage 2 and the stage-3 selections,
        each from its own generator.

        Private helper - single consumer is planned_examples.
        Inputs: segment (an admitted prefix), index, priced (the peeked
            segment's), expanded (bool, one per peeked card), seeds.
        Output: PlannedSegment.
        Side effects: none (its generators are its own).
        Exceptions: ValueError as _written and _stage_two.
        """
        chain = self._chains[segment.chain_index]
        card_count = len(segment.rows)
        decisions = tuple(d.prefix(card_count) for d in priced.decisions)
        cards = self._written(
            priced.cards.prefix(card_count), chain, decisions, expanded[:card_count]
        )
        cards = self._stage_two(
            cards, chain, _stage_generator(seeds, index, ModStage.POINTER)
        )
        selections = self._stage_three(
            cards, chain, _stage_generator(seeds, index, ModStage.VECTOR)
        )
        return PlannedSegment(cards, selections)

    def _stage_two(
        self, cards: HostCardChunks, chain: PlannedChain, generator: np.random.Generator
    ) -> HostCardChunks:
        """cards after chain's pointer mods, in chain order, each checked
        to keep every card's slots.

        Private helper - single consumer is _planned_segment.
        Inputs: cards (after stage 1), chain, generator.
        Output: HostCardChunks. Side effects: advances generator.
        Exceptions: ValueError if a mod changes a card's slot count (a
            host form bug).
        """
        result = cards
        for mod in chain.pointer_mods:
            result = mod.applied_to(result, self._shapes, generator)
            _require_size(result, cards.pointers.lengths, mod, "it was given")
        return result

    def _stage_three(
        self, cards: HostCardChunks, chain: PlannedChain, generator: np.random.Generator
    ) -> tuple[tuple[int, np.ndarray], ...]:
        """Each of chain's vector mods' chosen slots, with its table entry.

        Private helper - single consumer is _planned_segment.
        Inputs: cards (after stage 2), chain, generator.
        Output: tuple of (entry, bool [slots]), in chain order.
        Side effects: advances generator. Exceptions: none.
        """
        return tuple(
            (entry, selection.chosen(cards, self._shapes, generator))
            for selection, entry in chain.vector_selections
        )

    def _decided(
        self, cards: HostCardChunks, chain: PlannedChain, generator: np.random.Generator
    ) -> tuple[ModDecisions, ...]:
        """Every size mod of chain decides on cards in chain order, each
        seeing the earlier mods' decisions.

        Private helper - single consumer is _priced.
        Inputs: cards (base depth, every peeked card), chain, generator
            (the segment's stage-1 generator).
        Output: one ModDecisions per size mod. Side effects: advances
            generator. Exceptions: ValueError as the mods' decided.
        """
        result: list[ModDecisions] = []
        for mod in chain.size_mods:
            result.append(mod.decided(cards, tuple(result), self._shapes, generator))
        return tuple(result)

    def _written(
        self,
        cards: HostCardChunks,
        chain: PlannedChain,
        decisions: tuple[ModDecisions, ...],
        expanded: np.ndarray,
    ) -> HostCardChunks:
        """cards after chain's size mods: every mod writes its decisions in
        chain order, expansions only where expanded, each written size
        checked against its decisions (the refund check).

        Private helper - single consumer is _planned_segment.
        Inputs: cards (the admitted cards at base depth), chain, decisions
            (theirs), expanded (bool [cards], the admission's).
        Output: HostCardChunks. Side effects: none.
        Exceptions: ValueError if a mod writes another size than it
            decided (a host form bug).
        """
        result = cards
        expected = _sizes_after(cards, decisions, expanded)[1:]
        for mod, mod_decisions, size in zip(chain.size_mods, decisions, expected):
            result = mod.written(result, mod_decisions, expanded, self._shapes)
            _require_size(result, size, mod, "it decided")
        return result

    def _require_bay(self, candidates: Candidates[DrawT], into: StepBuffers) -> None:
        """Refuse buffers of other limits, too few segments or too few
        vector mod entries.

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
        if self._vector_entries > into.vector_mods:
            raise ValueError(
                f"the chains use {self._vector_entries} vector mod entries, the "
                f"buffers hold {into.vector_mods}"
            )

    def _require_run_segments(self, candidates: Candidates[DrawT]) -> None:
        """Refuse a segment whose chain or game is not the run's.

        Private helper - single consumer is planned_examples.
        Inputs: candidates. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        for segment in candidates.segments:
            if not 0 <= segment.chain_index < len(self._chains):
                raise ValueError(
                    f"chain {segment.chain_index} is not in the chain table"
                )
            if segment.game not in self._shapes.card_starts:
                raise ValueError(f"{segment.game.value} is not one of the run's games")

    def _base_pointers(self, segment: CandidateSegment) -> HostCardChunks:
        """segment's cards at its chain's base depth, every pointer at
        weight 1 (absent cards, the Unknown row among them, have none).

        Private helper - single consumer is _priced. Inputs: segment (as
        peeked). Output: HostCardChunks. Side effects: none.
        Exceptions: ValueError for rows outside the game (cards_of).
        """
        cards = self._shapes.cards_of(segment.game, segment.rows)
        absent = segment.absent | self._shapes.unknown_cards[cards]
        depth = self._chains[segment.chain_index].base_depth
        pointers = self._shapes.pointers_at(depth, cards)
        if absent.any():
            pointers = pointers.kept(~np.repeat(absent, pointers.lengths))
        return HostCardChunks.unit_weighted(segment.game, pointers, absent)


def _require_chain_depths(
    shapes: ForestShapes, chain: PlannedChain, index: int
) -> None:
    """Refuse a chain whose base depth, or a depth one of its size mods
    reads, is not one of the shapes'.

    Private helper - single consumer is StepPlanner.__init__.
    Inputs: shapes, chain, index (for the message). Output: none.
    Side effects: none. Exceptions: ValueError.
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


def _widest_card_of(shapes: ForestShapes, chain: PlannedChain) -> int:
    """The most mandatory slots one card takes under chain: over the run's
    games, a game's widest card at the base depth plus the chain's most
    added ids for that game; at least 1.

    Private helper - single consumer is StepPlanner.__init__.
    Inputs: shapes, chain (its depths checked). Output: int.
    Side effects: none. Exceptions: none.
    """
    widths = shapes.card_pointers[chain.base_depth].lengths
    result = 1
    for game, start in shapes.card_starts.items():
        game_widths = widths[start : start + shapes.card_counts[game]]
        widest = int(game_widths.max()) if len(game_widths) else 0
        added = sum(mod.max_added(game) for mod in chain.size_mods)
        result = max(result, widest + added)
    return result


def _demand_of(
    candidates: Candidates[DrawT], priced: tuple[_PricedSegment, ...]
) -> SlotDemand:
    """The peek's SlotDemand: every segment's cards in segment order, each
    tagged with its example (from the segment's example offsets).

    Private helper - single consumer is StepPlanner.planned_examples.
    Inputs: candidates, priced (one per segment, alike).
    Output: SlotDemand. Side effects: none. Exceptions: none.
    """
    examples = np.arange(candidates.example_count, dtype=np.int64)
    return SlotDemand(
        card_examples=np.concatenate(
            [
                np.repeat(examples, np.diff(segment.example_offsets))
                for segment in candidates.segments
            ]
        ),
        mandatory=np.concatenate([p.mandatory for p in priced]),
        optional=np.concatenate([p.optional for p in priced]),
        example_count=candidates.example_count,
        bounds=candidates.bounds,
    )


def _split_by_segment(
    expanded: np.ndarray, candidates: Candidates[DrawT]
) -> tuple[np.ndarray, ...]:
    """expanded (SlotDemand's order) cut back into one bool array per
    segment, each over that segment's peeked cards.

    Private helper - single consumer is StepPlanner.planned_examples.
    Inputs: expanded (bool [cards]), candidates. Output: tuple of bool
        arrays. Side effects: none. Exceptions: none.
    """
    ends = np.cumsum([len(segment.rows) for segment in candidates.segments])
    return tuple(np.split(expanded, ends[:-1]))


def _fill_of(
    candidates: Candidates[DrawT],
    demand: SlotDemand,
    admission: Admission,
    planned: list[PlannedSegment],
    limits: StepLimits,
) -> StepFill:
    """The step's StepFill: the admission's counts, the planned cards'
    rows and slots, the slots left of limits (the room planned against),
    and the first-pass cards with optional slots that were not expanded.

    Private helper - single consumer is StepPlanner.planned_examples.
    Inputs: as named. Output: StepFill. Side effects: none.
    Exceptions: none.
    """
    laid_out = sum(len(p.cards.pointers.ids) for p in planned)
    first_pass = demand.card_examples < admission.first_pass_examples
    refused = first_pass & (demand.optional > 0) & ~admission.expanded
    return StepFill(
        examples_kept=admission.kept_examples,
        examples_peeked=candidates.example_count,
        examples_topped_up=admission.kept_examples - admission.first_pass_examples,
        cards=sum(p.cards.card_count for p in planned),
        slots=sum(int(p.cards.real.sum()) for p in planned),
        slots_left=limits.max_slots - laid_out,
        expansions_refused=int(refused.sum()),
    )


def _require_room(room: StepLimits, limits: StepLimits) -> None:
    """Refuse room past the planner's limits.

    Private helper - single consumer is StepPlanner.planned_examples.
    Inputs: room, limits. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if room.max_cards > limits.max_cards or room.max_slots > limits.max_slots:
        raise ValueError(f"room {room} passes the planner's {limits}")


def _require_vector_entries(chain: PlannedChain, index: int) -> None:
    """Refuse a vector mod entry below 0, or one entry twice in a chain
    (planned_chains_of numbers a repeated edit as a second entry).

    Private helper - single consumer is StepPlanner.__init__.
    Inputs: chain, index (for the message). Output: none.
    Side effects: none. Exceptions: ValueError.
    """
    entries = [entry for _, entry in chain.vector_selections]
    if any(entry < 0 for entry in entries):
        raise ValueError(f"chain {index} names a vector mod entry below 0")
    if len(set(entries)) != len(entries):
        raise ValueError(f"chain {index} names one vector mod entry twice")


def _vector_entries_of(chains: tuple[PlannedChain, ...]) -> int:
    """One past the highest vector mod entry any chain names (0 for none).

    Private helper - single consumer is StepPlanner.__init__.
    Inputs: chains (checked by _require_vector_entries). Output: int.
    Side effects: none. Exceptions: none.
    """
    entries = [entry for chain in chains for _, entry in chain.vector_selections]
    return max(entries, default=-1) + 1


def _stage_generator(
    seeds: np.random.SeedSequence, segment: int, stage: ModStage
) -> np.random.Generator:
    """The generator of one segment's stage: seeds with (segment, stage)
    appended to its spawn key (_derived_generator).

    Private helper - consumers are StepPlanner._priced and _planned_segment.
    Inputs: seeds, segment (its index in the step), stage.
    Output: np.random.Generator. Side effects: none. Exceptions: none.
    """
    return _derived_generator(seeds, segment, int(stage))


def _admission_generator(seeds: np.random.SeedSequence) -> np.random.Generator:
    """The step's admission generator: seeds with ADMISSION_KEY appended
    (one element, where a stage generator appends two, so the two never
    meet).

    Private helper - single consumer is StepPlanner.planned_examples.
    Inputs: seeds. Output: np.random.Generator. Side effects: none.
    Exceptions: none.
    """
    return _derived_generator(seeds, ADMISSION_KEY)


def _derived_generator(
    seeds: np.random.SeedSequence, *tail: int
) -> np.random.Generator:
    """seeds' entropy with tail appended to its spawn key, without
    spawning: seeds is not advanced, so the same seeds give the same
    generators. The keys are the ones seeds.spawn() would give its
    children and their children, so seeds must never also be spawned
    from; every planner generator goes through here.

    Private helper - consumers are _stage_generator and _admission_generator.
    Inputs: seeds, tail (non-negative ints). Output: np.random.Generator.
    Side effects: none. Exceptions: none.
    """
    key = (*seeds.spawn_key, *tail)
    sequence = np.random.SeedSequence(
        seeds.entropy, spawn_key=key, pool_size=seeds.pool_size
    )
    return np.random.default_rng(sequence)


def _sizes_after(
    cards: HostCardChunks,
    decisions: Sequence[ModDecisions],
    expanded: np.ndarray,
) -> list[np.ndarray]:
    """Each card's size before stage 1 and after each mod: its base
    pointers plus every decided addition so far, plus the expansions so
    far where expanded (all False: the mandatory slots).

    Private helper - consumers are StepPlanner._priced and _written.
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


def _require_size(
    cards: HostCardChunks,
    expected: np.ndarray,
    mod: SizeMod | HostPointerMod,
    source: str,
) -> None:
    """The refund check: refuse when a mod's written sizes are not the
    ones it decided (stage 1) or not the ones it was given (stage 2).

    Private helper - consumers are StepPlanner._written and _stage_two.
    Inputs: cards (mod's output), expected (int64 [cards]), mod, source
        (where expected came from, for the message: "it decided" or "it
        was given").
    Output: none. Side effects: none.
    Exceptions: ValueError naming the mod and the first card off.
    """
    off = np.flatnonzero(cards.pointers.lengths != expected)
    if len(off):
        card = int(off[0])
        raise ValueError(
            f"{type(mod).__name__} wrote {cards.pointers.lengths[card]} pointers "
            f"for card {card}, {source} {expected[card]}"
        )
