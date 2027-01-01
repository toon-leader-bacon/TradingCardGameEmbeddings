"""Resident run assembly: a parsed config -> the trainer's parts, once,
on the host.

1. Refuse whitening stats fitted under other card tiers; open every run
   game's card and chunk snapshots; build the frozen encoder and X
   (resident from here on).
2. Load the key statistics (checked against the run); build the model,
   its trained stages seeded from the plan's seed.
3. Build the dojos against a DojoBuildContext holding the run's (empty)
   DeckTables: those not derived first, then the derived ones, with the
   rows the others cover. Each dojo's deck tables are built on its first
   request.
4. Build the round scorers: the game embedding suite over the scored
   games (config scoring:), their sets moved to the device once, and
   the option novelty baselines of the option-pick metric dojos.
5. Register every head; size the fixed part (the scorers' device bytes
   included); build the StageManager over the dojos and the deck tables
   they asked for (refusing a dojo that reads a table it never asked
   for) and check every phase's window fits.
6. On CUDA, the VRAM probe (vram_probe.py): one training step at full
   shapes (the step program's with a ProgramEngine, a scoring step
   beside it: program_probe.py), measured, and the run refused when its
   peak, the
   StageManager's room and the activation reserve pass the device's
   memory.

The run's games are every game its dojos read and every scored game (a
VALIDATION-tier held-out game may be scored without a dojo).
"""

import dataclasses
import logging
from typing import Any, Mapping, NamedTuple

import numpy as np
import torch

from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.dojos.resident.dojo_building import DojoBuildContext, ResidentDojoSpec
from src.training.resident.run_teachers import RunTeachers
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.table_store import TABLE_STORE_ROOT, TableStore
from src.dojos.tensor_tables.deck_table import DeckTable, DeckTables
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.frozen_chunk_encoder import FrozenChunkEncoder
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.resident.chunked_model_spec import (
    build_chunked_model,
    build_frozen_chunk_encoder,
)
from src.data_refinement.deck_box.deck_box_catalog import MAIN_BOX, deck_box_path
from src.training.resident.checkpoint_selection import DietLossSelection
from src.training.resident.game_scoring import GameDecks, scoring_set_of
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.step_copies import SIDE_COPY_SETS
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.novelty_scoring import option_novelty_scorer_of
from src.training.resident.canonical_reading import CanonicalCardReader
from src.training.resident.round_scoring import (
    GameEmbeddingScorer,
    RoundScorer,
    RoundScoring,
)
from src.training.config_parsing.scoring_parsing import ScoringConfig
from src.training.resident.program_assembly import program_engine_of
from src.training.resident.program_engine import ProgramEngine
from src.training.resident.resident_run_config import ResidentRunConfig, StepEngineKind
from src.training.resident.resident_trainer import TrainerParts
from src.training.resident.run_chains import run_chains_of
from src.training.resident.shared_suite_building import shared_suites_of
from src.training.resident.vram_probe import (
    VramProbeReading,
    measured_vram,
    require_fits,
)
from src.training.resident.stage_manager import StageManager
from src.training.resident.transfer_stream import transfer_stream_for
from src.training.whitening_check import require_whitening_fits
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.planned_assembly import PlannedAssembler
from src.utils.step_planning.forest_shapes import forest_shapes_of
from src.utils.step_planning.slot_budget import SlotBudgetPolicy
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import StepPlanner
from src.utils.chunk_inputs.chunk_tables import ChunkTables

# Device step sets a run keeps for life: the step copies' (at most
# SideStepCopies'; InlineStepCopies keeps one) and scoring's one
DEVICE_STEP_SETS = SIDE_COPY_SETS + 1
_GIB = 2**30

logger = logging.getLogger(__name__)


class RunTables(NamedTuple):
    """A run's X and what it was built from.

    card_snapshots: every run game's. chunk_snapshots: the ones X was
    built from. encoder: the frozen stages. tables: X on the run's device.
    """

    card_snapshots: Mapping[GameId, CardSnapshot]
    chunk_snapshots: Mapping[GameId, ChunkSnapshot]
    encoder: FrozenChunkEncoder
    tables: ChunkTables


class AssembledRun(NamedTuple):
    """Everything a run trains with: the trainer's parts and the run's X,
    and the VRAM probe's reading (None off CUDA: no probe ran)."""

    parts: TrainerParts
    tables: RunTables
    vram_probe: VramProbeReading | None


def open_run_tables(config: ResidentRunConfig, shelf: CardShelf) -> RunTables:
    """Step 1 of assembly: the whitening check, the snapshots of every
    game the config's dojos read or its scoring scores, the frozen
    encoder and X. Shared with scripts/fit_key_statistics.py.

    Inputs: config, shelf (opens binders and card snapshots once).
    Output: RunTables on config.run.device.
    Side effects: reads binders and snapshots; loads the text encoder;
        encodes every chunk text not already cached.
    Exceptions: ValueError for whitening stats fitted under other card
        tiers or another text encoder; StaleSnapshotError for a missing
        or stale snapshot; FileNotFoundError.

    Example:
        >>> run_tables = open_run_tables(config, CardShelf())
    """
    model = config.model

    # Validate: whitening stats fitted for this run's card tiers
    if model.frozen.whitening_stats is not None:
        require_whitening_fits(
            model.frozen.whitening_stats, model.frozen.text_encoder, config.plan.holdout
        )

    # The run's games, their snapshots, and X
    games = _run_games(config.dojos)
    if config.scoring is not None:
        games |= config.scoring.games
    card_snapshots = {game: shelf.card_snapshot(game) for game in games}
    chunk_snapshots = _chunk_snapshots(config, card_snapshots)
    encoder = build_frozen_chunk_encoder(
        model.frozen, config.run.device, config.feature_cache
    )
    tables = ChunkTables.build(chunk_snapshots, encoder, config.run.device)
    return RunTables(card_snapshots, chunk_snapshots, encoder, tables)


def assemble_resident_run(config: ResidentRunConfig, shelf: CardShelf) -> AssembledRun:
    """Every step of assembly (module docstring).

    Inputs: config, shelf.
    Output: AssembledRun, the dojos' parts still in host memory (the
        trainer enters each phase's window).
    Side effects: as open_run_tables; seeds torch's global RNG from the
        plan's seed (model and head initialization); builds dojos; with
        scoring, opens each scored game's main deck snapshot and split
        index, reads the label parquets and copies the scoring sets to
        the device; reads each option-pick metric dojo's VALIDATION
        table (its novelty baseline); on CUDA, the VRAM probe
        (vram_probe.py: one full-shape step, the model's state cloned to
        the host and restored, the peak stats reset, the allocator's
        cache emptied; logged; with run: engine: program the probe step
        is the step program's: its graph or eager step and a scoring
        step, program_probe.py);
        with run: engine: program, the ProgramEngine
        (program_assembly.py).
    Exceptions: as open_run_tables; ValueError for key statistics that do
        not fit the run, a built dojo another than its spec's, a dojo
        whose smallest step cannot fit the step limits, a fixed part or a
        phase's window over the VRAM budget, or a scoring set that does
        not fit X; as program_engine_of (a dojo the step program cannot
        train); VramProbeError (a ValueError) when the probe step's
        peak, the StageManager's room and the activation reserve pass
        the device's memory; torch.OutOfMemoryError when the probe step
        alone does not fit; whatever a dojo's build, a label parquet or
        option_novelty_of raises.
        (ResidentTrainer refuses a selection no scorer can give.)

    Example:
        >>> run = assemble_resident_run(config, CardShelf())
        >>> trainer = ResidentTrainer(config.plan, run.parts, settings, checkpointer, listeners)
    """
    run_tables = open_run_tables(config, shelf)
    tables = run_tables.tables

    # The model, over checked statistics
    statistics = _key_statistics(config)
    mod_context = ChunkModContext.of(
        tables, run_tables.card_snapshots, config.plan.holdout, statistics
    )
    torch.manual_seed(config.plan.seed)
    model = build_chunked_model(
        config.model, run_tables.encoder, tables.registry, statistics, config.run.device
    )

    # The dojos, derived ones last, over the run's shared deck tables
    deck_tables = DeckTables(
        shelf, run_tables.card_snapshots, config.plan.holdout, config.run.device
    )
    context = DojoBuildContext(
        tables=tables,
        card_snapshots=run_tables.card_snapshots,
        regression_loss=config.regression_loss,
        metric_heads=config.metric_heads,
        holdout=config.plan.holdout,
        mod_context=mod_context,
        chains=config.chunk_mods,
        shared_suites=shared_suites_of(
            config.shared_augmentations, config.chunk_mods, mod_context
        ),
        deck_tables=deck_tables,
        table_store=TableStore(TABLE_STORE_ROOT),
        embedding_dim=model.output_dim,
        teachers=_run_teachers(config, shelf),
    )
    dojos = _built_dojos(config.dojos, context)

    # The round scorers, then heads, the StageManager and every window
    scoring = _round_scoring(config, shelf, run_tables, dojos)
    parts = _trainer_parts(
        config, model, dojos, run_tables, deck_tables.built(), scoring
    )

    # The step program's engine, when the run asks for it (the banks on
    # the device before the probe)
    if config.run.engine is StepEngineKind.PROGRAM:
        engine = program_engine_of(
            config.plan,
            model,
            dojos,
            parts.planning,
            run_tables.card_snapshots,
            config.step,
        )
        parts = dataclasses.replace(parts, engine=engine)

    # One full-shape step, measured: a run that cannot fit fails here
    reading = _probed_vram(parts, config.run.activation_reserve_bytes)
    if reading is not None:
        require_fits(reading)
    return AssembledRun(parts, run_tables, reading)


def _probed_vram(parts: TrainerParts, margin_bytes: int) -> VramProbeReading | None:
    """The VRAM probe over parts (vram_probe.py; the step program's probe
    step with a ProgramEngine, program_probe.py), logged; None off CUDA.
    Its room: the StageManager's for units (budget less fixed) and the
    trainer's DEVICE_STEP_SETS device step sets.

    Private helper - single caller is assemble_resident_run.
    Inputs: parts, margin_bytes (the activation reserve).
    Output: VramProbeReading | None.
    Side effects: as measured_vram; logs the reading.
    Exceptions: as measured_vram.
    """
    if parts.planning.assembler.device.type != "cuda":
        logger.info("VRAM probe skipped: X is not on a CUDA device")
        return None
    stage = parts.stage
    room = (
        stage.budget_bytes
        - stage.fixed_bytes
        + DEVICE_STEP_SETS * parts.planning.device_step_bytes
    )
    engine = parts.engine
    step = engine.probe_step if isinstance(engine, ProgramEngine) else None
    result = measured_vram(parts.model, parts.planning, room, margin_bytes, step)
    logger.info(
        "VRAM probe (%d cards, %d slots): peak %.2f GiB allocated, %.2f GiB "
        "reserved (from %.2f GiB); worst %.2f GiB with room %.2f GiB and margin "
        "%.2f GiB; device has %.2f GiB of %.2f GiB; budget %.2f GiB",
        parts.planning.limits.max_cards,
        parts.planning.limits.max_slots,
        result.peak_allocated / _GIB,
        result.peak_reserved / _GIB,
        result.allocated_before / _GIB,
        result.worst_bytes / _GIB,
        result.room_bytes / _GIB,
        result.margin_bytes / _GIB,
        result.available / _GIB,
        result.device_total / _GIB,
        stage.budget_bytes / _GIB,
    )
    return result


def _round_scoring(
    config: ResidentRunConfig,
    shelf: CardShelf,
    run_tables: RunTables,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
) -> RoundScoring:
    """The run's round scorers: the game embedding suite over the scored
    games (with scoring:), and the option novelty baselines of the
    option-pick metric dojos (whenever one has a baseline; data only).

    Private helper - single caller is assemble_resident_run.
    Inputs: config, shelf (deck snapshots and split indices), run_tables,
        dojos (built).
    Output: RoundScoring (no scorer: none of either).
    Side effects: opens each scored game's main deck snapshot and split
        index (when the game has a main deck box); reads label parquets;
        copies the scoring sets to the device; reads the dojos'
        VALIDATION tables.
    Exceptions: as game_scoring.scoring_set_of, GameEmbeddingScorer and
        option_novelty_scorer_of.
    """
    scorers: list[RoundScorer] = []
    if config.scoring is not None:
        scorers.append(
            _game_embedding_scorer(config.scoring, config, shelf, run_tables)
        )
    novelty = option_novelty_scorer_of(
        dojos, run_tables.card_snapshots, config.plan.holdout
    )
    if novelty is not None:
        scorers.append(novelty)
    return RoundScoring(scorers)


def _game_embedding_scorer(
    scoring: ScoringConfig,
    config: ResidentRunConfig,
    shelf: CardShelf,
    run_tables: RunTables,
) -> GameEmbeddingScorer:
    """The game embedding suite over scoring's games, each set built on
    the host and moved to X's device once.

    Private helper - single caller is _round_scoring.
    Inputs: scoring (the section), config, shelf, run_tables.
    Output: GameEmbeddingScorer. Side effects and exceptions: as
        _round_scoring's for the scoring sets.
    """
    holdout = config.plan.holdout
    device = run_tables.tables.device
    sets = []

    # Each scored game's set, built on the host, then moved once
    for game in sorted(scoring.games, key=lambda g: g.value):
        cards = run_tables.card_snapshots[game]
        decks = None
        box_path = deck_box_path(game, MAIN_BOX)
        if box_path.exists():
            snapshot = shelf.deck_snapshot(game, box_path)
            decks = GameDecks(snapshot, shelf.deck_split_index(snapshot, holdout))
        scoring_set = scoring_set_of(
            cards, holdout, decks, scoring.labels, scoring.decks
        )
        sets.append(scoring_set.moved_to(device))
    reader = CanonicalCardReader(
        run_tables.tables,
        run_tables.chunk_snapshots,
        config.model.canonical_depth,
        config.run.step_budget,
    )
    return GameEmbeddingScorer(reader, sets)


def _run_teachers(config: ResidentRunConfig, shelf: CardShelf) -> RunTeachers | None:
    """The run's named teachers, or None when the config names none.

    Private helper - single caller is assemble_resident_run.
    Inputs: config, shelf. Output: RunTeachers | None.
    Side effects: none (teachers load when a dojo asks).
    Exceptions: none.
    """
    if not config.teachers:
        return None
    return RunTeachers(shelf, config.plan.holdout, config.teachers)


def fixed_bytes_of(
    tables: ChunkTables,
    model: ChunkedCardModel,
    encoder: FrozenChunkEncoder,
    activation_reserve: int,
    scoring_bytes: int = 0,
    step_bytes: int = 0,
) -> int:
    """The always-resident bytes: X's tensors, the model's parameters and
    buffers, a gradient and two AdamW state tensors per trainable
    parameter, the frozen stages on the device, the round scorers' sets,
    the planned steps' device sets, and the activation reserve. From
    shapes, never measured.

    Inputs: tables, model, encoder, activation_reserve (bytes >= 0),
        scoring_bytes (RoundScoring.device_bytes; 0 without scoring),
        step_bytes (the device step sets'; DEVICE_STEP_SETS of them).
    Output: int. Side effects: none. Exceptions: none.

    Example:
        >>> fixed_bytes_of(tables, model, encoder, 2 * 2**30)
    """
    # X, then the model with a gradient and two AdamW states per parameter
    total = activation_reserve + scoring_bytes + step_bytes
    for chunks in tables.games.values():
        total += sum(_tensor_bytes(tensor) for tensor in chunks.device_parts.values())
    total += sum(_tensor_bytes(buffer) for buffer in model.buffers())
    total += sum(_tensor_bytes(parameter) * 4 for parameter in model.parameters())

    # The frozen stages, when they run on the run's device
    if encoder.stage_device.type == tables.device.type:
        total += encoder.stage_bytes
    return total


def _run_games(specs: tuple[ResidentDojoSpec, ...]) -> frozenset[GameId]:
    """Every game a dojo reads.

    Private helper - single caller is open_run_tables.
    Inputs: specs. Output: frozenset (non-empty for a parsed config).
    Side effects: none. Exceptions: none.
    """
    return frozenset(game for spec in specs for game in spec.games)


def _chunk_snapshots(
    config: ResidentRunConfig, card_snapshots: Mapping[GameId, CardSnapshot]
) -> dict[GameId, ChunkSnapshot]:
    """Each game's chunk snapshot under the config's chunker, opened from
    its default directory against its card snapshot.

    Private helper - single caller is open_run_tables.
    Inputs: config, card_snapshots. Output: dict by game.
    Side effects: maps files. Exceptions: StaleSnapshotError.
    """
    kind = config.model.chunker
    return {
        game: ChunkSnapshot.open(
            ChunkSnapshot.default_directory(game, kind), snapshot, chunker_of(kind)
        )
        for game, snapshot in card_snapshots.items()
    }


def _key_statistics(config: ResidentRunConfig) -> KeyStatistics | None:
    """The key statistics file the model names, loaded; None without key
    normalization. (Checked against the run by ChunkModContext.of.)

    Private helper - single caller is assemble_resident_run.
    Inputs: config. Output: KeyStatistics or None.
    Side effects: reads the file. Exceptions: FileNotFoundError,
        ValueError for a malformed file.
    """
    normalization = config.model.key_normalization
    if normalization is None:
        return None
    return KeyStatistics.load(normalization.statistics)


def _built_dojos(
    specs: tuple[ResidentDojoSpec, ...], context: DojoBuildContext
) -> dict[str, ResidentDojo[Any, Any]]:
    """Every spec built: the specs not derived against context, then the
    derived ones against context with covered_rows (the union of the
    others' card_rows_used per game and split); each checked as built.

    Private helper - single caller is assemble_resident_run.
    Inputs: specs, context (covered_rows None). Output: dict by name.
    Side effects: builds dojos. Exceptions: ValueError from
        _require_built_fits; whatever a build raises.
    """
    plain: dict[str, ResidentDojo[Any, Any]] = {}
    for spec in specs:
        if not spec.derived:
            plain[spec.name] = _checked_build(spec, context)

    # Derived dojos see the rows every other dojo covers
    derived: dict[str, ResidentDojo[Any, Any]] = {}
    derived_specs = [spec for spec in specs if spec.derived]
    if derived_specs:
        covered = _covered_rows(plain, context.tables)
        derived_context = dataclasses.replace(context, covered_rows=covered)
        for spec in derived_specs:
            derived[spec.name] = _checked_build(spec, derived_context)

    # In config order
    built = {**plain, **derived}
    return {spec.name: built[spec.name] for spec in specs}


def _require_built_fits(
    spec: ResidentDojoSpec, dojo: ResidentDojo[Any, Any], context: DojoBuildContext
) -> None:
    """Refuse a built dojo that is not its spec's (another name, another
    holdout than the run's). Whether its steps fit the step
    limits is planning_parts_of's check.

    Private helper - single caller is _built_dojos.
    Inputs: spec, dojo, context. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo and the problem.
    """
    if dojo.name != spec.name:
        raise ValueError(f"dojo spec {spec.name!r} built a dojo named {dojo.name!r}")
    if dojo.holdout != context.holdout:
        raise ValueError(
            f"dojo {spec.name!r} was built under another holdout than the run's"
        )


def _covered_rows(
    dojos: Mapping[str, ResidentDojo[Any, Any]], tables: ChunkTables
) -> dict[GameId, dict[Split, np.ndarray]]:
    """Per game and split, the union of dojos' card_rows_used (host bool
    over the game's card rows; all False where no dojo covers any).

    Private helper - single caller is _built_dojos.
    Inputs: dojos (the ones not derived), tables (row counts).
    Output: dict. Side effects: none. Exceptions: none.
    """
    result: dict[GameId, dict[Split, np.ndarray]] = {}
    for game, chunks in tables.games.items():
        result[game] = {
            split: np.zeros(chunks.card_count, dtype=bool) for split in Split
        }
    for dojo in dojos.values():
        for split in Split:
            for game, used in dojo.card_rows_used(split).items():
                result[game][split] |= used
    return result


def _trainer_parts(
    config: ResidentRunConfig,
    model: ChunkedCardModel,
    dojos: dict[str, ResidentDojo[Any, Any]],
    run_tables: RunTables,
    deck_tables: Mapping[DeckSourceId, DeckTable],
    scoring: RoundScoring,
) -> TrainerParts:
    """Register every head, build the planner parts and the StageManager, and
    check every phase's window (head reset policies and the selection are
    checked by ResidentTrainer, which every run builds).

    Private helper - single caller is assemble_resident_run.
    Inputs: config, model, dojos, run_tables, deck_tables (every table
        the dojos asked for), scoring (the round scorers). Output:
        TrainerParts.
    Side effects: creates optimizers. Exceptions: ValueError for round
        scoring whose working bytes exceed the activation reserve, a fixed
        part over the VRAM budget, a phase StageManager.check_phase
        refuses (a dojo that cannot fit alone; FixedWindow over a phase
        that does not fit), or a dojo reading a deck table it never asked
        for.
    """
    heads = HeadOptimizers()
    for name, dojo in dojos.items():
        heads.register(name, dojo.head())

    # Round scoring runs after a round's activations are freed: the reserve
    # covers the larger of the two, so scoring's peak is checked against it
    _require_scoring_fits(
        scoring, model.output_dim, config.run.activation_reserve_bytes
    )

    # The planner parts, then the StageManager, every phase's window
    # checked now rather than mid-run
    tables = run_tables.tables
    planning = planning_parts_of(
        dojos,
        run_tables,
        StepLimits(config.run.step_budget, config.run.slot_budget),
        config.run.slot_policy,
    )
    fixed = fixed_bytes_of(
        tables,
        model,
        run_tables.encoder,
        config.run.activation_reserve_bytes,
        scoring.device_bytes,
        DEVICE_STEP_SETS * planning.device_step_bytes,
    )
    stage = StageManager(
        config.run.vram_budget_bytes,
        fixed,
        dojos,
        heads,
        deck_tables,
        config.staging.policy,
        config.plan.eval_examples_per_dojo,
        stream=transfer_stream_for(tables.device),
        stage_ahead=config.staging.stage_ahead,
    )
    for phase in config.plan.phases:
        stage.check_phase(phase, config.plan.held_out_dojos)
    return TrainerParts(
        model=model,
        dojos=dojos,
        stage=stage,
        heads=heads,
        head_resets={spec.name: spec.head_reset for spec in config.dojos},
        scoring=scoring,
        selection=(
            DietLossSelection() if config.scoring is None else config.scoring.selection
        ),
        planning=planning,
    )


def planning_parts_of(
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    run_tables: RunTables,
    limits: StepLimits,
    policy: SlotBudgetPolicy,
) -> PlanningParts:
    """The planner parts of dojos: their chain table, the forest shapes at
    its base depths, the planner over them under limits and policy, and
    the device stage over X.

    Inputs: dojos (every built dojo, in config order; at least one),
        run_tables, limits (run.step_budget and run.slot_budget), policy
        (run.slot_policy).
    Output: PlanningParts.
    Side effects: builds the forest shapes (host) and the host forms.
    Exceptions: ValueError for no dojo, a dojo whose smallest step cannot
        fit (_require_examples_fit), or as StepPlanner.

    Example:
        >>> limits = StepLimits(1024, 16384)
        >>> parts = planning_parts_of(dojos, run_tables, limits, ReservedExpansion(0.2))
    """
    if not dojos:
        raise ValueError("a run plans at least one dojo")

    # The table, its host forms, the forest at its depths
    run_chains = run_chains_of(dojos)
    chains, vector_mods = planned_chains_of(run_chains.chains)
    shapes = forest_shapes_of(
        run_tables.chunk_snapshots, run_tables.tables, run_chains.base_depths
    )
    result = PlanningParts(
        chains=run_chains.indices,
        planner=StepPlanner(shapes, chains, limits, policy),
        limits=limits,
        max_segments=max(len(dojo.chains().train) for dojo in dojos.values()),
        vector_mods=len(vector_mods),
        assembler=PlannedAssembler(run_tables.tables, vector_mods),
    )
    _require_examples_fit(result, dojos)
    return result


def _require_examples_fit(
    parts: PlanningParts, dojos: Mapping[str, ResidentDojo[Any, Any]]
) -> None:
    """Refuse a dojo whose smallest step could not be planned: its
    min_examples x max_rows_per_example rows must fit B_max, and those
    rows at its chains' widest card (planner.widest_card) the slots whole
    examples are sure of (planner.example_slots).

    Private helper - single caller is planning_parts_of.
    Inputs: parts, dojos (its). Output: none.
    Side effects: builds throwaway drafters.
    Exceptions: ValueError naming the dojo, the counts and the knobs
        (run.step_budget, run.slot_budget, run.expansion_reserve).
    """
    for name, drafter in parts.drafters(dojos, 0).items():
        rows = drafter.bounds.min_examples * drafter.max_rows_per_example
        if rows > parts.limits.max_cards:
            raise ValueError(
                f"dojo {name!r}: its smallest step can take {rows} card rows, more "
                f"than run.step_budget ({parts.limits.max_cards}); raise the budget"
            )
        widest = max(
            parts.planner.widest_card(index) for index in parts.chains[name].values()
        )
        slots = rows * widest
        if slots > parts.planner.example_slots:
            raise ValueError(
                f"dojo {name!r}: its smallest step can take {rows} cards of up to "
                f"{widest} slots ({slots}), past the {parts.planner.example_slots} "
                "slots whole examples are sure of: raise run.slot_budget or lower "
                "run.expansion_reserve"
            )


def _require_scoring_fits(
    scoring: RoundScoring, width: int, activation_reserve: int
) -> None:
    """Raise unless round scoring's working bytes fit the activation
    reserve (scoring would otherwise run out of memory each swept round:
    its scalars logged as failed and no best checkpoint saved).

    Private helper - single caller is _trainer_parts.
    Inputs: scoring, width (the model's output_dim), activation_reserve
        (bytes). Output: none. Side effects: none.
    Exceptions: ValueError naming both sizes in MiB.
    """
    working = scoring.working_bytes(width)
    if working > activation_reserve:
        raise ValueError(
            f"round scoring needs about {_mib(working)} MiB of working memory, "
            f"more than run.activation_reserve_mib ({_mib(activation_reserve)}); "
            "raise the reserve or score fewer games"
        )


def _mib(byte_count: int) -> int:
    """byte_count in MiB, rounded up.

    Private helper - single caller is _require_scoring_fits.
    Inputs: byte_count (>= 0). Output: int. Side effects: none.
    Exceptions: none.
    """
    return -(-byte_count // 2**20)


def _checked_build(
    spec: ResidentDojoSpec, context: DojoBuildContext
) -> ResidentDojo[Any, Any]:
    """spec built against context, then checked (_require_built_fits).

    Private helper - single caller is _built_dojos.
    Inputs: spec, context. Output: the dojo.
    Side effects: builds the dojo. Exceptions: as _require_built_fits;
        whatever the build raises.
    """
    dojo = spec.built(context)
    _require_built_fits(spec, dojo, context)
    return dojo


def _tensor_bytes(tensor: torch.Tensor) -> int:
    """tensor's storage in bytes, from its shape and dtype.

    Private helper - single caller is fixed_bytes_of.
    Inputs: tensor. Output: int. Side effects: none. Exceptions: none.
    """
    return tensor.numel() * tensor.element_size()
