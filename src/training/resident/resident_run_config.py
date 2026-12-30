"""A resident training run's config file -> ResidentRunConfig.

YAML, read with config_document.read_config_document and --set overrides
(apply_overrides), parsed strictly: unknown and unread keys raise, every
error names its location, and combinations the config alone shows to be
wrong are refused before anything loads.

    run:
      run_directory: data/runs/resident_parity
      device: cuda
      step_budget: 1024           # B: cards per step
      log_every: 200
      vram_budget_mib: 14000
      activation_reserve_mib: 2048
      slot_budget: 16384          # P: chunk slots per step, shared by its cards
      expansion_reserve: 0.2      # share of P kept for ExpandFields (optional; default 0.2)
      planner_runway: 2           # optional: steps planned ahead (0: inline)
      engine: runway              # optional: runway (default) or program (the step program)
    seed: 0
    eval_examples_per_dojo: 2000
    holdout: {seed: 0, tier_ratios: [8, 1, 1], held_out_games: [gwent]}
    model: {...}                  # resident/README.md: the model: section
    feature_cache: {ram: {capacity_mib: 4096}}   # optional: tiers only
    chunk_mods: {jittered: [...]} # optional: named chains
    shared_augmentations: {...}   # optional: config_parsing/shared_augmentation_parsing.py
    teachers: {ppmi: {...}}       # optional: named teachers (config_parsing/teacher_parsing.py)
    dojos: [...]                  # config_parsing/resident_dojo_parsing.py
    held_out_dojos: []            # optional: scored, never trained
    phases: [...]                 # as the object config
    faults: {...}                 # optional: FaultPolicy
    regression_loss: mse          # optional
    metric_heads: {...}           # optional: config_parsing/metric_head_parsing.py
    staging: {...}                # optional: config_parsing/staging_parsing.py
    loss_weights: {...}           # optional, with baseline_floor, weight_by_baseline
    scoring: {...}                # optional: config_parsing/scoring_parsing.py
    step: {composer: {kind: reserved_shares}}  # optional, run: engine: program only (step_spec.py)
"""

import enum
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch

from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import ROOT_DEPTH
from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.dojo_building import ResidentDojoSpec
from src.dojos.resident.metric.head_capacity import (
    DEFAULT_METRIC_HEADS,
    MetricHeadCapacities,
)
from src.schema.holdout import HoldoutSpec
from src.teacher.teacher_settings import TeacherViews
from src.training.config_parsing.chunk_mod_parsing import parse_chunk_mod_chains
from src.training.config_parsing.chunked_model_parsing import parse_chunked_model
from src.training.config_parsing.config_document import ConfigDocument
from src.training.config_parsing.step_parsing import parse_step_settings
from src.training.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    construct_at,
)
from src.training.config_parsing.metric_head_parsing import parse_metric_heads
from src.training.config_parsing.model_parsing import parse_pooled_feature_cache
from src.training.config_parsing.plan_parsing import (
    parse_device,
    parse_holdout,
    parse_loss_weighting,
    parse_phase,
    parse_regression_loss,
)
from src.training.config_parsing.resident_dojo_parsing import (
    DojoSpecParser,
    parse_dojo_specs,
)
from src.training.config_parsing.scoring_parsing import ScoringConfig, parse_scoring
from src.training.config_parsing.shared_augmentation_parsing import (
    DEFAULT_SHARED_AUGMENTATIONS,
    SharedAugmentations,
    parse_shared_augmentations,
)
from src.training.config_parsing.staging_parsing import parse_staging
from src.training.config_parsing.teacher_parsing import (
    parse_named_teachers,
    require_teacher_views_fit,
)
from src.training.model_spec import FeatureCacheSpec
from src.training.plan import FaultPolicy, TrainingPlan
from src.training.resident.step_spec import DojoOrderSettings, StepMode, StepSettings
from src.training.resident.chunked_model_spec import ChunkedModelSpec
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from src.training.resident.runway import DEFAULT_PLANNER_RUNWAY
from src.utils.step_planning.slot_budget import (
    DEFAULT_EXPANSION_RESERVE,
    ReservedExpansion,
)
from src.training.resident.staging_spec import StagingSpec
from src.utils.chunk_mods.staged_chain import ChunkModSpec
from src.utils.chunk_mods.chunk_slot_mods import BorrowSource, BorrowSpec

_MIB = 2**20


class StepEngineKind(enum.Enum):
    """Which StepEngine trains the run: runway (today's path: the runway
    and each dojo's own head) or program (the step program over the
    head banks)."""

    RUNWAY = "runway"
    PROGRAM = "program"


@dataclass(frozen=True)
class RunSettings:
    """The `run:` section.

    run_directory: where the run writes (must not exist yet).
    device: the training device.
    step_budget: B_max, the card rows a step holds at most (>= 1; sized
        for the card-side cost: heads, losses, the context stage).
    slot_budget: P_max, the chunk slots a step's cards share (>= 1): the
        batch-size knob.
    slot_policy: how a step's slots are spent: ReservedExpansion of the
        section's expansion_reserve (the share of P_max kept back from
        whole examples for ExpandFields' expansions, in [0, 1); default
        0.2).
    log_every: steps between log lines (>= 1).
    vram_budget_mib: the StageManager's budget (>= 1).
    activation_reserve_mib: VRAM kept for working memory (>= 0): a training
        step's activations or a round's scoring, whichever is larger (they
        never overlap); assembly refuses scoring that does not fit.
    planner_runway: steps the planner thread plans ahead of the training
        step (>= 0; 0 plans each step on the training thread; default 2;
        the runway engine's only).
    engine: which StepEngine trains (default runway).
    """

    run_directory: Path
    device: torch.device
    step_budget: int
    log_every: int
    vram_budget_mib: int
    activation_reserve_mib: int
    slot_budget: int
    slot_policy: ReservedExpansion = ReservedExpansion(DEFAULT_EXPANSION_RESERVE)
    planner_runway: int = DEFAULT_PLANNER_RUNWAY
    engine: StepEngineKind = StepEngineKind.RUNWAY

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the first out-of-range field."""
        minimums = {
            "step_budget": 1,
            "log_every": 1,
            "vram_budget_mib": 1,
            "activation_reserve_mib": 0,
            "slot_budget": 1,
            "planner_runway": 0,
        }
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}, got {value}")

    @property
    def vram_budget_bytes(self) -> int:
        """The budget in bytes. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self.vram_budget_mib * _MIB

    @property
    def activation_reserve_bytes(self) -> int:
        """The reserve in bytes. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self.activation_reserve_mib * _MIB


@dataclass(frozen=True, eq=False)
class ResidentRunConfig:
    """A parsed resident run config.

    run: the run: section. plan: phases, holdout, held-out dojos, seed,
        eval cap, faults, loss weighting (the object trainer's type).
    model: the chunked model's spec. feature_cache: the frozen stages'
        cache (pooled, fp16), or None.
    regression_loss: for metric dojos. chunk_mods: the named chains.
    dojos: every dojo's spec, in config order (names unique; every name a
        phase or held_out_dojos uses is one of them).
    staging: the staging policy and sweeps (defaults when absent).
    teachers: the named teachers (teacher neighbour dojos name one);
        empty when the config has no teachers: section.
    scoring: round scoring and checkpoint selection; None (no scoring:
        section): no round scoring, the best chosen by the diet loss.
    shared_augmentations: which chains the shared suites are (defaults:
        each game's built-in suite, no every-card suite).
    step: the step program's composer (default one_dojo; anything else
        only with run: engine: program).
    metric_heads: the metric dojos' task head capacities (default:
        today's heads).
    """

    run: RunSettings
    plan: TrainingPlan
    model: ChunkedModelSpec
    feature_cache: FeatureCacheSpec | None
    regression_loss: RegressionLossKind
    chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]]
    dojos: tuple[ResidentDojoSpec, ...]
    staging: StagingSpec
    teachers: Mapping[str, TeacherViews]
    scoring: ScoringConfig | None = None
    shared_augmentations: SharedAugmentations = DEFAULT_SHARED_AUGMENTATIONS
    step: StepSettings = StepSettings()
    metric_heads: MetricHeadCapacities = DEFAULT_METRIC_HEADS


def parse_resident_run_config(
    document: ConfigDocument, kinds: Mapping[str, DojoSpecParser] = RESIDENT_DOJO_KINDS
) -> ResidentRunConfig:
    """A raw resident config document -> ResidentRunConfig.

    A phase without a dojos key trains every dojo that is not held out.

    Inputs: document (read_config_document's), kinds (the dojo catalog;
        tests pass their own).
    Output: ResidentRunConfig.
    Side effects: none (no file is opened).
    Exceptions: ValueError naming the location for a missing, unknown or
        unread key, a bad value, an unknown dojo kind, a repeated dojo
        name, a phase or held_out_dojos name that is no dojo, a dojo's
        augmentation or shared suite chain that is not in chunk_mods, a
        chain with a same_game borrow on a held-out game's segments,
        or a sweep cap below eval_examples_per_dojo.

    Example:
        >>> config = parse_resident_run_config(read_config_document(path))
        >>> config.run.step_budget
        1024
    """
    top = ConfigSection(document, "config")

    # The dojos and the chains they name
    chunk_mods = parse_chunk_mod_chains(top.optional_section("chunk_mods"))
    dojos = parse_dojo_specs(top.required_section_list("dojos"), kinds)
    holdout = parse_holdout(top.required_section("holdout"))
    shared = parse_shared_augmentations(top.optional_section("shared_augmentations"))
    _require_known_chains(dojos, chunk_mods, top.location_of("dojos"))
    _require_known_shared_chains(
        shared, chunk_mods, top.location_of("shared_augmentations")
    )
    _require_lendable_borrows(dojos, chunk_mods, shared, holdout)

    # The plan, over those dojos
    plan = _parse_plan(top, dojos, holdout)

    # Everything around it
    run = _parse_run_settings(top.required_section("run"))
    model = parse_chunked_model(top.required_section("model"))
    _require_rooted_whole_cards(dojos, model, top.location_of("dojos"))
    feature_cache = None
    if top.has("feature_cache"):
        feature_cache = parse_pooled_feature_cache(
            top.required_section("feature_cache")
        )
    regression_loss = parse_regression_loss(top)
    metric_heads = parse_metric_heads(top.optional_section("metric_heads"))
    staging = parse_staging(top.optional_section("staging"))
    _require_sweep_covers_subset(staging, plan, top.location_of("staging"))
    teachers = _parse_teachers(top, holdout)
    _require_known_teachers(dojos, teachers, top.location_of("dojos"))
    dojo_games = frozenset(game for spec in dojos for game in spec.games)
    scoring = parse_scoring(top, dojo_games, holdout)
    step = parse_step_settings(top.optional_section("step"))
    _require_program_composer(step, run, top.location_of("step"))
    top.reject_unread_keys()
    return ResidentRunConfig(
        run,
        plan,
        model,
        feature_cache,
        regression_loss,
        chunk_mods,
        dojos,
        staging,
        teachers,
        scoring,
        shared,
        step,
        metric_heads,
    )


def _require_program_composer(step: StepSettings, run: RunSettings, where: str) -> None:
    """Refuse a composer other than one_dojo, graph mode or padded head
    banks, unless run: engine: program (the runway trains one eager dojo a
    step, over its own head).

    Private helper - single caller is parse_resident_run_config.
    Inputs: step, run, where. Output: none. Side effects: none.
    Exceptions: ValueError naming where.
    """
    if run.engine is StepEngineKind.PROGRAM:
        return
    if not isinstance(step.composer, DojoOrderSettings):
        raise ValueError(f"{where}.composer: mixed steps need run: engine: program")
    if step.mode is not StepMode.EAGER:
        raise ValueError(f"{where}.mode: graph mode needs run: engine: program")
    if step.pad_head_banks:
        raise ValueError(
            f"{where}.pad_head_banks: head banks need run: engine: program"
        )


def _require_rooted_whole_cards(
    dojos: tuple[ResidentDojoSpec, ...], model: ChunkedModelSpec, where: str
) -> None:
    """Raise unless a dojo, or the model's canonical reader, reads at
    depth 0 only under a chunker whose trees have a root. Any other base
    depth is served (deeper ones tested end to end in the planner's
    resident-matches-live tests).

    Private helper - single caller is parse_resident_run_config.
    Inputs: dojos, model, where (the dojos list's location).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo (or the model) and its depth.
    """
    has_roots = chunker_of(model.chunker).has_roots
    depths = [(f"dojo {spec.name!r}", spec.base_depth) for spec in dojos]
    depths.append(("model.canonical_depth", model.canonical_depth))
    for name, depth in depths:
        if depth == ROOT_DEPTH and not has_roots:
            raise ValueError(
                f"{where}: {name} reads whole cards (depth 0), but the "
                f"{model.chunker.value} chunker's cards have no root; use chunker tree"
            )


def _require_sweep_covers_subset(
    staging: StagingSpec, plan: TrainingPlan, where: str
) -> None:
    """Raise unless the sweep's cap (examples_per_dojo; None: every
    example) is at least eval_examples_per_dojo: a sweep scores each
    dojo's fixed subset as one range, as the resident validation does.

    Private helper - single caller is parse_resident_run_config.
    Inputs: staging, plan, where (the staging section's location).
    Output: none. Side effects: none.
    Exceptions: ValueError naming both sizes.
    """
    cap = staging.sweep.examples_per_dojo
    if cap is not None and cap < plan.eval_examples_per_dojo:
        raise ValueError(
            f"{where}: sweep examples_per_dojo ({cap}) must be at least "
            f"eval_examples_per_dojo ({plan.eval_examples_per_dojo}): a sweep "
            "scores every dojo's fixed subset"
        )


def _parse_teachers(
    top: ConfigSection, holdout: HoldoutSpec
) -> Mapping[str, TeacherViews]:
    """The optional teachers: section, each teacher checked against the
    holdout (require_teacher_views_fit).

    Private helper - single caller is parse_resident_run_config.
    Inputs: top, holdout. Output: name -> TeacherViews.
    Side effects: marks keys read.
    Exceptions: ValueError naming the teacher's location.
    """
    section = top.optional_section("teachers")
    result = parse_named_teachers(section)
    for name, views in result.items():
        require_teacher_views_fit(views, holdout, section.location_of(name))
    return result


def _require_known_teachers(
    dojos: tuple[ResidentDojoSpec, ...],
    teachers: Mapping[str, TeacherViews],
    where: str,
) -> None:
    """Raise unless every teacher neighbour dojo names a teachers: entry
    that builds its game (before anything loads).

    Private helper - single caller is parse_resident_run_config.
    Inputs: dojos, teachers, where (the dojos' location).
    Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo and its teacher.
    """
    for spec in dojos:
        if not isinstance(spec, ContrastiveDojoSpec):
            continue
        positives = spec.positives
        if not isinstance(positives, TeacherNeighbourPositivesSpec):
            continue
        views = teachers.get(positives.teacher)
        if views is None:
            raise ValueError(
                f"{where}: dojo {spec.name!r} names teacher {positives.teacher!r}, "
                f"not in teachers {sorted(teachers)}"
            )
        if spec.game not in views.games:
            raise ValueError(
                f"{where}: dojo {spec.name!r}: teacher {positives.teacher!r} builds "
                f"no {spec.game.value} teacher"
            )


def _parse_plan(
    top: ConfigSection, dojos: tuple[ResidentDojoSpec, ...], holdout: HoldoutSpec
) -> TrainingPlan:
    """seed, eval_examples_per_dojo, held_out_dojos, phases, faults and the
    loss weighting keys -> TrainingPlan over dojos.

    Private helper - single caller is parse_resident_run_config.
    Inputs: top, dojos (every dojo's spec), holdout.
    Output: TrainingPlan. Side effects: marks keys read.
    Exceptions: ValueError for a name that is no dojo, or what
        TrainingPlan, Phase and the shared parsers refuse.
    """
    names = tuple(spec.name for spec in dojos)
    held_out = top.optional_str_list("held_out_dojos")
    _require_dojo_names(held_out, names, top.location_of("held_out_dojos"))
    trainable = tuple(name for name in names if name not in held_out)

    # Phases default to every trainable dojo; each name must be a dojo
    phases = []
    for index, section in enumerate(top.required_section_list("phases")):
        phase = parse_phase(section, trainable)
        _require_dojo_names(phase.dojo_names, names, f"config.phases.{index}")
        phases.append(phase)

    eval_examples_per_dojo = top.required("eval_examples_per_dojo", int)
    seed = top.required("seed", int)
    faults = build_flat_dataclass(FaultPolicy, top.optional_section("faults"))
    loss_weighting = parse_loss_weighting(top)
    return construct_at(
        "config",
        lambda: TrainingPlan(
            phases=tuple(phases),
            holdout=holdout,
            held_out_dojos=frozenset(held_out),
            eval_examples_per_dojo=eval_examples_per_dojo,
            seed=seed,
            faults=faults,
            loss_weighting=loss_weighting,
        ),
    )


def _require_dojo_names(
    listed: tuple[str, ...], dojo_names: tuple[str, ...], where: str
) -> None:
    """Raise unless every listed name is a dojo's.

    Private helper - consumer is _parse_plan.
    Inputs: listed, dojo_names, where. Output: none. Side effects: none.
    Exceptions: ValueError naming the unknown names and the known ones.
    """
    unknown = sorted(set(listed) - set(dojo_names))
    if unknown:
        raise ValueError(
            f"{where}: {unknown} are no dojo; the dojos are {sorted(dojo_names)}"
        )


def _parse_run_settings(section: ConfigSection) -> RunSettings:
    """The `run:` section -> RunSettings.

    Private helper - single caller is parse_resident_run_config.
    Inputs: section. Output: RunSettings. Side effects: none.
    Exceptions: ValueError for a missing, unknown or out-of-range value.
    """
    run_directory = Path(section.required("run_directory", str))
    device = parse_device(
        section.required("device", str), section.location_of("device")
    )
    step_budget = section.required("step_budget", int)
    log_every = section.required("log_every", int)
    vram_budget_mib = section.required("vram_budget_mib", int)
    activation_reserve_mib = section.required("activation_reserve_mib", int)
    slot_budget = section.required("slot_budget", int)
    reserve = section.optional("expansion_reserve", float, DEFAULT_EXPANSION_RESERVE)
    planner_runway = section.optional("planner_runway", int, DEFAULT_PLANNER_RUNWAY)
    engine_name = section.optional("engine", str, StepEngineKind.RUNWAY.value)
    engine = construct_at(
        section.location_of("engine"), lambda: StepEngineKind(engine_name)
    )
    section.reject_unread_keys()
    return construct_at(
        section.where,
        lambda: RunSettings(
            run_directory,
            device,
            step_budget,
            log_every,
            vram_budget_mib,
            activation_reserve_mib,
            slot_budget,
            ReservedExpansion(reserve),
            planner_runway,
            engine,
        ),
    )


def _require_known_chains(
    dojos: tuple[ResidentDojoSpec, ...],
    chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]],
    where: str,
) -> None:
    """Raise unless every dojo's augmentation names a chunk_mods chain.

    Private helper - single caller is parse_resident_run_config.
    Inputs: dojos, chunk_mods, where. Output: none. Side effects: none.
    Exceptions: ValueError naming the dojo and chain.
    """
    for spec in dojos:
        if spec.augmentation is not None and spec.augmentation not in chunk_mods:
            raise ValueError(
                f"{where}: dojo {spec.name!r} names augmentation chain "
                f"{spec.augmentation!r}, not in chunk_mods {sorted(chunk_mods)}"
            )


def _require_known_shared_chains(
    shared: SharedAugmentations,
    chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]],
    where: str,
) -> None:
    """Raise unless every chain the shared_augmentations section names is
    a chunk_mods chain.

    Private helper - single caller is parse_resident_run_config.
    Inputs: shared, chunk_mods, where. Output: none. Side effects: none.
    Exceptions: ValueError naming the unknown chains.
    """
    unknown = sorted(shared.chain_names - set(chunk_mods))
    if unknown:
        raise ValueError(
            f"{where} names chains {unknown}, not in chunk_mods {sorted(chunk_mods)}"
        )


def _require_lendable_borrows(
    dojos: tuple[ResidentDojoSpec, ...],
    chunk_mods: Mapping[str, tuple[ChunkModSpec, ...]],
    shared: SharedAugmentations,
    holdout: HoldoutSpec,
) -> None:
    """Raise if a held-out game's segments would run a chain with a
    same_game borrow: a held-out game has no TRAIN rows to lend. The
    chains are a dojo's augmentation and, for a dojo that takes the
    shared suites, the every-card suite and each held-out game's named
    suite (the built-in suites never borrow).

    Private helper - single caller is parse_resident_run_config.
    Inputs: dojos, chunk_mods, shared, holdout. Output: none.
    Side effects: none.
    Exceptions: ValueError naming the dojo, chain and held-out games.
    """
    for spec in dojos:
        held_out_read = spec.games & holdout.held_out_games
        if not held_out_read:
            continue

        # The named chains its held-out games' TRAIN segments run
        chains = {spec.augmentation}
        if spec.takes_shared_augmentations:
            chains |= {shared.every_card}
            chains |= {shared.games.get(game) for game in held_out_read}

        # Any one borrowing from the same game is refused
        for chain in sorted(name for name in chains if name is not None):
            if any(
                isinstance(mod, BorrowSpec) and mod.source is BorrowSource.SAME_GAME
                for mod in chunk_mods[chain]
            ):
                raise ValueError(
                    f"dojo {spec.name!r} reads held-out games "
                    f"{sorted(game.value for game in held_out_read)}, which have no "
                    f"TRAIN rows to lend, but its chain {chain!r} "
                    "borrows from the same game; use source: any_game"
                )
