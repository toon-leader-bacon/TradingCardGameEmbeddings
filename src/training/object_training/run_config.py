"""An object-trainer run's configuration: parse the raw config document.

`parse_run_config` turns the raw mapping (read and overridden by
../common/config_parsing/config_document.py) into the frozen types the
trainer already uses (TrainingPlan, Phase, HoldoutSpec, HardwareLimits) plus a
ModelSpec. Nothing past parse_run_config sees the raw mapping, except the
copy the driver writes into the run directory as the record of what ran
(defaults the file left out, e.g. FaultPolicy, are not in that copy).

Unknown keys raise, so a typo fails at startup instead of silently falling
back to a default. Every error names its location ("phases.0.saturation").

This module parses the top level and phases; the larger sections have
their own parsers: config_parsing/ here (diet, mods, student) and
../common/config_parsing/ (model, holdout, device, teacher), built on
ConfigSection. The model specs themselves live in
../common/model_spec.py.
"""

import fnmatch
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.mods.mod_specs import AugmentationRates, ModSpec
from src.schema.game_id import GameId
from src.dojos.file_managers.neighbour_dealer import StudentSettings
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    construct_at,
)
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.config_parsing.device_parsing import parse_device
from src.training.common.config_parsing.holdout_parsing import (
    parse_game,
    parse_holdout,
    require_visible_views,
)
from src.training.object_training.config_parsing.diet_parsing import parse_diet
from src.training.object_training.config_parsing.mod_parsing import (
    parse_binder_mods,
    parse_default_augmentation,
    parse_mod_overrides,
)
from src.training.common.config_parsing.model_parsing import parse_model
from src.training.object_training.config_parsing.student_parsing import parse_student
from src.training.common.config_parsing.teacher_parsing import parse_teacher
from src.training.common.learning_rate_schedule import LearningRateSchedule
from src.training.object_training.loss_weighting import (
    DEFAULT_BASELINE_FLOOR,
    LossWeighting,
)
from src.training.common.binder_mods_spec import BinderModsSpec
from src.training.common.model_spec import ModelSpec
from src.training.object_training.plan import (
    DietRule,
    FaultPolicy,
    HardwareLimits,
    Phase,
    SaturationSpec,
    TableDiet,
    TrainingPlan,
)


@dataclass(frozen=True)
class RunConfig:
    """Everything one training run needs, parsed and validated.

    run_directory: where checkpoints, CSV logs and the config copy go;
        the driver requires that it not exist yet.
    device: where the model and dojo heads run (ROCm also uses "cuda").
    model: the encoder to build.
    dojo_names: every dojo to construct, as DOJO_CATALOG keys, no
        duplicates. Diet dojos and held-out dojos are both drawn from it.
    plan: the TrainingPlan (phases, holdout, held-out dojos, seed).
    limits: HardwareLimits (batch cost ceiling, precision).
    mod_overrides: per run dojo, augmentation specs replacing that dojo's
        game defaults (empty tuple: no augmentation); a metric dojo's own
        task mods stay and run first. Checked here to name run dojos;
        build_dojos checks deck specs against dojo_catalog.DECK_MOD_GROUPS.
    staple_thresholds: per run dojo, the staple-subsampling t (finite, > 0)
        of a contrastive dojo (see src/dojos/contrastive/
        staple_subsampling.py); a dojo not named keeps t = inf (no
        subsampling). Checked here to name run dojos; build_dojos checks
        each is contrastive.
    regression_loss: the loss every regression dojo trains with (mse,
        today's, or huber); the run's DojoBuildContext carries the matching
        RegressionObjective.
    warm_feature_cache: games whose every card is encoded into the model's
        feature cache before training (top-level `warm_feature_cache:
        [gwent, mtg]`); empty by default. Needs model.feature_cache.
    default_augmentation: rates rewriting every game default card-field
        mod (top-level `default_augmentation: {probability, variants}`);
        dojos named in mod_overrides are not touched. Nothing by default.
    binder_mods: the mod pipeline applied once to every card of each
        game the run loads, before any dojo is built (top-level
        `binder_mods:`, see binder_mods.py); None means cards are used as
        the binder holds them.
    teacher: how each game's teacher per student split is built
        (top-level `teacher:`, see config_parsing/teacher_parsing.py); None
        when the run builds no teacher. No teacher game may be held out.
    student: how teacher-sourced dojos deal pseudo-decks (top-level
        `student:`, see config_parsing/student_parsing.py); defaults
        when absent.
    keep_round_encoders: also keep every round's encoder weights
        (top-level `keep_round_encoders: true`; see DirectoryCheckpointer),
        for evaluating a run at each round. False by default.
    """

    run_directory: Path
    device: torch.device
    model: ModelSpec
    dojo_names: tuple[str, ...]
    plan: TrainingPlan
    limits: HardwareLimits
    mod_overrides: Mapping[str, tuple[ModSpec, ...]] = field(default_factory=dict)
    staple_thresholds: Mapping[str, float] = field(default_factory=dict)
    regression_loss: RegressionLossKind = RegressionLossKind.MSE
    warm_feature_cache: tuple[GameId, ...] = ()
    default_augmentation: AugmentationRates = AugmentationRates()
    binder_mods: BinderModsSpec | None = None
    teacher: TeacherViews | None = None
    student: StudentSettings = StudentSettings()
    keep_round_encoders: bool = False

    def __post_init__(self) -> None:
        # No duplicate dojos (the Trainer keys dojos by name and would
        # silently keep one), and every phase and held-out dojo is a run dojo
        duplicates = sorted(
            {name for name in self.dojo_names if self.dojo_names.count(name) > 1}
        )
        if duplicates:
            raise ValueError(f"dojos lists {duplicates} more than once")
        known = set(self.dojo_names)
        unknown_held_out = sorted(self.plan.held_out_dojos - known)
        if unknown_held_out:
            raise ValueError(f"held_out_dojos {unknown_held_out} are not in dojos")
        for phase in self.plan.phases:
            unknown = sorted(set(phase.dojo_names) - known)
            if unknown:
                raise ValueError(f"phase {phase.name!r} names {unknown}, not in dojos")
        unknown_overrides = sorted(set(self.mod_overrides) - known)
        if unknown_overrides:
            raise ValueError(f"mods names {unknown_overrides}, not in dojos")
        unknown_thresholds = sorted(set(self.staple_thresholds) - known)
        if unknown_thresholds:
            raise ValueError(
                f"staple_subsampling names {unknown_thresholds}, not in dojos"
            )
        # Warming needs a cache to warm
        if self.warm_feature_cache and self.model.feature_cache is None:
            raise ValueError("warm_feature_cache needs a model.feature_cache section")
        # A held-out game has no TRAIN decks to build a teacher from
        if self.teacher is not None:
            held_out_teachers = sorted(
                game.value
                for game in self.teacher.games
                if game in self.plan.holdout.held_out_games
            )
            if held_out_teachers:
                raise ValueError(f"teacher.games {held_out_teachers} are held out")
            require_visible_views(self.teacher, self.plan.holdout)


def parse_run_config(
    document: ConfigDocument, catalog_names: Sequence[str] = ()
) -> RunConfig:
    """Parse a raw config document into a validated RunConfig.

    "dojos" and "held_out_dojos" entries are dojo names or fnmatch
    patterns ("sts2_runs.*"), expanded against catalog_names
    (_expanded_dojo_entries); a "dojos" entry "!pattern" (quoted in YAML)
    drops the names matched so far. Held-out dojos are run dojos too:
    any not already in "dojos" are appended to the run's dojo_names.

    Expected top-level keys: run_directory, device, seed, model, dojos,
    held_out_dojos (optional), holdout, hardware, eval_examples_per_dojo,
    phases, faults (optional), mods (optional: dojo name -> list of mod
    entries, see config_parsing/mod_parsing.py), default_augmentation
    (optional: {probability, variants}, see
    mod_parsing.parse_default_augmentation), staple_subsampling (optional: dojo name
    -> t, see _parse_staple_thresholds), loss_weights (optional: dojo name
    -> multiplier), baseline_floor and weight_by_baseline (optional; see
    _parse_loss_weighting), regression_loss (optional: mse or huber;
    see _parse_regression_loss), binder_mods (optional: see
    mod_parsing.parse_binder_mods), teacher (optional: see
    config_parsing/teacher_parsing.py) and student (optional: see
    config_parsing/student_parsing.py), keep_round_encoders (optional
    bool, default false).
    A phase without a "dojos" key trains every run dojo that is not held out.

    Inputs: document (ConfigDocument), catalog_names (every dojo name a
        pattern may match, in the order matches are listed; the driver
        passes DOJO_CATALOG's keys; empty means patterns match nothing).
    Output: RunConfig.
    Side effects: none.
    Exceptions: ValueError for a missing or unknown key, a wrongly typed
        value, a pattern matching no dojo, or anything the frozen types'
        own validation rejects.

    Example:
        >>> config = parse_run_config(read_config_document(path), tuple(DOJO_CATALOG))
        >>> config.plan.phases[0].name
        'frozen'
    """
    top = ConfigSection(document, "config")
    listed_names = _expanded_dojo_entries(
        top.required_str_list("dojos"), catalog_names, top.location_of("dojos")
    )
    held_out_names = _expanded_dojo_entries(
        top.optional_str_list("held_out_dojos"),
        catalog_names,
        top.location_of("held_out_dojos"),
    )
    dojo_names = listed_names + tuple(
        name for name in held_out_names if name not in listed_names
    )
    held_out = frozenset(held_out_names)
    trainable_names = tuple(name for name in dojo_names if name not in held_out)

    # Build the plan from its parts
    phases = tuple(
        _parse_phase(section, trainable_names)
        for section in top.required_section_list("phases")
    )
    holdout = parse_holdout(top.required_section("holdout"))
    eval_examples_per_dojo = top.required("eval_examples_per_dojo", int)
    seed = top.required("seed", int)
    faults = build_flat_dataclass(FaultPolicy, top.optional_section("faults"))
    loss_weighting = _parse_loss_weighting(top)
    plan = construct_at(
        "config",
        lambda: TrainingPlan(
            phases=phases,
            holdout=holdout,
            held_out_dojos=held_out,
            eval_examples_per_dojo=eval_examples_per_dojo,
            seed=seed,
            faults=faults,
            loss_weighting=loss_weighting,
        ),
    )

    # Then everything around it
    run_directory = Path(top.required("run_directory", str))
    device = parse_device(top)
    model = parse_model(top.required_section("model"))
    limits = build_flat_dataclass(HardwareLimits, top.required_section("hardware"))
    regression_loss = _parse_regression_loss(top)
    mod_overrides = parse_mod_overrides(top.optional_section("mods"))
    default_augmentation = parse_default_augmentation(
        top.optional_section("default_augmentation")
    )
    staple_thresholds = _parse_staple_thresholds(
        top.optional_section("staple_subsampling")
    )
    binder_mods = (
        parse_binder_mods(top.required_section("binder_mods"))
        if top.has("binder_mods")
        else None
    )
    warm_feature_cache = tuple(
        parse_game(value, top.location_of("warm_feature_cache"))
        for value in top.optional_str_list("warm_feature_cache")
    )
    teacher = (
        parse_teacher(top.required_section("teacher")) if top.has("teacher") else None
    )
    student = _parse_student_beside(top, teacher)
    keep_round_encoders = top.optional("keep_round_encoders", bool, False)
    top.reject_unread_keys()
    result = construct_at(
        "config",
        lambda: RunConfig(
            run_directory=run_directory,
            device=device,
            model=model,
            dojo_names=dojo_names,
            plan=plan,
            limits=limits,
            mod_overrides=mod_overrides,
            staple_thresholds=staple_thresholds,
            regression_loss=regression_loss,
            warm_feature_cache=warm_feature_cache,
            default_augmentation=default_augmentation,
            binder_mods=binder_mods,
            teacher=teacher,
            student=student,
            keep_round_encoders=keep_round_encoders,
        ),
    )
    return result


def _parse_student_beside(
    top: ConfigSection, teacher: TeacherViews | None
) -> StudentSettings:
    """The `student:` section, or StudentSettings() when absent.

    Private helper - single caller is parse_run_config.
    Inputs: top (the whole config), teacher (the parsed `teacher:`).
    Output: StudentSettings. Side effects: marks the student keys read.
    Exceptions: ValueError if `student:` is given without `teacher:`
        (it would be ignored); as parse_student.
    """
    if not top.has("student"):
        return StudentSettings()
    if teacher is None:
        raise ValueError(
            f"{top.location_of('student')}: needs a teacher: section to deal from"
        )
    return parse_student(top.required_section("student"))


def _parse_phase(section: ConfigSection, default_dojos: tuple[str, ...]) -> Phase:
    """One phases[] entry -> Phase; "dojos" defaults to default_dojos. A
    table diet names the phase's dojos itself, so "dojos" is then an error.

    Inputs: section (one phases[] entry), default_dojos (the run's
        non-held-out dojos; also what a table's name patterns match).
    Output: Phase.
    Side effects: none.
    Exceptions: ValueError as parse_run_config.
    """
    diet_rule = parse_diet(section.required_section("diet"), default_dojos)
    dojo_names = _phase_dojo_names(section, diet_rule, default_dojos)
    fields: dict[str, Any] = {
        "name": section.required("name", str),
        "dojo_names": dojo_names,
        "diet_rule": diet_rule,
        "encoder_trainable": section.required("encoder_trainable", bool),
        "encoder_lr": section.required("encoder_lr", float),
        "head_lr": section.required("head_lr", float),
        "steps_per_round": section.required("steps_per_round", int),
        "max_rounds": section.required("max_rounds", int),
        "saturation": build_flat_dataclass(
            SaturationSpec, section.required_section("saturation")
        ),
    }
    # A dict (not keywords) so an absent max_grad_norm or lr_schedule keeps
    # Phase's own default rather than a copy of it here
    if section.has("max_grad_norm"):
        fields["max_grad_norm"] = section.required("max_grad_norm", float)
    if section.has("lr_schedule"):
        fields["lr_schedule"] = build_flat_dataclass(
            LearningRateSchedule, section.required_section("lr_schedule")
        )
    section.reject_unread_keys()
    return construct_at(section.where, lambda: Phase(**fields))


def _phase_dojo_names(
    section: ConfigSection, diet_rule: DietRule, default_dojos: tuple[str, ...]
) -> tuple[str, ...]:
    """A phase's dojos: its table diet's, else its "dojos" key, else
    default_dojos.

    Inputs: section (the phases[] entry), diet_rule (already parsed),
        default_dojos.
    Output: tuple[str, ...].
    Side effects: marks "dojos" read.
    Exceptions: ValueError if a table-diet phase also lists "dojos".
    """
    if isinstance(diet_rule, TableDiet):
        if section.has("dojos"):
            raise ValueError(
                f"{section.location_of('dojos')}: a table diet names the "
                "phase's dojos itself; drop this list"
            )
        return diet_rule.dojo_names
    if section.has("dojos"):
        return section.required_str_list("dojos")
    return default_dojos


_EXCLUDE_PREFIX = "!"
_PATTERN_CHARACTERS = frozenset("*?[")


def _expanded_dojo_entries(
    entries: tuple[str, ...], catalog_names: Sequence[str], where: str
) -> tuple[str, ...]:
    """A dojos list with its patterns expanded, applied in order:
    a plain name is added unless already there (written twice it is kept
    twice, so RunConfig's duplicate check catches the copy-paste slip);
    a pattern ("*", "?", "[...]", case
    sensitive) adds every catalog name it matches, in catalog order, that
    is not already in the list; "!pattern" removes every name in the list
    so far that it matches.

    Inputs: entries, catalog_names, where (for errors).
    Output: tuple[str, ...].
    Side effects: none.
    Exceptions: ValueError naming an entry (pattern or exclusion) that
        matches nothing.

    Example:
        >>> _expanded_dojo_entries(
        ...     ("contrastive.*", "!*.gwent"), ("contrastive.mtg", "contrastive.gwent"), "dojos"
        ... )
        ('contrastive.mtg',)
    """
    result: list[str] = []
    written_names: set[str] = set()
    # Apply each entry in order, so an exclusion sees what came before it
    for index, entry in enumerate(entries):
        if entry.startswith(_EXCLUDE_PREFIX):
            pattern = entry.removeprefix(_EXCLUDE_PREFIX)
            kept = [name for name in result if not fnmatch.fnmatchcase(name, pattern)]
            if len(kept) == len(result):
                raise ValueError(f"{where}.{index}: {entry!r} excludes nothing")
            result = kept
        elif _PATTERN_CHARACTERS.isdisjoint(entry):
            if entry in written_names or entry not in result:
                result.append(entry)
            written_names.add(entry)
        else:
            matches = [
                name for name in catalog_names if fnmatch.fnmatchcase(name, entry)
            ]
            if not matches:
                raise ValueError(f"{where}.{index}: {entry!r} matches no dojo")
            result.extend(name for name in matches if name not in result)
    return tuple(result)


def _parse_staple_thresholds(section: ConfigSection) -> dict[str, float]:
    """The `staple_subsampling:` section: contrastive dojo name -> t, the
    staple-subsampling threshold (each card kept with probability
    min(1, sqrt(t / df))). Leave a dojo out for t = inf (no subsampling).

        staple_subsampling:
          contrastive.dominion: 0.1

    Inputs: section ("staple_subsampling", possibly empty). Output: dict.
    Side effects: none.
    Exceptions: ValueError for a value that is not a finite number > 0.
    """
    result: dict[str, float] = {}
    for name in section.keys():
        threshold = section.required(name, float)
        if threshold <= 0:
            raise ValueError(f"{section.location_of(name)} must be > 0")
        result[name] = threshold
    section.reject_unread_keys()
    return result


def _parse_regression_loss(top: ConfigSection) -> RegressionLossKind:
    """The top-level `regression_loss:` key -> RegressionLossKind (default
    mse, today's behavior).

        regression_loss: huber

    Inputs: top (the config's top ConfigSection). Output: RegressionLossKind.
    Side effects: marks the key read.
    Exceptions: ValueError, naming the key's config location, for a value
        that is not one of the kind names.
    """
    return top.optional_choice(
        "regression_loss", RegressionLossKind, RegressionLossKind.MSE
    )


def _parse_loss_weighting(top: ConfigSection) -> LossWeighting | None:
    """The `loss_weights:` mapping and `baseline_floor:` scalar at the top
    level of the config -> LossWeighting. Both are optional: no weights and
    the default floor still normalize every dojo by its baseline.

        weight_by_baseline: false    # optional, default true

    `weight_by_baseline: false` returns None (train on the raw loss, the
    weights-off control for an experiment); it is an error to combine it
    with `loss_weights:` or `baseline_floor:`.

        loss_weights:
          cross_game.rarity_tier: 2.0
          mtg.card_cmc: 0.75
        baseline_floor: 0.05

    The weight keys are dojo names (dotted), so `--set` overrides cannot
    address them; edit the file.

    Inputs: top (the config's top ConfigSection).
    Output: LossWeighting, or None when weight_by_baseline is false.
    Side effects: marks the keys read.
    Exceptions: ValueError, naming the key's config location, for a weight
        or floor that is not a finite number > 0 (checked here, like
        _parse_staple_thresholds, before LossWeighting is built), or for
        weights or a floor given alongside weight_by_baseline: false.
    """
    # weight_by_baseline: false is the raw-loss control; nothing else may be set
    if not top.optional("weight_by_baseline", bool, True):
        if top.has("loss_weights") or top.has("baseline_floor"):
            raise ValueError(
                f"{top.location_of('weight_by_baseline')} is false, so "
                "loss_weights and baseline_floor have no effect; remove them"
            )
        return None

    weights: dict[str, float] = {}
    section = top.optional_section("loss_weights")
    for name in section.keys():
        weights[name] = _read_positive_finite(section, name)
    section.reject_unread_keys()
    floor = _read_positive_finite(top, "baseline_floor", DEFAULT_BASELINE_FLOOR)
    return LossWeighting(weights, floor)


def _read_positive_finite(
    section: ConfigSection, key: str, default: float | None = None
) -> float:
    """The float at key, which must be finite and > 0.

    Inputs: section, key, default (used when key is absent; None makes the
        key required). Output: float. Side effects: marks key read.
    Exceptions: ValueError naming the key's location if missing without a
        default, wrongly typed, or not finite and > 0.
    """
    if default is None:
        value = section.required(key, float)
    else:
        value = section.optional(key, float, default)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{section.location_of(key)} must be finite and > 0")
    return value
