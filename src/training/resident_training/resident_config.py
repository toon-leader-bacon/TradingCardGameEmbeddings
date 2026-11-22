"""The resident run config: YAML -> ResidentRunConfig, refusing every bad
combination before anything loads (rule 2).

    run_directory: data/runs/<experiment>/<run>
    device: cuda
    seed: 0
    precision: fp16            # how X is encoded (the feature cache's); the step runs fp32
    holdout: {...}             # as object runs
    model: {...}               # ModelSpec; card_embedding_size is D
    teacher: {...}             # as object runs; required by teacher_neighbours sources
    games: {mtg: {deck_box_path: data/final/decks/mtg.db}}   # optional
    sources:                   # the diet; one entry per (game, kind), named <game>.<kind>
      - {game: mtg, positives: teacher_neighbours, weight: 80}
      - {game: mtg, positives: decks, weight: 80}
    positives:                 # per-kind settings shared by every source of the kind
      decks: {}
      teacher_neighbours: {loss: info_nce, weighted_neighbours: false}
    inputs: {recipes: [...]}   # variants/variant_parsing.py; omit for V = 1
    sampler: {groups_per_batch: 256, cards_per_group: 2}
    loss: {temperature: 0.07}
    optimizer: {head_lr: 3.0e-4, weight_decay: 0.01, max_grad_norm: null}
    schedule: {steps_per_round: 10000, max_rounds: 8, warmup_steps: 2000,
               decay: cosine, min_lr_fraction: 0.1}
    test: {batches_per_source: 8}
    recording: {log_every: 500, keep_round_encoders: true}
    evaluation: {decks_per_game: 512, selection: mean.deck_auc.heldout_anchor}
                               # optional: per-round scoring and best/
                               # (scoring_spec.py)

The `model:`, `holdout:` and `teacher:` sections use the common parsers;
the schedule's names are LearningRateSchedule's.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast, get_args

import torch

from src.data_refinement.deck_box.deck_box import DeckBox
from src.encoder_model.precision import Precision
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutTier, HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    construct_at,
)
from src.training.common.config_parsing.device_parsing import parse_device
from src.training.common.config_parsing.holdout_parsing import (
    parse_game,
    parse_holdout,
    require_visible_views,
)
from src.training.common.config_parsing.model_parsing import parse_model
from src.training.common.config_parsing.teacher_parsing import parse_teacher
from src.training.common.learning_rate_schedule import DecayKind, LearningRateSchedule
from src.training.resident_training.scoring_spec import ScoringSpec, parse_scoring_spec
from src.training.common.model_spec import MeanPoolingSpec, ModelSpec
from src.training.resident_training.positive_kinds.positive_kind import (
    KindParseContext,
    PositiveKind,
    SourceSpec,
)
from src.training.resident_training.positive_kinds.registry import kind_parser_of
from src.training.resident_training.sampling import SamplerSpec
from src.training.resident_training.variants.variant_factory import (
    TEST_SLOT,
    VariantSpec,
)
from src.training.resident_training.variants.variant_parsing import (
    parse_variant_spec,
)

_logger = logging.getLogger(__name__)

# The TRAIN teacher view's deck splits the plan considers clean
_CLEAN_TRAIN_DECK_SPLITS = frozenset({Split.TRAIN})


@dataclass(frozen=True)
class LossSpec:
    """temperature: tau for every source and both losses, > 0."""

    temperature: float

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless temperature is finite and > 0."""
        if not 0 < self.temperature < math.inf:
            raise ValueError(
                f"temperature must be finite and > 0, got {self.temperature}"
            )


@dataclass(frozen=True)
class OptimizerSpec:
    """AdamW over the embedding head: head_lr > 0, weight_decay >= 0;
    max_grad_norm None (no clipping) or > 0."""

    head_lr: float
    weight_decay: float
    max_grad_norm: float | None

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a value out of range."""
        if not 0 < self.head_lr < math.inf:
            raise ValueError(f"head_lr must be finite and > 0, got {self.head_lr}")
        if not 0 <= self.weight_decay < math.inf:
            raise ValueError(
                f"weight_decay must be finite and >= 0, got {self.weight_decay}"
            )
        norm = self.max_grad_norm
        if norm is not None and not 0 < norm < math.inf:
            raise ValueError(f"max_grad_norm must be null or > 0, got {norm}")


@dataclass(frozen=True)
class RoundSpec:
    """steps_per_round >= 1, max_rounds >= 1 (from `schedule:`);
    test_batches_per_source >= 1 (from `test.batches_per_source`)."""

    steps_per_round: int
    max_rounds: int
    test_batches_per_source: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a count below 1."""
        for name in ("steps_per_round", "max_rounds", "test_batches_per_source"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")

    @property
    def total_steps(self) -> int:
        """steps_per_round x max_rounds, the schedule's horizon.
        Inputs: none. Output: int. Side effects: none. Exceptions: none."""
        return self.steps_per_round * self.max_rounds


@dataclass(frozen=True)
class RecordingSpec:
    """log_every >= 1 steps; keep_round_encoders keeps round<NNNN>/."""

    log_every: int
    keep_round_encoders: bool

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if log_every < 1."""
        if self.log_every < 1:
            raise ValueError(f"log_every must be >= 1, got {self.log_every}")


@dataclass(frozen=True)
class ResidentRunConfig:
    """A parsed, checked resident run config (see the module docstring).

    precision: the X build's (the feature cache's compute precision);
        the training step runs in fp32.
    sources: the diet, names unique, total weight > 0. The teacher views
        live once, in the kind that reads them (see the teacher
        property).
    scoring: the `evaluation:` block, or None; when set, it scores every
        TEST-tier held-out game of holdout and no other held-out game.

    Exceptions: ValueError if scoring's held-out games are not exactly
        holdout's TEST-tier games.
    """

    run_directory: Path
    device: torch.device
    seed: int
    precision: Precision
    holdout: HoldoutSpec
    model: ModelSpec
    sources: tuple[SourceSpec, ...]
    inputs: VariantSpec
    sampler: SamplerSpec
    loss: LossSpec
    optimizer: OptimizerSpec
    schedule: LearningRateSchedule
    rounds: RoundSpec
    recording: RecordingSpec
    scoring: ScoringSpec | None

    def __post_init__(self) -> None:
        """Refuse a scoring spec whose held-out games disagree with the
        holdout's TEST tier (both are derived from the holdout when
        parsed; a hand-built or replaced config could split them).
        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming both sets."""
        if self.scoring is None:
            return
        scored = frozenset(self.scoring.scored_held_out_games)
        test_tier = self.holdout.held_out_games.games_at(HeldOutTier.TEST)
        if scored != test_tier:
            raise ValueError(
                f"scoring's held-out games {sorted(g.value for g in scored)} are not "
                f"the holdout's test-tier games {sorted(g.value for g in test_tier)}"
            )

    @property
    def teacher(self) -> TeacherViews | None:
        """The teacher views some source's kind reads (the kinds share one
        parsed block), or None when no kind reads one.
        Inputs: none. Output: TeacherViews or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> config.teacher.by_split[Split.TRAIN].deck_splits
            frozenset({<Split.TRAIN: 'train'>})
        """
        for source in self.sources:
            teacher = source.positives.teacher
            if teacher is not None:
                return teacher
        return None

    @property
    def games(self) -> tuple[GameId, ...]:
        """The games any source names, in first-named order. Inputs: none.
        Output: tuple[GameId, ...]. Side effects: none. Exceptions: none."""
        return tuple(dict.fromkeys(source.game for source in self.sources))


def parse_resident_config(document: ConfigDocument) -> ResidentRunConfig:
    """The document as a ResidentRunConfig, every key read and checked.

    Inputs: document (read_config_document, after apply_overrides).
    Output: ResidentRunConfig.
    Side effects: none (the TEST-decks warning is the script's call,
        log_train_teacher_deck_splits).
    Exceptions: ValueError naming the location for anything the plan's
        refusal list names: a model the resident trainer cannot train
        (group attention, non-mean pooling, trainable text layers); an
        empty diet, a duplicate (game, kind), an unknown kind, a negative
        or all-zero weight, a held-out game; a `games:` or `positives:`
        entry no source uses; a teacher-neighbour source without a
        `teacher:` block, with views keeping tiers their split cannot see,
        or whose game teacher.games lacks; a `teacher:` block no source
        uses; a kind's own refusal (its settings, the game); a bad
        `inputs:` block; an unknown key anywhere.

    Example:
        >>> config = parse_resident_config(read_config_document(Path("configs/resident/x.yaml")))
        >>> [source.name for source in config.sources]
        ['mtg.teacher_neighbours', 'mtg.decks']
    """
    root = ConfigSection(document, "config")

    # Run-wide scalars and the shared sections (common parsers)
    run = _parse_run_scalars(root)
    holdout, model = _parse_holdout_and_model(root)
    teacher = _parse_optional_teacher(root, holdout)

    # What the kinds' parsers may read: inputs and sampler come first
    inputs = _parse_inputs(root)
    sampler = _parse_sampler(root.required_section("sampler"))
    context = KindParseContext(holdout, teacher, inputs, sampler)

    # The diet: every written kind parsed first, then the sources
    written = _parse_written_kinds(root.optional_section("positives"), context)
    deck_boxes = _parse_games(root.optional_section("games"))
    scored_held_out = _scored_held_out_deck_boxes(
        holdout, deck_boxes, root.has("evaluation")
    )
    sources = _parse_sources(root, written, context, deck_boxes)
    _require_every_entry_used(
        sources, frozenset(written), deck_boxes, teacher, frozenset(scored_held_out)
    )

    # Training settings
    schedule, rounds = _parse_schedule_and_rounds(root)
    result = ResidentRunConfig(
        run_directory=run.run_directory,
        device=run.device,
        seed=run.seed,
        precision=run.precision,
        holdout=holdout,
        model=model,
        sources=sources,
        inputs=inputs,
        sampler=sampler,
        loss=_parse_loss(root.required_section("loss")),
        optimizer=_parse_optimizer(root.required_section("optimizer")),
        schedule=schedule,
        rounds=rounds,
        recording=_parse_recording(root.required_section("recording")),
        scoring=_parse_optional_scoring(root, sources, inputs, scored_held_out),
    )
    root.reject_unread_keys()
    return result


def log_train_teacher_deck_splits(config: ResidentRunConfig) -> None:
    """The plan's loud warning: a TRAIN teacher view counting TEST or
    VALIDATION decks lets their co-occurrence shape TRAIN targets. Logs a
    warning-level banner naming the extra splits; nothing for the default
    views or without a teacher. The script calls it after parsing, under
    --check too.

    Inputs: config. Output: none.
    Side effects: may log one warning.
    Exceptions: none.

    Example:
        >>> log_train_teacher_deck_splits(config)   # TRAIN view deck_splits [train, test]
        WARNING ... the TRAIN teacher counts test decks ...
    """
    teacher = config.teacher
    if teacher is None:
        return
    extra = teacher.by_split[Split.TRAIN].deck_splits - _CLEAN_TRAIN_DECK_SPLITS
    if extra:
        names = ", ".join(sorted(split.value for split in extra))
        _logger.warning(
            "!!! the TRAIN teacher counts %s decks: their co-occurrence shapes "
            "TRAIN targets, so TRAIN is not clean of them (teacher.views.train."
            "deck_splits) !!!",
            names,
        )


@dataclass(frozen=True)
class _RunScalars:
    """Private: the top-level scalars parse_resident_config reads first."""

    run_directory: Path
    device: torch.device
    seed: int
    precision: Precision


def _parse_run_scalars(root: ConfigSection) -> _RunScalars:
    """Private helper - single consumer is parse_resident_config.

    Inputs: root. Output: _RunScalars (device via parse_device).
    Side effects: none. Exceptions: ValueError for a missing or bad key.
    """
    precision = root.required("precision", str)
    if precision not in get_args(Precision):
        raise ValueError(
            f"{root.location_of('precision')} is {precision!r}, want one of "
            f"{list(get_args(Precision))}"
        )
    return _RunScalars(
        run_directory=Path(root.required("run_directory", str)),
        device=parse_device(root),
        seed=_non_negative_seed(root),
        precision=cast(Precision, precision),
    )


def _non_negative_seed(root: ConfigSection) -> int:
    """Private helper - single consumer is _parse_run_scalars. The seed,
    which every SeedSequence stream needs >= 0.

    Inputs: root. Output: int. Side effects: none.
    Exceptions: ValueError for a missing, non-int or negative seed.
    """
    result = root.required("seed", int)
    if result < 0:
        raise ValueError(f"{root.location_of('seed')} must be >= 0, got {result}")
    return result


def _parse_holdout_and_model(root: ConfigSection) -> tuple[HoldoutSpec, ModelSpec]:
    """Private helper - single consumer is parse_resident_config.
    parse_holdout and parse_model, then _require_trainable_on_pooled.

    Inputs: root. Output: (HoldoutSpec, ModelSpec).
    Side effects: none. Exceptions: ValueError.
    """
    holdout = parse_holdout(root.required_section("holdout"))
    model = parse_model(root.required_section("model"))
    _require_trainable_on_pooled(model, root.location_of("model"))
    return holdout, model


def _require_trainable_on_pooled(model: ModelSpec, where: str) -> None:
    """Private helper - single consumer is _parse_holdout_and_model. Only
    the head trains, on pooled vectors.

    Inputs: model, where. Output: none. Side effects: none.
    Exceptions: ValueError for group attention, pooling other than mean,
        or trainable_text_layers > 0.
    """
    problems = []
    if model.group_attention is not None:
        problems.append("group_attention must be absent (cards train alone)")
    if not isinstance(model.pooling, MeanPoolingSpec):
        problems.append("pooling must be mean (X holds pooled vectors)")
    if model.trainable_text_layers > 0:
        problems.append("trainable_text_layers must be 0 (only the head trains)")
    if problems:
        raise ValueError(f"{where}: the resident trainer {'; '.join(problems)}")


def _parse_optional_teacher(
    root: ConfigSection, holdout: HoldoutSpec
) -> TeacherViews | None:
    """Private helper - single consumer is parse_resident_config.
    parse_teacher, then require_visible_views; None without the section.
    The views end up in the kind that reads them (the only owner past
    parsing).

    Inputs: root, holdout. Output: TeacherViews or None.
    Side effects: none. Exceptions: ValueError.
    """
    if not root.has("teacher"):
        return None
    where = root.location_of("teacher")
    result = parse_teacher(root.required_section("teacher"))
    construct_at(where, lambda: require_visible_views(result, holdout))
    # A held-out game has no TRAIN decks to build a teacher from
    held_out = sorted(
        game.value for game in result.games if game in holdout.held_out_games
    )
    if held_out:
        raise ValueError(f"{where}.games {held_out} are held out")
    return result


def _parse_games(section: ConfigSection) -> dict[GameId, Path]:
    """Private helper - single consumer is parse_resident_config.

    Inputs: section (`games:`, possibly empty).
    Output: game -> its deck_box_path, for the games written.
    Side effects: none. Exceptions: ValueError for an unknown game or key.
    """
    result: dict[GameId, Path] = {}
    for key in section.keys():
        game = parse_game(key, section.where)
        entry = section.required_section(key)
        result[game] = Path(entry.required("deck_box_path", str))
        entry.reject_unread_keys()
    return result


@dataclass(frozen=True, eq=False)
class _SourceEntry:
    """Private: pass 1's reading of one `sources:` entry.

    section: the entry (its weight and unread keys still to read).
    game: parsed. kind_name: checked against the registry.
    """

    section: ConfigSection
    game: GameId
    kind_name: str


def _parse_written_kinds(
    positives: ConfigSection, context: KindParseContext
) -> dict[str, PositiveKind]:
    """Private helper - single consumer is parse_resident_config. Every
    `positives:` key, in key order, checked with kind_parser_of at
    positives.where and parsed by its parser from its section, before any
    source (so a written teacher_neighbours without a teacher is refused
    here); then positives.reject_unread_keys(). A written kind no source
    names is refused later, by _require_every_entry_used.

    Inputs: positives (possibly empty), context.
    Output: written kind name -> PositiveKind.
    Side effects: none.
    Exceptions: ValueError for an unknown kind ("config.positives is
        'pairs', want one of [...]") or a kind's own refusal.
    """
    result: dict[str, PositiveKind] = {}
    for name in positives.keys():
        parser = kind_parser_of(name, positives.where)
        result[name] = parser(positives.required_section(name), context)
    positives.reject_unread_keys()
    return result


def _parse_sources(
    root: ConfigSection,
    written: Mapping[str, PositiveKind],
    context: KindParseContext,
    deck_boxes: Mapping[GameId, Path],
) -> tuple[SourceSpec, ...]:
    """Private helper - single consumer is parse_resident_config. Two
    passes: (1) each entry's game and kind name, in file order; (2) the
    kinds (written ones as parsed, the rest parsed once from defaults),
    then each entry's SourceSpec, checked by _require_trainable_source.

    Inputs: root (reads `sources:`), written (the parsed `positives:`
        kinds), context, deck_boxes.
    Output: the SourceSpecs in file order.
    Side effects: none.
    Exceptions: ValueError for an empty list, a bad game, an unknown kind
        ("config.sources.1.positives is 'pairs', want one of [...]"), a
        duplicate (game, kind), a negative or all-zero weight, a held-out
        game, or a kind's own refusal (its parser, require_game).
    """
    result: list[SourceSpec] = []
    sections = root.required_section_list("sources")
    if not sections:
        raise ValueError(f"{root.location_of('sources')} must name a source")

    # Pass 1: each entry's game, then its kind name
    entries = [_source_entry_of(section) for section in sections]

    # Every named kind: written ones as parsed, the rest from defaults
    kinds = _kinds_for(entries, written, context)

    # Pass 2: one SourceSpec per entry
    for item in entries:
        source = _source_of(item, kinds[item.kind_name], deck_boxes)
        _require_trainable_source(source, result, context.holdout, item.section.where)
        result.append(source)

    if sum(source.weight for source in result) <= 0:
        raise ValueError(f"{root.location_of('sources')}: every weight is 0")
    return tuple(result)


def _source_entry_of(section: ConfigSection) -> _SourceEntry:
    """Private helper - single consumer is _parse_sources. The entry's game,
    then its `positives:` value checked with kind_parser_of.

    Inputs: section (one `sources:` entry). Output: _SourceEntry.
    Side effects: none (the keys are read, so reject_unread_keys later
        sees them).
    Exceptions: ValueError for a bad game or an unknown kind.
    """
    game = parse_game(section.required("game", str), section.location_of("game"))
    kind_name = section.required("positives", str)
    kind_parser_of(kind_name, section.location_of("positives"))
    return _SourceEntry(section, game, kind_name)


def _kinds_for(
    entries: list[_SourceEntry],
    written: Mapping[str, PositiveKind],
    context: KindParseContext,
) -> dict[str, PositiveKind]:
    """Private helper - single consumer is _parse_sources. Each kind the
    entries name: the written one, or (not written) parsed once by its
    parser from an empty section at config.positives.<name> (the kind's
    defaults). Parsers locate their own refusals.

    Inputs: entries, written, context.
    Output: kind name -> PositiveKind, for every named kind.
    Side effects: none. Exceptions: ValueError from a kind's parser (e.g.
        "config.positives.teacher_neighbours needs a teacher: section").
    """
    result: dict[str, PositiveKind] = dict(written)
    for item in entries:
        name = item.kind_name
        if name in result:
            continue
        defaults = ConfigSection({}, f"config.positives.{name}")
        result[name] = kind_parser_of(name, defaults.where)(defaults, context)
    return result


def _source_of(
    item: _SourceEntry, kind: PositiveKind, deck_boxes: Mapping[GameId, Path]
) -> SourceSpec:
    """Private helper - single consumer is _parse_sources. The entry's
    weight (then reject_unread_keys), its kind, and its deck box path
    (deck_boxes or DeckBox.default_output_path(game)).

    Inputs: item, kind, deck_boxes. Output: SourceSpec.
    Side effects: none.
    Exceptions: ValueError for a bad weight or an unknown key.
    """
    weight = item.section.required("weight", float)
    item.section.reject_unread_keys()
    return SourceSpec(
        game=item.game,
        positives=kind,
        weight=weight,
        deck_box_path=_deck_box_of(item.game, deck_boxes),
    )


def _deck_box_of(game: GameId, deck_boxes: Mapping[GameId, Path]) -> Path:
    """Private helper - consumers are _source_of and
    _scored_held_out_deck_boxes: the `games:` entry's deck box, else the
    game's default.

    Inputs: game, deck_boxes (the parsed `games:` entries).
    Output: Path. Side effects: none. Exceptions: none.
    """
    return deck_boxes.get(game, DeckBox.default_output_path(game))


def _scored_held_out_deck_boxes(
    holdout: HoldoutSpec, deck_boxes: Mapping[GameId, Path], scoring_on: bool
) -> dict[GameId, Path]:
    """Private helper - single consumer is parse_resident_config. The
    TEST-tier held-out games a run scores every round, each with its deck
    box (_deck_box_of); {} when scoring is off.

    Inputs: holdout, deck_boxes (the parsed `games:` entries), scoring_on
        (the config has an `evaluation:` block).
    Output: game -> deck box path, in GameId value order.
    Side effects: none. Exceptions: none.
    """
    result: dict[GameId, Path] = {}
    if not scoring_on:
        return result

    # Each TEST-tier game (HeldOutGames' order): its written deck box, else
    # the default
    for game, tier in holdout.held_out_games.items():
        if tier is HeldOutTier.TEST:
            result[game] = _deck_box_of(game, deck_boxes)
    return result


def _require_trainable_source(
    source: SourceSpec, earlier: list[SourceSpec], holdout: HoldoutSpec, where: str
) -> None:
    """Private helper - single consumer is _parse_sources.

    Inputs: source, earlier (the sources before it), holdout, where.
    Output: none. Side effects: none.
    Exceptions: ValueError for a negative weight, a name an earlier source
        has, a held-out game, or a game the source's kind refuses
        (require_game; e.g. a teacher-neighbour game the teacher lacks).
    """
    if not 0 <= source.weight < math.inf:
        raise ValueError(f"{where}.weight must be finite and >= 0, got {source.weight}")
    if any(other.name == source.name for other in earlier):
        raise ValueError(f"{where}: {source.name} is listed twice")
    tier = holdout.held_out_games.get(source.game)
    if tier is not None:
        raise ValueError(
            f"{where}: {source.game.value} is held out ({tier.value} tier): none "
            "of its cards trains"
        )
    source.positives.require_game(source.game, where)


def _require_every_entry_used(
    sources: tuple[SourceSpec, ...],
    written: frozenset[str],
    deck_boxes: Mapping[GameId, Path],
    teacher: TeacherViews | None,
    scored_held_out: frozenset[GameId],
) -> None:
    """Private helper - single consumer is parse_resident_config. Refuses
    settings written for nothing: a `games:` entry (one for a scored
    held-out game counts as used), a written `positives:` kind, or a
    `teacher:` block no source's kind reads.

    Inputs: sources, written (the `positives:` keys), deck_boxes, teacher
        (the parsed block, or None), scored_held_out (the TEST-tier
        held-out games the run scores). Output: none.
    Side effects: none. Exceptions: ValueError naming the unused entry.
    """
    used_games = {source.game for source in sources} | scored_held_out
    used_kinds = {source.positives.name for source in sources}
    unused_games = sorted(game.value for game in deck_boxes if game not in used_games)
    if unused_games:
        raise ValueError(
            f"config.games {unused_games}: no source uses them (a TEST-tier "
            "held-out game's entry needs an `evaluation:` block, which scores it)"
        )
    unused_kinds = sorted(written - used_kinds)
    if unused_kinds:
        raise ValueError(f"config.positives {unused_kinds}: no source uses them")
    if teacher is not None and all(s.positives.teacher is None for s in sources):
        raise ValueError("config.teacher: no source reads it")


def _parse_inputs(root: ConfigSection) -> VariantSpec:
    """Private helper - single consumer is parse_resident_config:
    parse_variant_spec(root.optional_section("inputs")).

    Inputs: root. Output: VariantSpec. Side effects: none.
    Exceptions: as parse_variant_spec.
    """
    return parse_variant_spec(root.optional_section("inputs"))


def _parse_sampler(section: ConfigSection) -> SamplerSpec:
    """Private helper - single consumer is parse_resident_config.
    Inputs: section. Output: SamplerSpec. Side effects: none.
    Exceptions: ValueError."""
    return build_flat_dataclass(SamplerSpec, section)


def _parse_loss(section: ConfigSection) -> LossSpec:
    """Private helper - single consumer is parse_resident_config.
    Inputs: section. Output: LossSpec. Side effects: none.
    Exceptions: ValueError for a temperature not finite and > 0."""
    return build_flat_dataclass(LossSpec, section)


def _parse_optimizer(section: ConfigSection) -> OptimizerSpec:
    """Private helper - single consumer is parse_resident_config.
    Inputs: section. Output: OptimizerSpec. Side effects: none.
    Exceptions: ValueError for out-of-range values."""
    head_lr = section.required("head_lr", float)
    weight_decay = section.required("weight_decay", float)
    max_grad_norm = section.optional_or_none("max_grad_norm", float)
    section.reject_unread_keys()
    return construct_at(
        section.where, lambda: OptimizerSpec(head_lr, weight_decay, max_grad_norm)
    )


def _parse_schedule_and_rounds(
    root: ConfigSection,
) -> tuple[LearningRateSchedule, RoundSpec]:
    """Private helper - single consumer is parse_resident_config. One
    ConfigSection for `schedule:` (its unread-key check covers both
    halves): the LearningRateSchedule keys, then steps_per_round and
    max_rounds; test.batches_per_source from `test:`.

    Inputs: root. Output: (LearningRateSchedule, RoundSpec).
    Side effects: none. Exceptions: ValueError.
    """
    section = root.required_section("schedule")
    defaults = LearningRateSchedule()
    warmup_steps = section.optional("warmup_steps", int, defaults.warmup_steps)
    decay = cast(DecayKind, section.optional("decay", str, defaults.decay))
    floor = section.optional("min_lr_fraction", float, defaults.min_lr_fraction)
    steps_per_round = section.required("steps_per_round", int)
    max_rounds = section.required("max_rounds", int)
    section.reject_unread_keys()
    schedule = construct_at(
        section.where, lambda: LearningRateSchedule(warmup_steps, decay, floor)
    )

    # TEST batches come from their own small section
    test = root.required_section("test")
    batches = test.required("batches_per_source", int)
    test.reject_unread_keys()
    if batches < 1:
        raise ValueError(
            f"{test.location_of('batches_per_source')} must be >= 1, got {batches}"
        )
    rounds = construct_at(
        section.where, lambda: RoundSpec(steps_per_round, max_rounds, batches)
    )
    return schedule, rounds


def _parse_optional_scoring(
    root: ConfigSection,
    sources: tuple[SourceSpec, ...],
    inputs: VariantSpec,
    scored_held_out_deck_boxes: Mapping[GameId, Path],
) -> ScoringSpec | None:
    """Private helper - single consumer is parse_resident_config. The
    optional `evaluation:` block (parse_scoring_spec), over the games the
    sources train and the scored held-out games; None when absent.
    Scoring embeds X's TEST slot as the canonical text
    (canonical_embeddings), so the block needs the canonical recipe in
    that slot, as the offline driver's V = 1 X has.

    Inputs: root, sources, inputs (the parsed `inputs:` recipes),
        scored_held_out_deck_boxes (_scored_held_out_deck_boxes').
    Output: ScoringSpec or None.
    Side effects: none.
    Exceptions: ValueError as parse_scoring_spec, or for a block whose
        `inputs:` slot TEST_SLOT is not the canonical recipe.
    """
    if not root.has("evaluation"):
        return None
    if inputs.canonical_slot != TEST_SLOT:
        raise ValueError(
            f"{root.location_of('evaluation')} scores slot {TEST_SLOT} as the canonical "
            f"text, but inputs' canonical recipe is in slot {inputs.canonical_slot}: list "
            "the canonical recipe first"
        )
    games = tuple(dict.fromkeys(source.game for source in sources))
    return parse_scoring_spec(
        root.required_section("evaluation"), games, scored_held_out_deck_boxes
    )


def _parse_recording(section: ConfigSection) -> RecordingSpec:
    """Private helper - single consumer is parse_resident_config.
    Inputs: section. Output: RecordingSpec. Side effects: none.
    Exceptions: ValueError."""
    return build_flat_dataclass(RecordingSpec, section)
