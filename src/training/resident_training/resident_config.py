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

The `model:`, `holdout:` and `teacher:` sections use the common parsers;
the schedule's names are LearningRateSchedule's.
"""

import logging
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast, get_args

import torch

from src.data_refinement.deck_box.deck_box import DeckBox
from src.encoder_model.precision import Precision
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    choice_of,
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
from src.training.common.model_spec import MeanPoolingSpec, ModelSpec
from src.training.resident_training.sampling import SamplerSpec
from src.training.resident_training.variants.variant_factory import VariantSpec
from src.training.resident_training.variants.variant_parsing import (
    parse_variant_spec,
)

_logger = logging.getLogger(__name__)

# The TRAIN teacher view's deck splits the plan considers clean
_CLEAN_TRAIN_DECK_SPLITS = frozenset({Split.TRAIN})


class LossKind(StrEnum):
    """The loss a teacher-neighbour source trains with."""

    INFO_NCE = "info_nce"
    TEACHER_KL = "teacher_kl"


class PositivesKind(StrEnum):
    """A source's positive structure kind, as `sources:` and `positives:`
    name it."""

    DECKS = "decks"
    TEACHER_NEIGHBOURS = "teacher_neighbours"


@dataclass(frozen=True)
class DeckPositives:
    """Real decks (cliques), InfoNCE. No settings in v1."""


@dataclass(frozen=True)
class NeighbourPositives:
    """Teacher neighbours (stars).

    teacher: the run's teacher views (required by this kind).
    loss: INFO_NCE or TEACHER_KL (KL builds covered-only lists).
    weighted_neighbours: draw neighbours in proportion to the cosines.
    """

    teacher: TeacherViews
    loss: LossKind = LossKind.INFO_NCE
    weighted_neighbours: bool = False


# A source's kind and its settings in one value: matched once per source
PositivesSpec = DeckPositives | NeighbourPositives


@dataclass(frozen=True)
class SourceSpec:
    """One diet entry.

    game, positives (the kind's shared settings object), weight (>= 0),
    deck_box_path (from `games:`, or DeckBox.default_output_path(game)).
    """

    game: GameId
    positives: PositivesSpec
    weight: float
    deck_box_path: Path

    @property
    def kind(self) -> PositivesKind:
        """DECKS or TEACHER_NEIGHBOURS, from positives' type. Inputs: none.
        Output: PositivesKind. Side effects: none. Exceptions: none."""
        match self.positives:
            case DeckPositives():
                return PositivesKind.DECKS
            case NeighbourPositives():
                return PositivesKind.TEACHER_NEIGHBOURS

    @property
    def name(self) -> str:
        """ "<game>.<kind>", e.g. "mtg.decks". Inputs: none. Output: str.
        Side effects: none. Exceptions: none.

        Example:
            >>> source.name
            'mtg.teacher_neighbours'
        """
        return f"{self.game.value}.{self.kind.value}"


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
        live once, in the teacher-neighbour sources' shared
        NeighbourPositives (see the teacher property).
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

    @property
    def teacher(self) -> TeacherViews | None:
        """The teacher views of the teacher-neighbour sources (they share
        one NeighbourPositives), or None when no source uses them.
        Inputs: none. Output: TeacherViews or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> config.teacher.by_split[Split.TRAIN].deck_splits
            frozenset({<Split.TRAIN: 'train'>})
        """
        for source in self.sources:
            if isinstance(source.positives, NeighbourPositives):
                return source.positives.teacher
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
        uses; a bad `inputs:` block; an unknown key anywhere.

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

    # The diet: per-kind settings first, then the sources that use them
    kinds = _parse_positives(root.optional_section("positives"), teacher)
    deck_boxes = _parse_games(root.optional_section("games"))
    sources = _parse_sources(root, kinds, deck_boxes, holdout)
    _require_every_entry_used(sources, kinds, deck_boxes, teacher)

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
        inputs=_parse_inputs(root),
        sampler=_parse_sampler(root.required_section("sampler")),
        loss=_parse_loss(root.required_section("loss")),
        optimizer=_parse_optimizer(root.required_section("optimizer")),
        schedule=schedule,
        rounds=rounds,
        recording=_parse_recording(root.required_section("recording")),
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
    The views end up in the NeighbourPositives (the only owner past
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


@dataclass(frozen=True)
class _KindSettings:
    """Private: each kind's one settings object (every source of the kind
    shares it), and which kinds `positives:` wrote out.

    teacher_neighbours: None without a `teacher:` block (a source of the
    kind is then refused).
    """

    decks: DeckPositives
    teacher_neighbours: NeighbourPositives | None
    written: frozenset[PositivesKind]


def _parse_positives(
    section: ConfigSection, teacher: TeacherViews | None
) -> _KindSettings:
    """Private helper - single consumer is parse_resident_config. Every
    kind's settings: written ones parsed, the rest defaulted (decks: none;
    teacher neighbours: InfoNCE, unweighted, but only when teacher is
    set: without it the kind has no settings, and a source of it is
    refused by _parse_sources).

    Inputs: section (`positives:`, possibly empty), teacher.
    Output: _KindSettings.
    Side effects: none.
    Exceptions: ValueError for an unknown kind or key, a bad loss name, or
        teacher-neighbour settings written without a `teacher:` block.
    """
    written = frozenset(
        choice_of(key, PositivesKind, section.where) for key in section.keys()
    )

    # decks: no settings in v1, but an empty mapping may be written
    if PositivesKind.DECKS in written:
        section.required_section(PositivesKind.DECKS.value).reject_unread_keys()

    # teacher neighbours: written settings, else the defaults; never
    # without a teacher
    neighbours: NeighbourPositives | None = None
    kind = PositivesKind.TEACHER_NEIGHBOURS
    if kind in written and teacher is None:
        raise ValueError(f"{section.location_of(kind.value)} needs a teacher: section")
    if teacher is not None:
        settings = section.optional_section(kind.value)
        neighbours = construct_at(
            settings.where,
            lambda: NeighbourPositives(
                teacher,
                settings.optional_choice("loss", LossKind, LossKind.INFO_NCE),
                settings.optional("weighted_neighbours", bool, False),
            ),
        )
        settings.reject_unread_keys()
    section.reject_unread_keys()
    return _KindSettings(DeckPositives(), neighbours, written)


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


def _parse_sources(
    root: ConfigSection,
    kinds: _KindSettings,
    deck_boxes: dict[GameId, Path],
    holdout: HoldoutSpec,
) -> tuple[SourceSpec, ...]:
    """Private helper - single consumer is parse_resident_config.

    Inputs: root (reads `sources:`), kinds, deck_boxes, holdout.
    Output: the SourceSpecs in file order.
    Side effects: none.
    Exceptions: ValueError for an empty list, a duplicate (game, kind), an
        unknown kind, a negative or all-zero weight, a game in
        holdout.held_out_games, a teacher-neighbour source without a
        teacher or whose game teacher.games lacks.
    """
    result: list[SourceSpec] = []
    entries = root.required_section_list("sources")
    if not entries:
        raise ValueError(f"{root.location_of('sources')} must name a source")

    # Each entry: a (game, kind) the run can train, at a weight >= 0
    for entry in entries:
        game = parse_game(entry.required("game", str), entry.location_of("game"))
        kind = choice_of(
            entry.required("positives", str),
            PositivesKind,
            entry.location_of("positives"),
        )
        weight = entry.required("weight", float)
        entry.reject_unread_keys()
        source = SourceSpec(
            game=game,
            positives=_positives_of(kind, kinds, entry.where),
            weight=weight,
            deck_box_path=deck_boxes.get(game, DeckBox.default_output_path(game)),
        )
        _require_trainable_source(source, result, holdout, entry.where)
        result.append(source)

    if sum(source.weight for source in result) <= 0:
        raise ValueError(f"{root.location_of('sources')}: every weight is 0")
    return tuple(result)


def _positives_of(
    kind: PositivesKind, kinds: _KindSettings, where: str
) -> PositivesSpec:
    """Private helper - single consumer is _parse_sources. The kind's one
    shared settings object.

    Inputs: kind, kinds, where (the entry's location).
    Output: PositivesSpec. Side effects: none.
    Exceptions: ValueError for teacher neighbours without a teacher.
    """
    if kind is PositivesKind.DECKS:
        return kinds.decks
    if kinds.teacher_neighbours is None:
        raise ValueError(f"{where}: teacher_neighbours needs a teacher: section")
    return kinds.teacher_neighbours


def _require_trainable_source(
    source: SourceSpec, earlier: list[SourceSpec], holdout: HoldoutSpec, where: str
) -> None:
    """Private helper - single consumer is _parse_sources.

    Inputs: source, earlier (the sources before it), holdout, where.
    Output: none. Side effects: none.
    Exceptions: ValueError for a negative weight, a name an earlier source
        has, a held-out game, or a teacher-neighbour game the teacher lacks.
    """
    if not 0 <= source.weight < math.inf:
        raise ValueError(f"{where}.weight must be finite and >= 0, got {source.weight}")
    if any(other.name == source.name for other in earlier):
        raise ValueError(f"{where}: {source.name} is listed twice")
    if source.game in holdout.held_out_games:
        raise ValueError(
            f"{where}: {source.game.value} is held out (its cards are all "
            "VALIDATION)"
        )
    positives = source.positives
    if isinstance(positives, NeighbourPositives) and (
        source.game not in positives.teacher.games
    ):
        raise ValueError(f"{where}: teacher.games lacks {source.game.value}")


def _require_every_entry_used(
    sources: tuple[SourceSpec, ...],
    kinds: _KindSettings,
    deck_boxes: dict[GameId, Path],
    teacher: TeacherViews | None,
) -> None:
    """Private helper - single consumer is parse_resident_config. Refuses
    settings written for nothing: a `games:` entry, a written `positives:`
    kind, or a `teacher:` block no source uses.

    Inputs: sources, kinds (only kinds.written are checked), deck_boxes,
        teacher (the parsed block, or None). Output: none.
    Side effects: none. Exceptions: ValueError naming the unused entry.
    """
    used_games = {source.game for source in sources}
    used_kinds = {source.kind for source in sources}
    unused_games = sorted(game.value for game in deck_boxes if game not in used_games)
    if unused_games:
        raise ValueError(f"config.games {unused_games}: no source uses them")
    unused_kinds = sorted(kind.value for kind in kinds.written - used_kinds)
    if unused_kinds:
        raise ValueError(f"config.positives {unused_kinds}: no source uses them")
    if teacher is not None and PositivesKind.TEACHER_NEIGHBOURS not in used_kinds:
        raise ValueError("config.teacher: no teacher_neighbours source uses it")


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


def _parse_recording(section: ConfigSection) -> RecordingSpec:
    """Private helper - single consumer is parse_resident_config.
    Inputs: section. Output: RecordingSpec. Side effects: none.
    Exceptions: ValueError."""
    return build_flat_dataclass(RecordingSpec, section)
