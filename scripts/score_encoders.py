"""Score encoders offline. Each listed game's role comes from the holdout,
and the role and --final give the split it is scored on:

    role (from the holdout)     without --final    with --final
    trained (not held out)      TEST               VALIDATION
    held out, TEST tier         TEST               TEST
    held out, VALIDATION tier   skipped (logged)   VALIDATION

So without --final every number is one a run may select on (the same
TEST scoring sets the trainer's per-round scoring uses); --final adds the
VALIDATION numbers, for final checks only.

One YAML names the encoders and the games. Every encoder must
share the holdout and the frozen stages (one FrozenStageFingerprint),
because one canonical X per game (V = 1, built once through the first
model's feature cache) serves them all; each encoder is then only its
head over that X, scored by evaluation/device_scoring on the scoring sets
training/resident_training/game_scoring.scoring_set_of builds for the
game's split.

    name: <evaluation name>            # data/evaluations/<name>/
    holdout_from: <a checkpoint dir, or a resident config .yaml>
                                       # its holdout; every encoder must share it
    device: cuda
    precision: fp16
    encoders:
      - {label: base_s0, checkpoint: data/runs/<exp>/<run>/best}
      - {label: untrained, untrained: configs/resident/<x>.yaml}
      - {label: frozen_mean, frozen_mean: true}
    games: [mtg, lorcana, gundam, gwent]
    deck_boxes: {gwent: data/final/decks/gwent.db}   # default: the game's
    decks_per_game: 1000
    min_cards: 4
    seed: 0                            # deck order and the bootstrap
    bootstrap_draws: 1000
    labels:
      - {game: gwent, grouping: faction, parquets: [data/metrics/gwent_one/faction_mask.parquet]}

Writes data/evaluations/<name>/:
    settings.json  everything the numbers depend on (all but the encoder
                   list), the holdout's content included; a re-run with
                   other settings is refused
    scores.csv     encoder, role, split, game, scalar, value, lo95, hi95
                   (deck AUC intervals: bootstrap over decks); game "mean"
                   per (role, split) for the macro means over the games
                   scored with it
    per_deck.csv   encoder, game, split, view, deck_uuid, auc (paired
                   comparison)
    run.log
Re-runnable: an (encoder, game, split) already in scores.csv is skipped,
so a later --final run adds only the VALIDATION rows. A scores.csv
without a split column (from before scores carried their split) is
refused: score into a new evaluation name.

Controls (the frozen mean, untrained heads) can be scored before any run
exists by naming a resident config in holdout_from; they compare directly
with a run's scores.csv when decks_per_game, seed and min_cards match the
run's `evaluation:` block and the deck boxes are the same.

Usage (project root, ROCm venv):
    PYTHONPATH=. python scripts/score_encoders.py configs/evaluation/<x>.yaml
    PYTHONPATH=. python scripts/score_encoders.py configs/evaluation/<x>.yaml --final
"""

import argparse
import csv
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Mapping, Sequence, assert_never, cast, get_args

import numpy as np
import torch

from src.data_refinement.deck_box.deck_box import DeckBox
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.feature_cache.cut_point import PooledCutPoint
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.encoder_model.precision import Precision
from src.evaluation.device_scoring.deck_auc import DeckAucView
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    GameScores,
    deck_auc_name,
    macro_means,
    score_game,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.evaluation.intrinsic.deck_retrieval.deck_auc_summary import bootstrap_interval
from src.run_logging import (
    RUN_LOG_NAME,
    LoggingSettings,
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    mirror_log_into,
    script_log_path,
    script_logger,
)
from src.schema.game_id import GameId
from src.schema.holdout import HeldOutTier, HoldoutSpec
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_document import read_config_document
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.device_parsing import (
    parse_device,
    require_device,
)
from src.training.common.config_parsing.holdout_parsing import parse_game
from src.training.common.recording.csv_table import append_csv_rows
from src.training.common.model_building import build_model, closing_feature_cache
from src.training.common.recording.encoder_files import (
    load_checkpoint_holdout,
    load_checkpoint_model,
)
from src.training.resident_training.card_inputs import CardInputs, build_card_inputs
from src.training.resident_training.card_rows import card_rows_of
from src.training.resident_training.game_scoring import (
    LabelSource,
    canonical_embeddings,
    scoring_set_of,
)
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.scoring_spec import (
    parse_evaluation_deck_spec,
    parse_label_source,
)
from src.training.resident_training.variants.variant_factory import VariantSpec

_logger = script_logger(__file__)

SCORES_FILE = "scores.csv"
PER_DECK_FILE = "per_deck.csv"
SETTINGS_FILE = "settings.json"
EVALUATION_ROOT = Path("data/evaluations")
# scores.csv's game for a role's macro means
MEAN_GAME = "mean"
SPLIT_COLUMN = "split"
_SCORES_HEADER = (
    "encoder",
    "role",
    SPLIT_COLUMN,
    "game",
    "scalar",
    "value",
    "lo95",
    "hi95",
)
_PER_DECK_HEADER = ("encoder", "game", SPLIT_COLUMN, "view", "deck_uuid", "auc")

# The YAML forms holdout_from may name besides a checkpoint directory
_CONFIG_SUFFIXES = frozenset({".yaml", ".yml"})


class GameRole(StrEnum):
    """Why a game is scored, read from the holdout (role_of). TRAINED: not
    held out. HELD_OUT_TEST: held out at TEST (scored inside training,
    for selection). HELD_OUT_VALIDATION: held out at VALIDATION (final
    checks only)."""

    TRAINED = "trained"
    HELD_OUT_TEST = "held_out_test"
    HELD_OUT_VALIDATION = "held_out_validation"


# The split a role is scored on, without and with --final (None: skipped)
_SCORED_SPLITS: dict[tuple[GameRole, bool], Split | None] = {
    (GameRole.TRAINED, False): Split.TEST,
    (GameRole.TRAINED, True): Split.VALIDATION,
    (GameRole.HELD_OUT_TEST, False): Split.TEST,
    (GameRole.HELD_OUT_TEST, True): Split.TEST,
    (GameRole.HELD_OUT_VALIDATION, False): None,
    (GameRole.HELD_OUT_VALIDATION, True): Split.VALIDATION,
}

# A held-out tier's role
_HELD_OUT_ROLES: dict[HeldOutTier, GameRole] = {
    HeldOutTier.TEST: GameRole.HELD_OUT_TEST,
    HeldOutTier.VALIDATION: GameRole.HELD_OUT_VALIDATION,
}


@dataclass(frozen=True)
class GameAssignment:
    """One game's role and the split this run scores it on.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError on construction for a split the role is never
        scored on (_SCORED_SPLITS).
    """

    role: GameRole
    split: Split

    def __post_init__(self) -> None:
        allowed = {_SCORED_SPLITS[(self.role, final)] for final in (False, True)}
        if self.split not in allowed:
            raise ValueError(
                f"a {self.role.value} game is never scored on {self.split.value}"
            )

    @classmethod
    def for_role(cls, role: GameRole, final: bool) -> "GameAssignment | None":
        """role with its split this run: trained games on TEST (VALIDATION
        with --final), TEST-tier games always on TEST, VALIDATION-tier
        games only with --final, on VALIDATION.

        Inputs: role, final (--final).
        Output: GameAssignment, or None (not scored this run).
        Side effects: none. Exceptions: none.

        Example:
            >>> GameAssignment.for_role(GameRole.HELD_OUT_TEST, final=True).split
            <Split.TEST: 'test'>
        """
        split = _SCORED_SPLITS[(role, final)]
        return None if split is None else cls(role, split)


@dataclass(frozen=True)
class CheckpointEncoder:
    """A trained checkpoint directory (resident or object trainer)."""

    directory: Path


@dataclass(frozen=True)
class UntrainedEncoder:
    """The model a resident config builds at its seed, before any step."""

    config: Path


@dataclass(frozen=True)
class FrozenMeanEncoder:
    """No head: the canonical X itself (the whitened mean)."""


EncoderSource = CheckpointEncoder | UntrainedEncoder | FrozenMeanEncoder


@dataclass(frozen=True)
class EncoderEntry:
    """One encoder of the evaluation: its label (unique; scores.csv's
    encoder) and where it comes from."""

    label: str
    source: EncoderSource


@dataclass(frozen=True)
class ScoringRunConfig:
    """The YAML, parsed.

    games: the games to score, in file order; each game's role comes from
        the holdout (role_of). VALIDATION-tier games are listed even
        without --final (they are then skipped).
    decks: the deck sample; its seed also seeds the bootstrap.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError for no encoder, a repeated encoder label, a
        repeated game, or a repeated (game, grouping) label source.
    """

    name: str
    holdout_from: Path
    device: torch.device
    precision: Precision
    encoders: tuple[EncoderEntry, ...]
    games: tuple[GameId, ...]
    deck_boxes: Mapping[GameId, Path]
    decks: EvaluationDeckSpec
    bootstrap_draws: int
    labels: tuple[LabelSource, ...]

    def __post_init__(self) -> None:
        labels = [entry.label for entry in self.encoders]
        if not labels:
            raise ValueError("an evaluation needs at least one encoder")
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            raise ValueError(f"encoder labels repeat: {repeated}")
        if len(set(self.games)) != len(self.games):
            raise ValueError(f"games repeat: {[game.value for game in self.games]}")
        keys = [(source.game, source.grouping) for source in self.labels]
        if len(set(keys)) != len(keys):
            raise ValueError(f"labels repeat a (game, grouping): {keys}")

    def settings_json(
        self, fingerprint: FrozenStageFingerprint, holdout: HoldoutSpec
    ) -> str:
        """Everything the scores depend on except the encoder list, as
        JSON (settings.json): holdout source and content, frozen stages,
        games, deck boxes, deck sample, bootstrap, labels. The holdout's
        content decides every role and split, and holdout_from may name an
        editable resident config, so the content is recorded, not only
        the path.

        Inputs: fingerprint (the shared frozen stages), holdout (the
            shared one, holdout_of's).
        Output: str (sorted keys). Side effects: none. Exceptions: none.

        Example:
            >>> json.loads(config.settings_json(fingerprint, holdout))["decks"]["count"]
            1000
        """
        document = {
            "holdout_from": str(self.holdout_from),
            "holdout": json.loads(holdout.to_json()),
            "frozen_stages": fingerprint.digest(),
            "precision": self.precision,
            "games": [game.value for game in self.games],
            "deck_boxes": {
                game.value: str(path) for game, path in self.deck_boxes.items()
            },
            "decks": {
                "count": self.decks.count,
                "seed": self.decks.seed,
                "min_cards": self.decks.min_cards,
            },
            "bootstrap_draws": self.bootstrap_draws,
            "labels": [
                [source.game.value, source.grouping, [str(p) for p in source.parquets]]
                for source in self.labels
            ],
        }
        return json.dumps(document, indent=2, sort_keys=True)


@dataclass(frozen=True, eq=False)
class LoadedEncoder:
    """An encoder ready to score: its label and its embedding head on the
    device (None for the frozen mean). Only the head is kept; the frozen
    stages live once, in the X-building model."""

    label: str
    head: torch.nn.Module | None


@dataclass(frozen=True, eq=False)
class ScoredGame:
    """One game ready for every encoder: its assignment (role and split),
    canonical X (V = 1) and that split's scoring set, both on the
    device."""

    assignment: GameAssignment
    inputs: CardInputs
    scoring_set: GameScoringSet


def parse_scoring_run_config(section: ConfigSection) -> ScoringRunConfig:
    """The YAML document as a ScoringRunConfig, every key read.

    Inputs: section (the document's root).
    Output: ScoringRunConfig.
    Side effects: none.
    Exceptions: ValueError naming the location for a missing, bad or
        unknown key, an encoder entry with not exactly one source key, a
        game listed twice, a label for a game not listed, or
        ScoringRunConfig's refusals.

    Example:
        >>> config = parse_scoring_run_config(ConfigSection(document, "config"))
        >>> config.games
        (<GameId.MTG: 'mtg'>, <GameId.GWENT: 'gwent'>)
    """
    # Run-wide values and the encoders
    precision = section.required("precision", str)
    if precision not in get_args(Precision):
        raise ValueError(
            f"{section.location_of('precision')} is {precision!r}, want one of "
            f"{list(get_args(Precision))}"
        )
    encoders = tuple(
        _encoder_entry_of(entry) for entry in section.required_section_list("encoders")
    )

    # The games, deck boxes and label sources
    games = _games_of(section)
    labels = tuple(
        parse_label_source(entry, games, "is not in games")
        for entry in section.optional_section_list("labels")
    )
    result = ScoringRunConfig(
        name=section.required("name", str),
        holdout_from=Path(section.required("holdout_from", str)),
        device=parse_device(section),
        precision=cast(Precision, precision),
        encoders=encoders,
        games=games,
        deck_boxes=_deck_boxes_of(section.optional_section("deck_boxes")),
        decks=parse_evaluation_deck_spec(section),
        bootstrap_draws=section.optional("bootstrap_draws", int, 1000),
        labels=labels,
    )
    section.reject_unread_keys()
    return result


def load_encoders(
    config: ScoringRunConfig, holdout: HoldoutSpec, pending: frozenset[str]
) -> tuple[list[LoadedEncoder], CardEncoderModel, FrozenStageFingerprint]:
    """The pending encoders' heads on config.device, and the model whose
    feature cache builds canonical X.

    The X model is the first model-backed encoder's, always loaded
    (pending or not), with its feature cache. Every other pending
    model-backed encoder is loaded, checked (its holdout, and a pooled-cut
    feature cache whose fingerprint equals the X model's, so its pooling
    is frozen and canonical X stands for its frozen stages), and only its
    head kept. Checkpoints load through load_checkpoint_model (object- and
    resident-trainer checkpoints alike); one without a pooled-cut feature
    cache is refused, since nothing then proves its frozen stages match.

    Inputs: config, holdout (the shared one), pending (labels with a game
        left to score).
    Output: (the pending encoders in config order, the X model, its
        fingerprint).
    Side effects: loads checkpoints, configs and the text encoder; opens
        the X model's feature cache (the caller closes it).
    Exceptions: ValueError for no model-backed encoder, a model without a
        pooled-cut feature cache, a fingerprint that differs, or another
        holdout.

    Example:
        >>> encoders, x_model, fingerprint = load_encoders(config, holdout, pending)
    """
    result: list[LoadedEncoder] = []

    # The X model: the first model-backed encoder's, with its fingerprint
    backed = [
        entry
        for entry in config.encoders
        if not isinstance(entry.source, FrozenMeanEncoder)
    ]
    if not backed:
        raise ValueError("no encoder has a model to build canonical X with")
    x_model = _model_of(backed[0].source, config, holdout)
    fingerprint = _pooled_fingerprint(backed[0].label, x_model)

    # Each pending encoder: its head (checked against the X model's stages)
    for entry in config.encoders:
        if entry.label in pending:
            head = _pending_head(
                entry, x_model, backed[0], fingerprint, config, holdout
            )
            result.append(LoadedEncoder(entry.label, head))
    return result, x_model, fingerprint


def scored_games(
    config: ScoringRunConfig,
    holdout: HoldoutSpec,
    x_model: CardEncoderModel,
    shelf: CardShelf,
    needed: Mapping[GameId, GameAssignment],
) -> dict[GameId, ScoredGame]:
    """The needed games' canonical X and scoring sets (each on its
    assignment's split), each built once, on the device.

    Inputs: config, holdout, x_model (builds X through its feature cache),
        shelf, needed (games some pending encoder has yet to score, with
        their assignments: game_assignments' choice, narrowed to the
        pending ones).
    Output: game -> ScoredGame, in config.games' order.
    Side effects: encodes cards the cache lacks; opens snapshots and split
        indexes through the shelf; reads label parquets; logs each game.
    Exceptions: as card_rows_of, build_card_inputs and scoring_set_of.

    Example:
        >>> games = scored_games(config, holdout, x_model, CardShelf(), assignments)
    """
    result: dict[GameId, ScoredGame] = {}

    # Each game: its rows, canonical X (V = 1) and its split's scoring set
    for game in (game for game in config.games if game in needed):
        assignment = needed[game]
        rows = card_rows_of(shelf.card_snapshot(game), holdout)
        inputs = build_card_inputs(
            rows, shelf.card_lookup([game]), VariantSpec(), x_model, config.precision
        )
        deck_box = config.deck_boxes.get(game, DeckBox.default_output_path(game))
        scoring_set = scoring_set_of(
            rows, shelf, assignment.split, deck_box, config.labels, config.decks
        ).moved_to(inputs.features.device)
        result[game] = ScoredGame(assignment, inputs, scoring_set)
        _log_scored_game(game, result[game])
    return result


def role_of(game: GameId, holdout: HoldoutSpec) -> GameRole:
    """game's role under holdout.

    Inputs: game, holdout. Output: GameRole (TRAINED unless held out).
    Side effects: none. Exceptions: none.

    Example:
        >>> role_of(GameId.GUNDAM, holdout)
        <GameRole.HELD_OUT_TEST: 'held_out_test'>
    """
    tier = holdout.held_out_games.get(game)
    return GameRole.TRAINED if tier is None else _HELD_OUT_ROLES[tier]


def game_assignments(
    games: tuple[GameId, ...], holdout: HoldoutSpec, final: bool
) -> dict[GameId, GameAssignment]:
    """Each listed game this run scores, with its role and split; games
    with no split this run (VALIDATION-tier without --final) are left out
    and logged.

    Inputs: games (config.games), holdout, final (--final).
    Output: game -> GameAssignment, in games' order.
    Side effects: logs the left-out games. Exceptions: none.

    Example:
        >>> game_assignments((GameId.MTG, GameId.GWENT), holdout, final=False)
        {<GameId.MTG: 'mtg'>: GameAssignment(role=..TRAINED, split=..TEST)}
    """
    result: dict[GameId, GameAssignment] = {}
    left_out: list[str] = []

    # Each game: its role, then the assignment that role takes this run
    for game in games:
        assignment = GameAssignment.for_role(role_of(game, holdout), final)
        if assignment is None:
            left_out.append(game.value)
            continue
        result[game] = assignment

    if left_out:
        _logger.info("validation-tier games %s not scored (--final only)", left_out)
    return result


def holdout_of(source: Path) -> HoldoutSpec:
    """The evaluation's shared holdout: a checkpoint directory's
    holdout.json (load_checkpoint_holdout), or a resident config file's
    parsed holdout (a .yaml/.yml path), so controls can be scored before
    any run exists.

    Inputs: source (holdout_from).
    Output: HoldoutSpec.
    Side effects: reads the file.
    Exceptions: as load_checkpoint_holdout or parse_resident_config.

    Example:
        >>> holdout_of(Path("configs/resident/sweep_base.yaml")).held_out_games
        HeldOutGames({gundam: test, gwent: validation})
    """
    if source.suffix in _CONFIG_SUFFIXES:
        return parse_resident_config(read_config_document(source)).holdout
    return load_checkpoint_holdout(source)


def score_encoder(
    encoder: LoadedEncoder, games: Mapping[GameId, ScoredGame]
) -> dict[GameId, GameScores]:
    """Every given game's scores for one encoder: canonical_embeddings
    through its head (or the frozen X), then score_game.

    Inputs: encoder, games (the ones to score for it).
    Output: game -> GameScores (device tensors).
    Side effects: none beyond the head's mode toggle (restored).
    Exceptions: whatever the head raises.

    Example:
        >>> score_encoder(encoders[0], games)[GameId.GWENT].host_scalars()["deck_auc.all"]
        0.61
    """
    return {
        game: score_game(
            canonical_embeddings(encoder.head, scored.inputs), scored.scoring_set
        )
        for game, scored in games.items()
    }


def write_encoder_scores(
    output_directory: Path,
    label: str,
    scores: Mapping[GameId, GameScores],
    games: Mapping[GameId, ScoredGame],
    config: ScoringRunConfig,
) -> None:
    """Append one encoder's rows to scores.csv (per game, then "mean" per
    (role, split) over the games scored now) and per_deck.csv, each row
    with its split. Deck AUC rows carry
    a bootstrap interval over that game's finite per-deck values
    (bootstrap_interval; config.bootstrap_draws; one generator per game,
    seeded by (config.decks.seed, the game), so an interval never depends
    on which other games were scored in the same run). per_deck.csv is
    written first, so scores.csv, which re-runs skip by, is the commit.

    Inputs: output_directory, label, scores (score_encoder's), games
        (each scored game's assignment and decks), config.
    Output: none. Side effects: appends to both files (headers on first
        write). Exceptions: OSError.

    Example:
        >>> write_encoder_scores(out, "base_s0", scores, games, config)
    """
    score_rows: list[tuple[object, ...]] = []
    deck_rows: list[tuple[object, ...]] = []
    host_by_game = {game: values.host_scalars() for game, values in scores.items()}

    # Each game: its scalars (deck AUC with an interval) and per-deck AUCs
    for game, game_scores in scores.items():
        assignment = games[game].assignment
        role, split = assignment.role.value, assignment.split.value
        per_deck = {
            view: values.double().cpu().numpy()
            for view, values in game_scores.per_deck.items()
        }
        rng = _game_generator(config.decks.seed, game)
        for scalar, value in host_by_game[game].items():
            lower, upper = _deck_interval(scalar, per_deck, config.bootstrap_draws, rng)
            score_rows.append(
                (label, role, split, game.value, scalar, value, lower, upper)
            )
        deck_rows += _per_deck_rows(
            label, game, assignment.split, games[game].scoring_set, per_deck
        )

    # The macro means within each (role, split)
    by_assignment: dict[GameAssignment, list[Mapping[str, float]]] = {}
    for game in scores:
        group = by_assignment.setdefault(games[game].assignment, [])
        group.append(host_by_game[game])
    for assignment, group_scores in by_assignment.items():
        role, split = assignment.role.value, assignment.split.value
        for name, value in macro_means(group_scores).items():
            scalar = name.removeprefix(MEAN_PREFIX)
            score_rows.append((label, role, split, MEAN_GAME, scalar, value, "", ""))
    append_csv_rows(output_directory / PER_DECK_FILE, _PER_DECK_HEADER, deck_rows)
    append_csv_rows(output_directory / SCORES_FILE, _SCORES_HEADER, score_rows)


def scored_keys(output_directory: Path) -> frozenset[tuple[str, str, str]]:
    """The (encoder label, game, split) keys scores.csv already holds
    (none without a file; the "mean" rows are not keys), so a re-run
    skips them.

    Inputs: output_directory.
    Output: frozenset of (label, game value, split value).
    Side effects: reads scores.csv.
    Exceptions: ValueError for a scores.csv without a split column
        (written before scores carried their split); OSError.

    Example:
        >>> scored_keys(Path("data/evaluations/x"))
        frozenset({('base_s0', 'gundam', 'test')})
    """
    path = output_directory / SCORES_FILE
    if not path.exists():
        return frozenset()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        # Validate inputs: rows that say which split they scored
        if SPLIT_COLUMN not in (reader.fieldnames or ()):
            raise ValueError(
                f"{path} has no {SPLIT_COLUMN} column (written before scores carried "
                "their split): score into a new evaluation name"
            )
        return frozenset(
            (row["encoder"], row["game"], row[SPLIT_COLUMN])
            for row in reader
            if row["game"] != MEAN_GAME
        )


def require_same_settings(output_directory: Path, settings: str) -> None:
    """Record settings in settings.json on the first run; refuse a later
    run whose settings differ (its rows would sit beside rows made under
    other settings, with nothing to tell them apart).

    Inputs: output_directory (exists), settings (settings_json's).
    Output: none. Side effects: writes settings.json when absent.
    Exceptions: ValueError if settings.json differs; OSError.

    Example:
        >>> require_same_settings(out, config.settings_json(fingerprint))
    """
    path = output_directory / SETTINGS_FILE
    if not path.exists():
        path.write_text(settings, encoding="utf-8")
        return
    if path.read_text(encoding="utf-8") != settings:
        raise ValueError(
            f"{path} records other settings than this config's: score into a new "
            "evaluation name, or restore the settings"
        )


def main() -> int:
    """Parse, load the pending encoders, check the settings, build each
    game once, score every (encoder, game) pair not yet scored, write.

    Inputs: none (the command line). Output: 0.
    Side effects: as load_encoders, scored_games and write_encoder_scores;
        logs to data/evaluations/<name>/run.log.
    Exceptions: as those functions.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = _parse_command_line()
    configure_logging(command_line.logging)

    # Config, the shared holdout, the output directory and its log
    config = parse_scoring_run_config(
        ConfigSection(read_config_document(command_line.config), "config")
    )
    require_device(config.device)
    holdout = holdout_of(config.holdout_from)
    output_directory = EVALUATION_ROOT / config.name
    output_directory.mkdir(parents=True, exist_ok=True)
    mirror_log_into(output_directory / RUN_LOG_NAME)

    # What is left to score: the (encoder, game) pairs not yet scored on
    # the game's split this run, the encoders and the games they need
    assignments = game_assignments(config.games, holdout, command_line.final)
    done = scored_keys(output_directory)
    todo_pairs = {
        (entry.label, game)
        for entry in config.encoders
        for game, assignment in assignments.items()
        if (entry.label, game.value, assignment.split.value) not in done
    }
    if not todo_pairs:
        _logger.info("every (encoder, game, split) is already scored")
        return 0
    pending = frozenset(label for label, _ in todo_pairs)
    needed = {game: assignments[game] for _, game in todo_pairs}
    encoders, x_model, fingerprint = load_encoders(config, holdout, pending)
    with closing_feature_cache(x_model):
        settings = config.settings_json(fingerprint, holdout)
        require_same_settings(output_directory, settings)
        games = scored_games(config, holdout, x_model, CardShelf(), needed)

        # Each pending encoder: only its (game, split) not scored yet
        for encoder in encoders:
            todo = {
                game: scored
                for game, scored in games.items()
                if (encoder.label, game.value, scored.assignment.split.value)
                not in done
            }
            scores = score_encoder(encoder, todo)
            write_encoder_scores(output_directory, encoder.label, scores, todo, config)
            _logger.info("%s: scored %s", encoder.label, [game.value for game in todo])
    return 0


@dataclass(frozen=True)
class _CommandLine:
    """Private: config (the YAML), final (--final), logging."""

    config: Path
    final: bool
    logging: LoggingSettings


def _parse_command_line() -> _CommandLine:
    """Private helper - single consumer is main. Inputs: none (sys.argv).
    Output: _CommandLine. Side effects: argparse exits on bad arguments.
    Exceptions: SystemExit."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML scoring config")
    parser.add_argument(
        "--final",
        action="store_true",
        help="score on VALIDATION: trained and validation-tier games (final checks only)",
    )
    add_logging_arguments(parser)
    args = parser.parse_args()
    return _CommandLine(
        config=args.config,
        final=args.final,
        logging=logging_settings_from(args, script_log_path(__file__)),
    )


def _encoder_entry_of(entry: ConfigSection) -> EncoderEntry:
    """Private helper - single consumer is parse_scoring_run_config. One
    `encoders:` item: a label and exactly one of checkpoint, untrained,
    frozen_mean (true).

    Inputs: entry. Output: EncoderEntry. Side effects: none.
    Exceptions: ValueError for not exactly one source key, frozen_mean
        not true, or an unknown key.
    """
    label = entry.required("label", str)
    sources: list[EncoderSource] = []
    if entry.has("checkpoint"):
        sources.append(CheckpointEncoder(Path(entry.required("checkpoint", str))))
    if entry.has("untrained"):
        sources.append(UntrainedEncoder(Path(entry.required("untrained", str))))
    if entry.has("frozen_mean"):
        if not entry.required("frozen_mean", bool):
            raise ValueError(f"{entry.location_of('frozen_mean')} must be true")
        sources.append(FrozenMeanEncoder())
    if len(sources) != 1:
        raise ValueError(
            f"{entry.where} ({label}) needs exactly one of checkpoint, untrained, "
            f"frozen_mean; got {len(sources)}"
        )
    entry.reject_unread_keys()
    return EncoderEntry(label, sources[0])


def _games_of(section: ConfigSection) -> tuple[GameId, ...]:
    """Private helper - single consumer is parse_scoring_run_config.
    `games:` as a list of unique games.

    Inputs: section (the root; reads `games`). Output: games in file order.
    Side effects: marks `games` read.
    Exceptions: ValueError for a missing key, an unknown game or a game
        listed twice.
    """
    where = section.location_of("games")
    result = tuple(
        parse_game(name, where) for name in section.required_str_list("games")
    )
    repeated = sorted({game.value for game in result if result.count(game) > 1})
    if repeated:
        raise ValueError(f"{where} lists {repeated} more than once")
    return result


def _deck_boxes_of(section: ConfigSection) -> dict[GameId, Path]:
    """Private helper - single consumer is parse_scoring_run_config.
    Inputs: section (`deck_boxes:`, possibly empty). Output: game -> path.
    Side effects: none. Exceptions: ValueError for an unknown game."""
    return {
        parse_game(key, section.where): Path(section.required(key, str))
        for key in section.keys()
    }


def _pending_head(
    entry: EncoderEntry,
    x_model: CardEncoderModel,
    x_entry: EncoderEntry,
    fingerprint: FrozenStageFingerprint,
    config: ScoringRunConfig,
    holdout: HoldoutSpec,
) -> torch.nn.Module | None:
    """Private helper - single consumer is load_encoders. One pending
    encoder's head: the X model's for the X encoder, None for the frozen
    mean, else a loaded model's once its frozen stages are checked (the
    rest of that model is dropped).

    Inputs: entry, x_model, x_entry (the X model's entry), fingerprint
        (the X model's), config, holdout.
    Output: the head on config.device, or None.
    Side effects: loads the model; closes its feature cache.
    Exceptions: ValueError as load_encoders.
    """
    if isinstance(entry.source, FrozenMeanEncoder):
        return None
    if entry is x_entry:
        return x_model.card_pipeline.embedding_head
    model = _model_of(entry.source, config, holdout)
    with closing_feature_cache(model):
        theirs = _pooled_fingerprint(entry.label, model)
        _require_same_fingerprint([(x_entry.label, fingerprint), (entry.label, theirs)])
    return model.card_pipeline.embedding_head


def _model_of(
    source: EncoderSource, config: ScoringRunConfig, holdout: HoldoutSpec
) -> CardEncoderModel:
    """Private helper - consumers are load_encoders and _pending_head. A
    model-backed source's model on config.device, with its feature cache,
    refusing one trained or configured under another holdout.

    Inputs: source (not the frozen mean), config, holdout.
    Output: CardEncoderModel.
    Side effects: loads the checkpoint or config and the text encoder.
    Exceptions: ValueError for another holdout or the frozen mean; as the
        loaders.
    """
    match source:
        case CheckpointEncoder(directory):
            _require_holdout(
                load_checkpoint_holdout(directory), holdout, str(directory)
            )
            return load_checkpoint_model(
                directory, config.device, config.precision, keep_feature_cache=True
            )
        case UntrainedEncoder(path):
            resident = parse_resident_config(read_config_document(path))
            _require_holdout(resident.holdout, holdout, str(path))
            model = build_model(
                resident.model, seed=resident.seed, compute_precision=config.precision
            )
            return model.to(config.device)
        case FrozenMeanEncoder():
            raise ValueError("the frozen mean has no model")
        case _:
            assert_never(source)


def _pooled_fingerprint(label: str, model: CardEncoderModel) -> FrozenStageFingerprint:
    """Private helper - consumers are load_encoders and _pending_head. The
    model's feature cache fingerprint, which must be on the pooled cut (so
    every stage before the head is frozen and canonical X stands for it).

    Inputs: label (for messages), model. Output: FrozenStageFingerprint.
    Side effects: none.
    Exceptions: ValueError without a feature cache or on a token cut.
    """
    cache = model.card_pipeline.feature_cache
    if cache is None or not isinstance(cache.fingerprint.cut, PooledCutPoint):
        raise ValueError(
            f"encoder {label!r} needs a feature cache on the pooled cut: one "
            "canonical X stands for its frozen stages"
        )
    return cache.fingerprint


def _require_holdout(theirs: HoldoutSpec, shared: HoldoutSpec, what: str) -> None:
    """Private helper - single consumer is _model_of. Inputs: theirs,
    shared, what (names the encoder). Output: none. Side effects: none.
    Exceptions: ValueError if the holdouts differ."""
    if theirs != shared:
        raise ValueError(f"{what} uses another holdout than holdout_from's")


def _require_same_fingerprint(
    fingerprints: Sequence[tuple[str, FrozenStageFingerprint]],
) -> None:
    """Private helper - single consumer is _pending_head. Inputs: (label,
    fingerprint) pairs, non-empty. Output: none. Side effects: none.
    Exceptions: ValueError naming the first encoder whose fingerprint
    differs from the first's."""
    first_label, first = fingerprints[0]
    for label, fingerprint in fingerprints[1:]:
        if fingerprint != first:
            raise ValueError(
                f"encoder {label!r} has other frozen stages than {first_label!r} "
                f"({fingerprint} vs {first}): one canonical X cannot serve both"
            )


def _deck_interval(
    scalar: str,
    per_deck: Mapping[DeckAucView, np.ndarray],
    draws: int,
    rng: np.random.Generator,
) -> tuple[float | str, float | str]:
    """Private helper - single consumer is write_encoder_scores. A deck
    AUC scalar's bootstrap interval over its finite per-deck values;
    blanks for any other scalar.

    Inputs: scalar, per_deck (view -> per-deck AUCs), draws, rng.
    Output: (lower, upper), or ("", ""). Side effects: advances rng.
    Exceptions: none.
    """
    for view, values in per_deck.items():
        if scalar == deck_auc_name(view):
            finite = values[np.isfinite(values)]
            if len(finite):
                return bootstrap_interval(finite, draws, rng)
    return "", ""


def _game_generator(seed: int, game: GameId) -> np.random.Generator:
    """Private helper - single consumer is write_encoder_scores. The
    bootstrap generator for one game: seeded by (seed, the game's name's
    bytes), so it is the same in any run. Inputs: seed, game.
    Output: np.random.Generator. Side effects: none. Exceptions: none."""
    return np.random.default_rng([seed, *game.value.encode()])


def _per_deck_rows(
    label: str,
    game: GameId,
    split: Split,
    scoring_set: GameScoringSet,
    per_deck: Mapping[DeckAucView, np.ndarray],
) -> list[tuple[object, ...]]:
    """Private helper - single consumer is write_encoder_scores. One row
    per (view, deck), a NaN AUC written blank.

    Inputs: label, game, split (the set's), scoring_set (its deck uuids),
        per_deck.
    Output: rows for per_deck.csv. Side effects: none. Exceptions: none.
    """
    if scoring_set.decks is None:
        return []
    uuids = scoring_set.decks.deck_uuids
    return [
        (
            label,
            game.value,
            split.value,
            view.value,
            deck_uuid,
            "" if np.isnan(auc) else auc,
        )
        for view, values in per_deck.items()
        for deck_uuid, auc in zip(uuids, values.tolist())
    ]


def _log_scored_game(game: GameId, scored: ScoredGame) -> None:
    """Private helper - single consumer is scored_games. Inputs: game,
    scored. Output: none. Side effects: logs one line. Exceptions: none."""
    decks = scored.scoring_set.decks
    _logger.info(
        "%s (%s, %s): %s, %d population rows",
        game.value,
        scored.assignment.role.value,
        scored.assignment.split.value,
        "no decks" if decks is None else f"{decks.deck_count} decks",
        len(scored.scoring_set.population_rows),
    )


if __name__ == "__main__":
    raise SystemExit(main())
