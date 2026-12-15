"""The offline final check: resident checkpoints scored on TEST, once.

Each checkpoint is scored on the TEST split of the games named: a game
its diets trained (trained_games.json) on its TEST decks (every tier's
cards visible), a TEST-tier held-out game whole. A VALIDATION-tier
held-out game is refused (HoldoutSpec.scored_splits: swept rounds score
it), and so is a game a checkpoint neither trained nor holds out at
TEST (its numbers would sit beside trained ones under the same name).
Every checkpoint must share one holdout (its holdout.json).

An entry is a checkpoint as trained, or a control built from one
(final_encoders: untrained, its trainable weights freshly initialised;
frozen_mean, the text encoder alone); a control is scored over the same
X as its checkpoint and is not checked against trained_games.json.

The games' TEST scoring sets (game_scoring.scoring_set_of) are built
once, over today's snapshots. Per entry: the model (its kind's
FinalEncoder, in eval mode), its own X (ChunkTables.build_for_model: the
model's registry and frozen stages, a game it never saw with NO_KEY
keys) and GameEmbeddingScorer's game scores (<game>.<scalar> and
mean.<scalar>, as the round scores name them). Each entry rebuilds its
frozen stages, so without a feature cache disk tier every entry
re-encodes every chunk text (logged as a warning for two or more).

Writes <root>/<name>/:
    settings.json   the holdout, games, deck sample, bootstrap draws,
                    label sources and each game's card and deck snapshot
                    stamps; a re-run with other settings (or re-ingested
                    data) is refused
    per_deck.csv    checkpoint, game, view, deck_uuid, auc (blank: NaN),
                    for paired comparisons between entries
    scores.csv      checkpoint, directory, kind, scalar, value, lo95,
                    hi95: a game's deck AUC rows carry a 95% bootstrap
                    interval over its decks (decks resampled, one
                    generator per game seeded by the deck seed and the
                    game, so an interval never depends on the other
                    games); other rows leave them blank
An entry's per_deck.csv rows are written before its scores.csv rows, so
scores.csv is the commit: a label already in it is skipped (TEST is
scored once), and the same label for another directory or kind is
refused. A crash between the two writes leaves per_deck.csv rows that
the re-run writes again.
"""

import csv
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence
from uuid import UUID

import numpy as np
import torch

from src.data_refinement.deck_box.deck_box_catalog import MAIN_BOX, deck_box_path
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.deck_auc import DeckAucView
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    GameScores,
    deck_auc_name,
    game_scalar_name,
    macro_means,
)
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.evaluation.bootstrap_intervals import bootstrap_interval
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.json_types import JsonObject
from src.schema.splits import Split
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.model_spec import FeatureCacheSpec
from src.training.recording.checkpointer import load_checkpoint_holdout
from src.training.resident.chunked_checkpoint import load_trained_games
from src.training.resident.final_encoders import FinalEncoderKind, TrainedCheckpoint
from src.training.resident.game_scoring import GameDecks, LabelSource, scoring_set_of
from src.training.resident.round_scoring import GameEmbeddingScorer
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables

_logger = logging.getLogger(__name__)

SETTINGS_FILE = "settings.json"
SCORES_FILE = "scores.csv"
SCORES_HEADER = ("checkpoint", "directory", "kind", "scalar", "value", "lo95", "hi95")
PER_DECK_FILE = "per_deck.csv"
PER_DECK_HEADER = ("checkpoint", "game", "view", "deck_uuid", "auc")
# Bootstrap draws per interval when the config gives none
DEFAULT_BOOTSTRAP_DRAWS = 1000
# Characters a config name may not hold (it names one directory)
_PATH_CHARACTERS = frozenset("/\\:")


@dataclass(frozen=True)
class FinalCheckpoint:
    """One entry to score: its label (scores.csv's checkpoint, unique),
    its directory (save_chunked_model's) and its kind (the checkpoint as
    trained, or a control built from it).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    label: str
    directory: Path
    kind: FinalEncoderKind = TrainedCheckpoint()


@dataclass(frozen=True)
class FinalCheckConfig:
    """The final check's YAML, parsed (config_parsing/final_check_parsing.py,
    which checks the label sources against the games).

    name: the output directory's name under the root (one plain name).
    device: where X, the model and the scoring sets go.
    feature_cache: a cache for the frozen stages (None: none).
    checkpoints: at least one, labels distinct.
    games: at least one, distinct, in file order.
    decks: the deck sample (its seed also seeds the bootstrap).
    labels: label sources of listed games.
    embed_rows: rows per model call (>= 1).
    bootstrap_draws: draws per deck AUC interval (>= 1).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError on construction for a name that is not one
        plain directory name, no checkpoint or game, a repeated label or
        game, embed_rows < 1, bootstrap_draws < 1, or a negative deck
        seed (it seeds the bootstrap's generators).
    """

    name: str
    device: torch.device
    feature_cache: FeatureCacheSpec | None
    checkpoints: tuple[FinalCheckpoint, ...]
    games: tuple[GameId, ...]
    decks: EvaluationDeckSpec
    labels: tuple[LabelSource, ...]
    embed_rows: int
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: as the class docstring."""
        if (
            not self.name
            or self.name in {".", ".."}
            or _PATH_CHARACTERS & set(self.name)
        ):
            raise ValueError(f"name {self.name!r} must be one plain directory name")
        if not self.checkpoints:
            raise ValueError("a final check needs a checkpoint")
        if not self.games:
            raise ValueError("a final check needs a game")
        labels = [checkpoint.label for checkpoint in self.checkpoints]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            raise ValueError(f"checkpoint labels repeat: {repeated}")
        if len(set(self.games)) != len(self.games):
            raise ValueError(f"games repeat: {[game.value for game in self.games]}")
        if self.embed_rows < 1:
            raise ValueError(f"embed_rows must be >= 1, got {self.embed_rows}")
        if self.decks.seed < 0:
            raise ValueError(
                f"decks.seed must be >= 0 (it seeds the bootstrap), got "
                f"{self.decks.seed}"
            )
        if self.bootstrap_draws < 1:
            raise ValueError(
                f"bootstrap_draws must be >= 1, got {self.bootstrap_draws}"
            )


class FinalGame(NamedTuple):
    """One game's TEST scoring set (on the device) and the stamps of the
    snapshots it came from (settings.json's record of the data)."""

    scoring_set: GameScoringSet
    stamps: JsonObject


@dataclass(frozen=True, eq=False)
class HostGameScores:
    """One game's scores for one entry, on the host.

    game: the scored game.
    scalars: per-game scalar name -> finite value (GameScores.host_scalars).
    per_deck: view -> float64 [g] per-deck AUCs (NaN: nothing to score in
        that view); empty without decks.
    deck_uuids: one per deck, in per_deck's order; empty without decks.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    game: GameId
    scalars: Mapping[str, float]
    per_deck: Mapping[DeckAucView, np.ndarray]
    deck_uuids: tuple[UUID, ...]

    @classmethod
    def of(cls, scores: GameScores, scoring_set: GameScoringSet) -> "HostGameScores":
        """scores (scoring_set's) read back to the host.

        Inputs: scores, scoring_set (the set they scored: its deck uuids).
        Output: HostGameScores.
        Side effects: host reads (the scalars, then each view's AUCs).
        Exceptions: none.

        Example:
            >>> HostGameScores.of(scores, scoring_set).scalars["deck_auc.all"]
            0.71
        """
        decks = scoring_set.decks
        return cls(
            scores.game,
            scores.host_scalars(),
            {
                view: values.double().cpu().numpy()
                for view, values in scores.per_deck.items()
            },
            () if decks is None else decks.deck_uuids,
        )

    def deck_auc_intervals(
        self, draws: int, rng: np.random.Generator
    ) -> dict[str, tuple[float, float]]:
        """Each reported deck AUC scalar's 95% bootstrap interval over its
        view's finite per-deck values (bootstrap_interval), by per-game
        scalar name; a view not reported has none.

        Inputs: draws (>= 1), rng (advanced; one per game).
        Output: dict. Side effects: advances rng. Exceptions: none.

        Example:
            >>> host.deck_auc_intervals(1000, rng)["deck_auc.all"]
            (0.68, 0.74)
        """
        result: dict[str, tuple[float, float]] = {}
        for view, values in self.per_deck.items():
            name = deck_auc_name(view)
            finite = values[np.isfinite(values)]
            if name in self.scalars and len(finite):
                result[name] = bootstrap_interval(finite, draws, rng)
        return result


@dataclass(frozen=True, eq=False)
class CheckpointScores:
    """One entry's scores, one HostGameScores per game in config.games'
    order (score_checkpoint's).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    games: tuple[HostGameScores, ...]

    def scalars(self) -> dict[str, float]:
        """Every scalar as a round names it: "<game>.<scalar>" per game,
        then "mean.<scalar>" (macro_means over the games that have it).

        Inputs: none. Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> scores.scalars()["mean.deck_auc.all"]
            0.71
        """
        result = {
            game_scalar_name(host.game, name): value
            for host in self.games
            for name, value in host.scalars.items()
        }
        result.update(macro_means([host.scalars for host in self.games]))
        return result

    def intervals(self, draws: int, seed: int) -> dict[str, tuple[float, float]]:
        """Every game's deck AUC intervals (HostGameScores.deck_auc_intervals)
        by "<game>.<scalar>"; one generator per game, seeded by (seed, the
        game's name), so a game's intervals never depend on the others.

        Inputs: draws (>= 1), seed (the deck sample's).
        Output: dict. Side effects: none. Exceptions: none.

        Example:
            >>> scores.intervals(1000, 0)["mtg.deck_auc.all"]
            (0.68, 0.74)
        """
        result: dict[str, tuple[float, float]] = {}
        for host in self.games:
            rng = np.random.default_rng([seed, *host.game.value.encode()])
            for name, pair in host.deck_auc_intervals(draws, rng).items():
                result[game_scalar_name(host.game, name)] = pair
        return result


def run_final_check(config: FinalCheckConfig, shelf: CardShelf, root: Path) -> Path:
    """Score every checkpoint of config not yet in the output's scores.csv
    on TEST (module docstring).

    Inputs: config, shelf (card and deck snapshots, split indexes), root
        (the output directory's parent).
    Output: the output directory (root / config.name).
    Side effects: creates the directory and settings.json, or checks the
        settings against it; builds the scoring sets once; loads each
        pending entry and builds its X (encoding texts its feature cache
        lacks); appends to per_deck.csv then scores.csv after each entry;
        logs (a warning for two or more pending entries without a disk
        tier).
    Exceptions: ValueError for checkpoints with differing holdouts, a
        game without a TEST split, a game a pending trained checkpoint
        neither trained nor holds out at TEST, settings that differ from
        an earlier run's, or a scored label naming another directory or
        kind; as the kinds' loaded, scoring_set_of and
        GameEmbeddingScorer.

    Example:
        >>> run_final_check(config, CardShelf(), Path("data/evaluations"))
        PosixPath('data/evaluations/final_2026_12')
    """
    # Validate: one holdout, every game has a TEST split under it
    holdout = shared_holdout(config.checkpoints)
    require_final_games(config.games, holdout)

    # The scoring sets, once; the output directory, its settings checked
    games = final_games_of(config, holdout, shelf)
    stamps = {game: final.stamps for game, final in games.items()}
    output = FinalCheckOutput(
        root / config.name, final_settings_json(config, holdout, stamps)
    )
    pending = output.pending(config.checkpoints)
    for checkpoint in pending:
        if checkpoint.kind.checks_trained_games:
            require_trained_games(checkpoint, config.games, holdout)
    _warn_without_disk_tier(config.feature_cache, len(pending))

    # Each pending entry: scored, then its rows written (scores.csv last)
    sets = [final.scoring_set for final in games.values()]
    for checkpoint in pending:
        scores = score_checkpoint(checkpoint, sets, config, shelf)
        intervals = scores.intervals(config.bootstrap_draws, config.decks.seed)
        output.append(checkpoint, scores, intervals)
        _log_scalars(checkpoint.label, scores.scalars())
    return output.directory


def shared_holdout(checkpoints: tuple[FinalCheckpoint, ...]) -> HoldoutSpec:
    """The holdout every checkpoint was trained under.

    Inputs: checkpoints (at least one). Output: HoldoutSpec.
    Side effects: reads each holdout.json.
    Exceptions: ValueError naming a checkpoint whose holdout differs from
        the first's; FileNotFoundError.

    Example:
        >>> shared_holdout(config.checkpoints).test_games
        frozenset({<GameId.GUNDAM: 'gundam'>})
    """
    first = checkpoints[0]
    result = load_checkpoint_holdout(first.directory)
    for checkpoint in checkpoints[1:]:
        if load_checkpoint_holdout(checkpoint.directory) != result:
            raise ValueError(
                f"checkpoint {checkpoint.label!r} was trained under another holdout "
                f"than {first.label!r}; score them in separate final checks"
            )
    return result


def require_final_games(games: tuple[GameId, ...], holdout: HoldoutSpec) -> None:
    """Raise unless every game has a TEST split (HoldoutSpec.scored_splits):
    a VALIDATION-tier held-out game has none (rounds score it).

    Inputs: games, holdout. Output: none. Side effects: none.
    Exceptions: ValueError naming the games without one.

    Example:
        >>> require_final_games((GameId.MTG, GameId.GUNDAM), holdout)
    """
    untested = [
        game.value for game in games if Split.TEST not in holdout.scored_splits(game)
    ]
    if untested:
        raise ValueError(
            f"{untested} are VALIDATION-tier held-out games: they have no TEST split "
            "(swept rounds score them)"
        )


def require_trained_games(
    checkpoint: FinalCheckpoint, games: tuple[GameId, ...], holdout: HoldoutSpec
) -> None:
    """Raise unless every game is one checkpoint's diets trained or a
    TEST-tier held-out game.

    Inputs: checkpoint, games, holdout. Output: none.
    Side effects: reads trained_games.json.
    Exceptions: ValueError naming the checkpoint and the other games;
        FileNotFoundError for a checkpoint without trained_games.json.

    Example:
        >>> require_trained_games(checkpoint, (GameId.MTG,), holdout)
    """
    trained = load_trained_games(checkpoint.directory)
    other = [
        game.value
        for game in games
        if game not in trained and game not in holdout.test_games
    ]
    if other:
        raise ValueError(
            f"checkpoint {checkpoint.label!r} neither trained nor holds out at TEST "
            f"{other}; its numbers for them would mean neither"
        )


def final_games_of(
    config: FinalCheckConfig, holdout: HoldoutSpec, shelf: CardShelf
) -> dict[GameId, FinalGame]:
    """Each game's TEST scoring set on config.device, with its snapshots'
    stamps.

    Inputs: config, holdout (the shared one), shelf.
    Output: game -> FinalGame, in config.games' order.
    Side effects: opens card and main deck snapshots and split indexes;
        reads label parquets; copies the sets to the device.
    Exceptions: as scoring_set_of.

    Example:
        >>> final_games_of(config, holdout, CardShelf())[GameId.MTG].stamps["decks"]
    """
    result: dict[GameId, FinalGame] = {}
    for game in config.games:
        cards = shelf.card_snapshot(game)
        decks = _game_decks(game, holdout, shelf)
        scoring_set = scoring_set_of(
            cards, holdout, decks, config.labels, config.decks, Split.TEST
        )
        stamps: JsonObject = {
            "cards": cards.stamp.to_json_object(),
            "decks": None if decks is None else decks.snapshot.stamp.to_json_object(),
        }
        result[game] = FinalGame(scoring_set.moved_to(config.device), stamps)
    return result


def final_settings_json(
    config: FinalCheckConfig, holdout: HoldoutSpec, stamps: Mapping[GameId, JsonObject]
) -> str:
    """Everything the scores depend on but the checkpoint list: the
    holdout's content, the games (sorted: their order changes no score),
    the deck sample, the bootstrap draws, the label sources and each
    game's snapshot stamps, as sorted JSON (embed_rows, the device and
    the cache change no score).

    Inputs: config, holdout (the shared one), stamps (final_games_of's).
    Output: str. Side effects: none. Exceptions: none.

    Example:
        >>> json.loads(final_settings_json(config, holdout, stamps))["games"]
        ['gundam', 'mtg']
    """
    labels = sorted(
        [
            source.game.value,
            source.grouping,
            [path.as_posix() for path in source.parquets],
        ]
        for source in config.labels
    )
    document = {
        "holdout": json.loads(holdout.to_json()),
        "games": sorted(game.value for game in config.games),
        "decks": {
            "count": config.decks.count,
            "seed": config.decks.seed,
            "min_cards": config.decks.min_cards,
        },
        "bootstrap_draws": config.bootstrap_draws,
        "labels": labels,
        "snapshots": {game.value: value for game, value in stamps.items()},
    }
    return json.dumps(document, indent=2, sort_keys=True)


def score_checkpoint(
    checkpoint: FinalCheckpoint,
    sets: list[GameScoringSet],
    config: FinalCheckConfig,
    shelf: CardShelf,
) -> CheckpointScores:
    """One entry's TEST scores over the sets' games.

    Inputs: checkpoint, sets (final_games_of's, on config.device),
        config, shelf (chunk snapshots).
    Output: CheckpointScores, one HostGameScores per set, in order.
    Side effects: loads the entry's model (its kind's FinalEncoder);
        builds its X; host reads; on CUDA, empties the allocator's cache
        after dropping them.
    Exceptions: as the kind's loaded, ChunkTables.build_for_model and
        GameEmbeddingScorer.

    Example:
        >>> score_checkpoint(checkpoint, sets, config, shelf).scalars()["mean.x"]
        0.71
    """
    encoder = checkpoint.kind.loaded(
        checkpoint.directory, config.device, config.feature_cache
    )

    # The model's own X over the games, then the scores (every kind's
    # model comes back in eval mode)
    tables = _model_tables(encoder.model, config.games, shelf, config.device)
    scorer = GameEmbeddingScorer(
        CardAssembler(tables, extra_slots=0), sets, config.embed_rows
    )
    with torch.no_grad():
        game_scores = scorer.game_scores(encoder.embedder)
    result = CheckpointScores(
        tuple(
            HostGameScores.of(scores, scoring_set)
            for scores, scoring_set in zip(game_scores, sets)
        )
    )

    # Free the model and X before the next entry loads
    del scorer, tables, encoder, game_scores
    if config.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


class FinalCheckOutput:
    """The output directory: settings.json fixed on first use, per_deck.csv
    then scores.csv appended to per entry."""

    def __init__(self, directory: Path, settings: str) -> None:
        """Inputs: directory, settings (final_settings_json's).
        Output: none.
        Side effects: creates directory and writes settings.json when
            absent.
        Exceptions: ValueError when settings.json holds other settings.

        Example:
            >>> output = FinalCheckOutput(root / "final", settings)
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / SETTINGS_FILE
        if path.exists():
            if path.read_text(encoding="utf-8") != settings:
                raise ValueError(
                    f"{path} holds other settings (games, decks, labels, holdout or "
                    "re-ingested snapshots); score into a new name"
                )
        else:
            path.write_text(settings, encoding="utf-8")
        self._directory = directory

    @property
    def directory(self) -> Path:
        """The directory. Inputs: none. Output: Path. Side effects: none.
        Exceptions: none."""
        return self._directory

    def pending(
        self, checkpoints: tuple[FinalCheckpoint, ...]
    ) -> tuple[FinalCheckpoint, ...]:
        """The entries scores.csv lacks, in order; the scored ones are
        logged as skipped.

        Inputs: checkpoints. Output: tuple.
        Side effects: reads scores.csv; logs.
        Exceptions: ValueError for a scores.csv with another header, or a
            scored label recorded with another directory or kind.

        Example:
            >>> output.pending(config.checkpoints)
            (FinalCheckpoint(label='base_s1', directory=..., kind=...),)
        """
        scored = self._scored_entries()
        result: list[FinalCheckpoint] = []
        for checkpoint in checkpoints:
            recorded = scored.get(checkpoint.label)
            if recorded is None:
                result.append(checkpoint)
                continue
            wanted = (checkpoint.directory.as_posix(), checkpoint.kind.name)
            if recorded != wanted:
                raise ValueError(
                    f"label {checkpoint.label!r} was scored as {recorded[1]} of "
                    f"{recorded[0]}, not {wanted[1]} of {wanted[0]}; give the entry a "
                    "new label"
                )
            _logger.info("%s already scored on TEST; skipped", checkpoint.label)
        return tuple(result)

    def append(
        self,
        checkpoint: FinalCheckpoint,
        scores: CheckpointScores,
        intervals: Mapping[str, tuple[float, float]],
    ) -> None:
        """Append checkpoint's per-deck AUCs to per_deck.csv, then one row
        per scalar (sorted by name, with its interval where intervals has
        one) to scores.csv; each file's header first when it is new, each
        file in one write.

        Inputs: checkpoint, scores, intervals (CheckpointScores.intervals').
        Output: none.
        Side effects: appends to both files. Exceptions: OSError.

        Example:
            >>> output.append(checkpoint, scores, scores.intervals(1000, 0))
        """
        directory = checkpoint.directory.as_posix()

        # The per-deck AUCs first: scores.csv is the commit
        deck_rows = [
            (
                checkpoint.label,
                host.game.value,
                view.value,
                str(deck_uuid),
                "" if np.isnan(auc) else f"{auc:.6f}",
            )
            for host in scores.games
            for view, values in host.per_deck.items()
            for deck_uuid, auc in zip(host.deck_uuids, values.tolist())
        ]
        _append_rows(self._directory / PER_DECK_FILE, PER_DECK_HEADER, deck_rows)

        # One row per scalar, a deck AUC with its interval
        scalars = scores.scalars()
        score_rows: list[tuple[str, ...]] = []
        for name in sorted(scalars):
            interval = intervals.get(name)
            lower, upper = (
                ("", "")
                if interval is None
                else (f"{interval[0]:.6f}", f"{interval[1]:.6f}")
            )
            score_rows.append(
                (
                    checkpoint.label,
                    directory,
                    checkpoint.kind.name,
                    name,
                    f"{scalars[name]:.6f}",
                    lower,
                    upper,
                )
            )
        _append_rows(self._directory / SCORES_FILE, SCORES_HEADER, score_rows)

    def _scored_entries(self) -> dict[str, tuple[str, str]]:
        """Each label scores.csv holds -> (its directory, its kind); empty
        without the file.

        Private helper - single caller is pending.
        Inputs: none. Output: dict. Side effects: reads scores.csv.
        Exceptions: ValueError for another header or a label with two
            directories or kinds.
        """
        path = self._directory / SCORES_FILE
        result: dict[str, tuple[str, str]] = {}
        if not path.exists():
            return result
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        if not rows or tuple(rows[0]) != SCORES_HEADER:
            raise ValueError(
                f"{path} does not start with {list(SCORES_HEADER)}: score into a new "
                "name"
            )
        for label, directory, kind, *_ in rows[1:]:
            if result.setdefault(label, (directory, kind)) != (directory, kind):
                raise ValueError(
                    f"{path}: label {label!r} has two directories or kinds"
                )
        return result


def _append_rows(
    path: Path, header: tuple[str, ...], rows: Sequence[tuple[str, ...]]
) -> None:
    """Append rows to the CSV at path, header first when it is new, in one
    write.

    Private helper - consumers are FinalCheckOutput.append's two files.
    Inputs: path, header, rows. Output: none.
    Side effects: creates or appends to path. Exceptions: OSError.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if not path.exists():
        writer.writerow(header)
    writer.writerows(rows)
    with path.open("a", encoding="utf-8", newline="") as file:
        file.write(buffer.getvalue())


def _warn_without_disk_tier(
    feature_cache: FeatureCacheSpec | None, pending_count: int
) -> None:
    """Warn when two or more entries are pending and no disk tier keeps
    the frozen stages' output between them: each entry rebuilds its
    frozen stages, so each re-encodes every chunk text.

    Private helper - single caller is run_final_check.
    Inputs: feature_cache (the config's), pending_count.
    Output: none. Side effects: logs a warning. Exceptions: none.
    """
    if pending_count >= 2 and (feature_cache is None or feature_cache.disk is None):
        _logger.warning(
            "%d entries to score and no feature_cache disk tier: each re-encodes "
            "every chunk text (add feature_cache: {disk: {path: ..., "
            "capacity_mib: ...}})",
            pending_count,
        )


def _model_tables(
    model: ChunkedCardModel,
    games: tuple[GameId, ...],
    shelf: CardShelf,
    device: torch.device,
) -> ChunkTables:
    """The model's X over games: each game's chunk snapshot under the
    model's chunker, built over the model's registry and frozen stages;
    a game the model never saw is logged (its keys are NO_KEY).

    Private helper - single caller is score_checkpoint.
    Inputs: model, games, shelf, device. Output: ChunkTables on device.
    Side effects: maps chunk snapshots; encodes texts the cache lacks;
        logs.
    Exceptions: StaleSnapshotError; as ChunkTables.build_for_model.
    """
    chunker = model.chunker
    snapshots = {
        game: ChunkSnapshot.open(
            ChunkSnapshot.default_directory(game, chunker.kind),
            shelf.card_snapshot(game),
            chunker,
        )
        for game in games
    }
    unseen = [
        game.value
        for game, snapshot in snapshots.items()
        if snapshot.key_texts and not model.registry.holds_game(game)
    ]
    if unseen:
        _logger.info("the model never saw %s: their keys are NO_KEY", unseen)
    return ChunkTables.build_for_model(snapshots, model.encoder, model.registry, device)


def _game_decks(
    game: GameId, holdout: HoldoutSpec, shelf: CardShelf
) -> GameDecks | None:
    """game's main deck snapshot and its split index under holdout; None
    when the game has no main deck box.

    Private helper - single caller is final_games_of.
    Inputs: game, holdout, shelf. Output: GameDecks or None.
    Side effects: opens the snapshot and split index (shelf caches them).
    Exceptions: as CardShelf.deck_snapshot and deck_split_index.
    """
    box_path = deck_box_path(game, MAIN_BOX)
    if not box_path.exists():
        return None
    snapshot = shelf.deck_snapshot(game, box_path)
    return GameDecks(snapshot, shelf.deck_split_index(snapshot, holdout))


def _log_scalars(label: str, scalars: Mapping[str, float]) -> None:
    """Log label's mean.* scalars on one line.

    Private helper - single caller is run_final_check.
    Inputs: label, scalars. Output: none. Side effects: logs.
    Exceptions: none.
    """
    means = ", ".join(
        f"{name}={value:.4f}"
        for name, value in sorted(scalars.items())
        if name.startswith(MEAN_PREFIX)
    )
    _logger.info("%s on TEST: %s", label, means or "no mean scalar")
