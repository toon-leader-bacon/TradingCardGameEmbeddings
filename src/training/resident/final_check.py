"""The offline final check: resident checkpoints scored on TEST, once.

Each checkpoint is scored on the TEST split of the games named: a game
its diets trained (trained_games.json) on its TEST decks (every tier's
cards visible), a TEST-tier held-out game whole. A VALIDATION-tier
held-out game is refused (HoldoutSpec.scored_splits: swept rounds score
it), and so is a game a checkpoint neither trained nor holds out at
TEST (its numbers would sit beside trained ones under the same name).
Every checkpoint must share one holdout (its holdout.json).

The games' TEST scoring sets (game_scoring.scoring_set_of) are built
once, over today's snapshots. Per checkpoint: the model
(load_chunked_checkpoint, in eval mode), its own X
(ChunkTables.build_for_model: the model's registry and frozen stages, a
game it never saw with NO_KEY keys) and GameEmbeddingScorer's scalars
(<game>.<scalar> and mean.<scalar>, as the round scores name them).

Writes <root>/<name>/:
    settings.json   the holdout, games, deck sample, label sources and
                    each game's card and deck snapshot stamps; a re-run
                    with other settings (or re-ingested data) is refused
    scores.csv      checkpoint, directory, scalar, value; a checkpoint's
                    rows in one write
A checkpoint label already in scores.csv is skipped (TEST is scored
once); the same label for another directory is refused.
"""

import csv
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, NamedTuple

import torch

from src.data_refinement.deck_box.deck_box_catalog import MAIN_BOX, deck_box_path
from src.data_refinement.snapshots.chunk_snapshot import ChunkSnapshot
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.game_scores import MEAN_PREFIX
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.json_types import JsonObject
from src.schema.splits import Split
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.model_spec import FeatureCacheSpec
from src.training.recording.checkpointer import load_checkpoint_holdout
from src.training.resident.chunked_checkpoint import (
    load_chunked_checkpoint,
    load_trained_games,
)
from src.training.resident.game_scoring import GameDecks, LabelSource, scoring_set_of
from src.training.resident.round_scoring import GameEmbeddingScorer
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables

_logger = logging.getLogger(__name__)

SETTINGS_FILE = "settings.json"
SCORES_FILE = "scores.csv"
SCORES_HEADER = ("checkpoint", "directory", "scalar", "value")
# Characters a config name may not hold (it names one directory)
_PATH_CHARACTERS = frozenset("/\\:")


@dataclass(frozen=True)
class FinalCheckpoint:
    """One checkpoint to score: its label (scores.csv's checkpoint, unique)
    and its directory (save_chunked_model's).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: none.
    """

    label: str
    directory: Path


@dataclass(frozen=True)
class FinalCheckConfig:
    """The final check's YAML, parsed (config_parsing/final_check_parsing.py,
    which checks the label sources against the games).

    name: the output directory's name under the root (one plain name).
    device: where X, the model and the scoring sets go.
    feature_cache: a cache for the frozen stages (None: none).
    checkpoints: at least one, labels distinct.
    games: at least one, distinct, in file order.
    decks: the deck sample. labels: label sources of listed games.
    embed_rows: rows per model call (>= 1).

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError on construction for a name that is not one
        plain directory name, no checkpoint or game, a repeated label or
        game, or embed_rows < 1.
    """

    name: str
    device: torch.device
    feature_cache: FeatureCacheSpec | None
    checkpoints: tuple[FinalCheckpoint, ...]
    games: tuple[GameId, ...]
    decks: EvaluationDeckSpec
    labels: tuple[LabelSource, ...]
    embed_rows: int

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


class FinalGame(NamedTuple):
    """One game's TEST scoring set (on the device) and the stamps of the
    snapshots it came from (settings.json's record of the data)."""

    scoring_set: GameScoringSet
    stamps: JsonObject


def run_final_check(config: FinalCheckConfig, shelf: CardShelf, root: Path) -> Path:
    """Score every checkpoint of config not yet in the output's scores.csv
    on TEST (module docstring).

    Inputs: config, shelf (card and deck snapshots, split indexes), root
        (the output directory's parent).
    Output: the output directory (root / config.name).
    Side effects: creates the directory and settings.json, or checks the
        settings against it; builds the scoring sets once; loads each
        pending checkpoint and builds its X (encoding texts its feature
        cache lacks); appends to scores.csv after each checkpoint; logs.
    Exceptions: ValueError for checkpoints with differing holdouts, a
        game without a TEST split, a game a pending checkpoint neither
        trained nor holds out at TEST, settings that differ from an
        earlier run's, or a scored label naming another directory; as
        load_chunked_checkpoint, scoring_set_of and GameEmbeddingScorer.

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
        require_trained_games(checkpoint, config.games, holdout)

    # Each pending checkpoint: scored, then its rows written in one write
    sets = [final.scoring_set for final in games.values()]
    for checkpoint in pending:
        scalars = score_checkpoint(checkpoint, sets, config, shelf)
        output.append(checkpoint, scalars)
        _log_scalars(checkpoint.label, scalars)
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
    the deck sample, the label sources and each game's snapshot stamps,
    as sorted JSON (embed_rows, the device and the cache change no score).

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
        "labels": labels,
        "snapshots": {game.value: value for game, value in stamps.items()},
    }
    return json.dumps(document, indent=2, sort_keys=True)


def score_checkpoint(
    checkpoint: FinalCheckpoint,
    sets: list[GameScoringSet],
    config: FinalCheckConfig,
    shelf: CardShelf,
) -> dict[str, float]:
    """One checkpoint's TEST scalars over the sets' games.

    Inputs: checkpoint, sets (final_games_of's, on config.device),
        config, shelf (chunk snapshots).
    Output: scalar name -> value (GameEmbeddingScorer's names).
    Side effects: loads the model; builds its X; on CUDA, empties the
        allocator's cache after dropping them.
    Exceptions: as load_chunked_checkpoint, ChunkTables.build_for_model
        and GameEmbeddingScorer.

    Example:
        >>> score_checkpoint(checkpoint, sets, config, CardShelf())["mean.deck_auc.all"]
        0.71
    """
    model = load_chunked_checkpoint(
        checkpoint.directory, config.device, config.feature_cache
    )

    # The model's own X over the games, then the scalars (load_chunked_checkpoint
    # returns the model in eval mode)
    tables = _model_tables(model, config.games, shelf, config.device)
    scorer = GameEmbeddingScorer(
        CardAssembler(tables, extra_slots=0), sets, config.embed_rows
    )
    with torch.no_grad():
        result = dict(scorer.scalars(model))

    # Free the model and X before the next checkpoint loads
    del scorer, tables, model
    if config.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


class FinalCheckOutput:
    """The output directory: settings.json fixed on first use, scores.csv
    appended to per checkpoint."""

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
        """The checkpoints scores.csv lacks, in order; the scored ones are
        logged as skipped.

        Inputs: checkpoints. Output: tuple.
        Side effects: reads scores.csv; logs.
        Exceptions: ValueError for a scores.csv with another header, or a
            scored label recorded with another directory.

        Example:
            >>> output.pending(config.checkpoints)
            (FinalCheckpoint(label='base_s1', directory=...),)
        """
        scored = self._scored_directories()
        result: list[FinalCheckpoint] = []
        for checkpoint in checkpoints:
            directory = scored.get(checkpoint.label)
            if directory is None:
                result.append(checkpoint)
                continue
            if directory != checkpoint.directory.as_posix():
                raise ValueError(
                    f"label {checkpoint.label!r} was scored for {directory}, not "
                    f"{checkpoint.directory.as_posix()}; give the checkpoint a new label"
                )
            _logger.info("%s already scored on TEST; skipped", checkpoint.label)
        return tuple(result)

    def append(self, checkpoint: FinalCheckpoint, scalars: Mapping[str, float]) -> None:
        """Append one row per scalar (sorted by name) for checkpoint, the
        header first when the file is new, in one write.

        Inputs: checkpoint, scalars. Output: none.
        Side effects: appends to scores.csv. Exceptions: OSError.

        Example:
            >>> output.append(checkpoint, {"mean.deck_auc.all": 0.71})
        """
        path = self._directory / SCORES_FILE
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        if not path.exists():
            writer.writerow(SCORES_HEADER)
        directory = checkpoint.directory.as_posix()
        for name in sorted(scalars):
            writer.writerow((checkpoint.label, directory, name, f"{scalars[name]:.6f}"))
        with path.open("a", encoding="utf-8", newline="") as file:
            file.write(buffer.getvalue())

    def _scored_directories(self) -> dict[str, str]:
        """Each label scores.csv holds -> its directory (empty without the
        file).

        Private helper - single caller is pending.
        Inputs: none. Output: dict. Side effects: reads scores.csv.
        Exceptions: ValueError for another header or a label with two
            directories.
        """
        path = self._directory / SCORES_FILE
        result: dict[str, str] = {}
        if not path.exists():
            return result
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        if not rows or tuple(rows[0]) != SCORES_HEADER:
            raise ValueError(f"{path} does not start with {list(SCORES_HEADER)}")
        for label, directory, *_ in rows[1:]:
            if result.setdefault(label, directory) != directory:
                raise ValueError(f"{path}: label {label!r} has two directories")
        return result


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
