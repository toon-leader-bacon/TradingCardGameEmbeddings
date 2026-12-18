"""The final check's settings: FinalCheckpoint (one entry to score) and
FinalCheckConfig (the parsed YAML; config_parsing/final_check_parsing.py).
The check itself is final_check.py.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.schema.game_id import GameId
from src.training.model_spec import FeatureCacheSpec
from src.training.resident.final_encoders import FinalEncoderKind, TrainedCheckpoint
from src.training.resident.game_scoring import LabelSource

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
