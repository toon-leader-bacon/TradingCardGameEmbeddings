"""The check both trainers make before building anything: token-whitening
stats fitted for this run."""

from pathlib import Path

from src.encoder_model.whitening.whitening_stats import WhiteningStats
from src.schema.holdout import HoldoutSpec


def require_whitening_fits(
    stats_path: Path, text_encoder: str, holdout: HoldoutSpec
) -> None:
    """Refuse token-whitening stats the run cannot use: fitted on another
    text encoder than text_encoder, or under other card tiers than the
    run's (their sample may include this run's VALIDATION or TEST cards;
    the deck split does not matter).

    Inputs: stats_path, text_encoder (the run's checkpoint name), holdout
        (the run's).
    Output: none. Side effects: reads the stats file.
    Exceptions: ValueError on either mismatch; FileNotFoundError for a
        missing file.

    Example:
        >>> require_whitening_fits(Path("data/whitening/run.pt"), checkpoint, holdout)
    """
    stats = WhiteningStats.load(stats_path)
    stats.require_fitted_on(text_encoder)
    # Only card tiers matter: the fit sampled TRAIN-tier cards, never decks
    if stats.holdout.card_tier_key() != holdout.card_tier_key():
        raise ValueError(
            f"{stats_path} was fitted under card tiers "
            f"{stats.holdout.card_tier_key()}, but this run uses "
            f"{holdout.card_tier_key()}; refit it with "
            "scripts/fit_whitening.py --holdout-from <this config>"
        )
