"""compare_deck_aucs: a candidate encoder's deck AUC against one or more
baselines, paired deck by deck, from DeckRetrievalAuc's per_deck.csv files.

Two encoders scored in one evaluation run are scored on the same decks, so
each deck gives one paired difference. Encoders differ in which decks are
easy far less than decks differ from each other, so the paired difference
has a much narrower interval than the gap between two independent
intervals. Several baselines (e.g. untrained controls under different
seeds) are averaged deck by deck first, so the comparison is against the
control mean, not one control seed.

Means follow DeckRetrievalAuc's: unweighted over decks within a game, then
over games. On paired decks, the mean difference is exactly the difference
of the two encoders' deck AUCs restricted to those decks.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

_OVERALL_KEY = "delta_deck_auc"
_LOWER_PERCENTILE = 2.5
_UPPER_PERCENTILE = 97.5
# (per_deck.csv column, scalar key suffix) for the per-tier differences
_TIER_COLUMNS = (
    ("auc_train_anchor", "train_anchor"),
    ("auc_heldout_anchor", "heldout_anchor"),
)
_REQUIRED_COLUMNS = ("deck_uuid", "source_game", "auc")


@dataclass(frozen=True)
class _DeckRow:
    """One per_deck.csv row: its game, overall AUC and per-tier AUCs (None
    where the deck had no anchor of that tier)."""

    source_game: str
    auc: float
    tier_aucs: dict[str, float | None]


def compare_deck_aucs(
    candidate_csv: Path,
    baseline_csvs: Sequence[Path],
    bootstrap_draws: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """The candidate's per-deck AUC minus the baselines' per-deck mean,
    summarized over the decks every file scored.

    Inputs:
        candidate_csv: the candidate encoder's per_deck.csv.
        baseline_csvs: one or more baseline per_deck.csv files from the
            same evaluation run (same decks); averaged per deck.
        bootstrap_draws: draws for each 95% interval (>= 1).
        seed: seeds the bootstrap.
    Output: scalars:
        "delta_deck_auc" (+ "_lo95", "_hi95"): macro mean of per-deck
            differences, with a percentile bootstrap interval (decks
            resampled with replacement within each game, paired);
        "delta_deck_auc.<game>" (+ "_lo95", "_hi95") per game;
        "delta_deck_auc.train_anchor" / ".heldout_anchor": the same over
            the per-tier AUCs, decks with that tier in every file only (no
            interval; left out when no deck has it);
        "candidate_wins": share of paired decks where the candidate's AUC
            is higher (ties count 1/2);
        "n_paired_decks", "n_unpaired_decks" (decks missing from some
            file, left out), "n_baselines".
    Side effects: reads the CSV files.
    Exceptions: ValueError if baseline_csvs is empty, bootstrap_draws < 1,
        a file lacks a required column or repeats a deck, one deck's game
        differs between files, or no deck is in every file; OSError if a
        file cannot be read.

    Example:
        >>> compare_deck_aucs(
        ...     Path("intrinsic/trained/deck_auc/per_deck.csv"),
        ...     [Path("intrinsic/control_s0/deck_auc/per_deck.csv"),
        ...      Path("intrinsic/control_s1/deck_auc/per_deck.csv")],
        ... )["delta_deck_auc"]
        0.042
    """
    if not baseline_csvs:
        raise ValueError("need at least one baseline per_deck.csv")
    if bootstrap_draws < 1:
        raise ValueError(f"bootstrap_draws must be >= 1, got {bootstrap_draws}")

    # Read every file, then keep the decks all of them scored
    candidate = _read_per_deck_csv(candidate_csv)
    baselines = [_read_per_deck_csv(path) for path in baseline_csvs]
    every_deck = set(candidate).union(*baselines)
    paired = sorted(set(candidate).intersection(*baselines))
    if not paired:
        raise ValueError("no deck is in every per_deck.csv: were they one run's?")
    _require_same_games(paired, candidate, baselines)

    # Per-deck differences against the baselines' per-deck mean
    deltas_by_game: dict[str, list[float]] = {}
    for deck in paired:
        baseline_auc = float(np.mean([baseline[deck].auc for baseline in baselines]))
        game = candidate[deck].source_game
        deltas_by_game.setdefault(game, []).append(candidate[deck].auc - baseline_auc)

    result = _summarize(
        {game: np.array(values) for game, values in deltas_by_game.items()},
        bootstrap_draws,
        np.random.default_rng(seed),
    )
    result.update(_tier_deltas(paired, candidate, baselines))
    all_deltas = np.concatenate([np.array(v) for v in deltas_by_game.values()])
    result["candidate_wins"] = float(
        np.mean((all_deltas > 0) + 0.5 * (all_deltas == 0))
    )
    result["n_paired_decks"] = float(len(paired))
    result["n_unpaired_decks"] = float(len(every_deck) - len(paired))
    result["n_baselines"] = float(len(baselines))
    return result


def _read_per_deck_csv(path: Path) -> dict[str, _DeckRow]:
    """Inputs: path (a DeckRetrievalAuc per_deck.csv). Output: deck_uuid
    -> _DeckRow. Side effects: reads path. Exceptions: ValueError naming
    path for a missing column or a repeated deck; OSError."""
    result: dict[str, _DeckRow] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(_REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        for record in reader:
            deck = record["deck_uuid"]
            if deck in result:
                raise ValueError(f"{path} repeats deck {deck}")
            result[deck] = _DeckRow(
                source_game=record["source_game"],
                auc=float(record["auc"]),
                tier_aucs={
                    column: _optional_float(record.get(column))
                    for column, _ in _TIER_COLUMNS
                },
            )
    return result


def _optional_float(cell: str | None) -> float | None:
    """Inputs: a CSV cell (absent or blank: None). Output: float | None.
    Side effects: none. Exceptions: ValueError for a non-number."""
    return None if cell is None or cell == "" else float(cell)


def _require_same_games(
    decks: Sequence[str],
    candidate: dict[str, _DeckRow],
    baselines: Sequence[dict[str, _DeckRow]],
) -> None:
    """Inputs: paired decks, the parsed files. Output: None. Side effects:
    none. Exceptions: ValueError naming the first deck whose game differs
    between files (the files are not from one run)."""
    for deck in decks:
        games = {candidate[deck].source_game}
        games.update(baseline[deck].source_game for baseline in baselines)
        if len(games) > 1:
            raise ValueError(f"deck {deck} has different games: {sorted(games)}")


def _summarize(
    deltas_by_game: dict[str, np.ndarray], draws: int, rng: np.random.Generator
) -> dict[str, float]:
    """Inputs: per-game per-deck differences (non-empty), draws, rng.
    Output: the overall and per-game means, each with its 95% interval
    (the overall draws average each game's draws, as deck_auc's do).
    Side effects: advances rng. Exceptions: none."""
    result: dict[str, float] = {}
    draws_by_game = []
    for game in sorted(deltas_by_game):
        deltas = deltas_by_game[game]
        key = f"{_OVERALL_KEY}.{game}"
        result[key] = float(deltas.mean())
        picks = rng.integers(0, len(deltas), size=(draws, len(deltas)))
        game_draws = deltas[picks].mean(axis=1)
        _add_interval(result, key, game_draws)
        draws_by_game.append(game_draws)
    result[_OVERALL_KEY] = float(
        np.mean([deltas.mean() for deltas in deltas_by_game.values()])
    )
    _add_interval(result, _OVERALL_KEY, np.mean(draws_by_game, axis=0))
    return result


def _tier_deltas(
    decks: Sequence[str],
    candidate: dict[str, _DeckRow],
    baselines: Sequence[dict[str, _DeckRow]],
) -> dict[str, float]:
    """Inputs: paired decks, the parsed files. Output: per tier, the macro
    mean difference over decks whose tier AUC is in every file; a tier no
    such deck has is left out. Side effects: none. Exceptions: none."""
    result: dict[str, float] = {}
    for column, suffix in _TIER_COLUMNS:
        by_game: dict[str, list[float]] = {}
        for deck in decks:
            candidate_value = candidate[deck].tier_aucs[column]
            baseline_values = [
                value
                for baseline in baselines
                if (value := baseline[deck].tier_aucs[column]) is not None
            ]
            # Only decks with this tier in every file
            if candidate_value is None or len(baseline_values) < len(baselines):
                continue
            delta = candidate_value - float(np.mean(baseline_values))
            by_game.setdefault(candidate[deck].source_game, []).append(delta)
        if by_game:
            game_means = [float(np.mean(v)) for v in by_game.values()]
            result[f"{_OVERALL_KEY}.{suffix}"] = float(np.mean(game_means))
    return result


def _add_interval(scalars: dict[str, float], key: str, draw_means: np.ndarray) -> None:
    """Set key + "_lo95" / "_hi95" to draw_means' 2.5th and 97.5th
    percentiles. Inputs: scalars (mutated), key, draw_means. Output: None.
    Side effects: writes two keys. Exceptions: none."""
    lower, upper = np.percentile(draw_means, [_LOWER_PERCENTILE, _UPPER_PERCENTILE])
    scalars[f"{key}_lo95"] = float(lower)
    scalars[f"{key}_hi95"] = float(upper)
