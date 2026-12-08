"""The final check's YAML -> FinalCheckConfig (training/resident/final_check.py).

name: final_2026_12                # data/evaluations/<name>/
device: cuda
feature_cache: {ram: {capacity_mib: 4096}}   # optional, tiers only
embed_rows: 4096                   # optional: rows per model call
checkpoints:
  - {label: base_s0, directory: data/runs/<run>/<phase>_round<NNNN>}
games: [mtg, lorcana, gundam]      # trained or TEST-tier held out
decks: {count: 1000, seed: 0, min_cards: 4}
labels:
  - {game: gundam, grouping: color, parquets: [data/metrics/...parquet]}
"""

from pathlib import Path

from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.config_parsing.model_parsing import parse_pooled_feature_cache
from src.training.config_parsing.plan_parsing import parse_device, parse_game
from src.training.config_parsing.scoring_parsing import (
    parse_deck_sample,
    parse_label_sources,
)
from src.training.resident.final_check import FinalCheckConfig, FinalCheckpoint

# Rows per model call when embed_rows is absent
DEFAULT_FINAL_EMBED_ROWS = 4096


def parse_final_check(section: ConfigSection) -> FinalCheckConfig:
    """The document's root (module docstring) -> FinalCheckConfig, every
    key read.

    Inputs: section (the document's root).
    Output: FinalCheckConfig.
    Side effects: marks keys read.
    Exceptions: ValueError naming the location for a missing, bad or
        unknown key, an unknown game, a label of an unlisted game, or
        FinalCheckConfig's refusals.

    Example:
        >>> parse_final_check(ConfigSection(document, "final_check")).games
        (<GameId.MTG: 'mtg'>, <GameId.GUNDAM: 'gundam'>)
    """
    # Run-wide values
    device = parse_device(
        section.required("device", str), section.location_of("device")
    )
    feature_cache = None
    if section.has("feature_cache"):
        feature_cache = parse_pooled_feature_cache(
            section.required_section("feature_cache")
        )

    # The checkpoints, the games and what they are scored on
    checkpoints = tuple(
        _checkpoint_of(entry) for entry in section.required_section_list("checkpoints")
    )
    where = section.location_of("games")
    games = tuple(
        parse_game(name, where) for name in section.required_str_list("games")
    )
    decks = parse_deck_sample(section)
    labels = parse_label_sources(section, frozenset(games))
    result = construct_at(
        section.where,
        lambda: FinalCheckConfig(
            name=section.required("name", str),
            device=device,
            feature_cache=feature_cache,
            checkpoints=checkpoints,
            games=games,
            decks=decks,
            labels=labels,
            embed_rows=section.optional("embed_rows", int, DEFAULT_FINAL_EMBED_ROWS),
        ),
    )
    section.reject_unread_keys()
    return result


def _checkpoint_of(entry: ConfigSection) -> FinalCheckpoint:
    """One `{label, directory}` entry -> FinalCheckpoint.

    Private helper - single caller is parse_final_check.
    Inputs: entry. Output: FinalCheckpoint. Side effects: marks keys read.
    Exceptions: ValueError naming the entry for a missing or unread key.
    """
    result = FinalCheckpoint(
        entry.required("label", str), Path(entry.required("directory", str))
    )
    entry.reject_unread_keys()
    return result
