"""The final check's YAML -> FinalCheckConfig (training/resident/final_check_config.py).

name: final_2026_12                # data/evaluations/<name>/
device: cuda
feature_cache:                     # optional, tiers only; with two or more
  disk: {path: data/feature_cache/features.sqlite, capacity_mib: 20480}
                                   # entries, a disk tier saves re-encoding
embed_rows: 4096                   # optional: rows per model call
bootstrap_draws: 1000              # optional: per deck AUC interval
checkpoints:
  - {label: base_s0, directory: data/runs/<run>/<phase>_round<NNNN>}
  # controls, built from a checkpoint (its X, registry, frozen stages)
  - {label: untrained_s0, directory: <same>, control: untrained, seed: 0}
  - {label: frozen_mean, directory: <same>, control: frozen_mean}
games: [mtg, lorcana, gundam]      # trained or TEST-tier held out
decks: {count: 1000, seed: 0, min_cards: 4}   # seed: decks and bootstrap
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
from src.training.resident.final_check_config import (
    DEFAULT_BOOTSTRAP_DRAWS,
    FinalCheckConfig,
    FinalCheckpoint,
)
from src.training.resident.final_encoders import (
    FinalEncoderKind,
    FrozenMeanControl,
    TrainedCheckpoint,
    UntrainedControl,
)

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
            bootstrap_draws=section.optional(
                "bootstrap_draws", int, DEFAULT_BOOTSTRAP_DRAWS
            ),
        ),
    )
    section.reject_unread_keys()
    return result


def _checkpoint_of(entry: ConfigSection) -> FinalCheckpoint:
    """One `{label, directory, control?, seed?}` entry -> FinalCheckpoint.

    Private helper - single caller is parse_final_check.
    Inputs: entry. Output: FinalCheckpoint. Side effects: marks keys read.
    Exceptions: ValueError naming the entry for a missing or unread key
        (seed is read only for control: untrained), or an unknown control.
    """
    result = FinalCheckpoint(
        entry.required("label", str),
        Path(entry.required("directory", str)),
        _kind_of(entry),
    )
    entry.reject_unread_keys()
    return result


def _kind_of(entry: ConfigSection) -> FinalEncoderKind:
    """An entry's control (absent: the checkpoint as trained).

    Private helper - single caller is _checkpoint_of.
    Inputs: entry. Output: FinalEncoderKind. Side effects: marks keys
        read. Exceptions: ValueError naming the location for an unknown
        control.
    """
    control = entry.optional("control", str, "")
    match control:
        case "":
            return TrainedCheckpoint()
        case "untrained":
            return UntrainedControl(entry.optional("seed", int, 0))
        case "frozen_mean":
            return FrozenMeanControl()
        case _:
            raise ValueError(
                f"{entry.location_of('control')}: {control!r} is not a control "
                "(untrained, frozen_mean)"
            )
