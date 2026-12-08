"""Parsers of the run config sections both trainers share: phases,
holdout, the loss weighting keys, regression_loss, the device and game
names. The object config (../run_config.py) and the resident config
(../resident/resident_run_config.py) read these sections the same way.
"""

import math
from typing import Any

import torch

from src.dojos.loss.regression_objective import RegressionLossKind
from src.schema.game_id import GameId
from src.schema.holdout import DEFAULT_DECK_SPLIT_RATIOS, HoldoutSpec
from src.training.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    checked_scalar,
    construct_at,
)
from src.training.config_parsing.diet_parsing import parse_diet
from src.training.learning_rate_schedule import LearningRateSchedule
from src.training.loss_weighting import DEFAULT_BASELINE_FLOOR, LossWeighting
from src.training.plan import DietRule, Phase, SaturationSpec, TableDiet

_TIER_COUNT = 3


def parse_phase(section: ConfigSection, default_dojos: tuple[str, ...]) -> Phase:
    """One phases[] entry -> Phase; "dojos" defaults to default_dojos. A
    table diet names the phase's dojos itself, so "dojos" is then an error.

    Inputs: section (one phases[] entry), default_dojos (the run's
        non-held-out dojos; also what a table's name patterns match).
    Output: Phase.
    Side effects: marks the entry's keys read.
    Exceptions: ValueError, naming the location, for a missing or wrongly
        typed key, a bad diet, "dojos" beside a table diet, an unread key,
        or a value Phase refuses.

    Example:
        >>> parse_phase(phases[0], ("decks.mtg",)).name
        'frozen'
    """
    diet_rule = parse_diet(section.required_section("diet"), default_dojos)
    dojo_names = _phase_dojo_names(section, diet_rule, default_dojos)
    fields: dict[str, Any] = {
        "name": section.required("name", str),
        "dojo_names": dojo_names,
        "diet_rule": diet_rule,
        "encoder_trainable": section.required("encoder_trainable", bool),
        "encoder_lr": section.required("encoder_lr", float),
        "head_lr": section.required("head_lr", float),
        "steps_per_round": section.required("steps_per_round", int),
        "max_rounds": section.required("max_rounds", int),
        "saturation": build_flat_dataclass(
            SaturationSpec, section.required_section("saturation")
        ),
    }
    # A dict (not keywords) so an absent max_grad_norm or lr_schedule keeps
    # Phase's own default rather than a copy of it here
    if section.has("max_grad_norm"):
        fields["max_grad_norm"] = section.required("max_grad_norm", float)
    if section.has("lr_schedule"):
        fields["lr_schedule"] = build_flat_dataclass(
            LearningRateSchedule, section.required_section("lr_schedule")
        )
    section.reject_unread_keys()
    return construct_at(section.where, lambda: Phase(**fields))


def _phase_dojo_names(
    section: ConfigSection, diet_rule: DietRule, default_dojos: tuple[str, ...]
) -> tuple[str, ...]:
    """A phase's dojos: its table diet's, else its "dojos" key, else
    default_dojos.

    Private helper - single caller is parse_phase.
    Inputs: section (the phases[] entry), diet_rule (already parsed),
        default_dojos.
    Output: tuple[str, ...].
    Side effects: marks "dojos" read.
    Exceptions: ValueError if a table-diet phase also lists "dojos".
    """
    if isinstance(diet_rule, TableDiet):
        if section.has("dojos"):
            raise ValueError(
                f"{section.location_of('dojos')}: a table diet names the "
                "phase's dojos itself; drop this list"
            )
        return diet_rule.dojo_names
    if section.has("dojos"):
        return section.required_str_list("dojos")
    return default_dojos


def parse_holdout(section: ConfigSection) -> HoldoutSpec:
    """{"seed", "tier_ratios": [train, validation, test], "held_out_games":
    [GameId values], "validation_games": [GameId values], "deck_split_ratios":
    [train, validation, test]} -> HoldoutSpec; held_out_games and
    validation_games (the held-out games scored as VALIDATION, each also in
    held_out_games) optional (empty), deck_split_ratios optional
    (HoldoutSpec's default).

    Inputs: section ("holdout"). Output: HoldoutSpec.
    Side effects: none.
    Exceptions: ValueError for a ratio list that is not three numbers, or
        an unknown game, or a validation game not held out.

    Example:
        >>> parse_holdout(top.required_section("holdout")).seed
        0
    """
    seed = section.required("seed", int)
    tier_ratios = _parse_ratios(section, "tier_ratios")
    deck_split_ratios = (
        _parse_ratios(section, "deck_split_ratios")
        if section.has("deck_split_ratios")
        else DEFAULT_DECK_SPLIT_RATIOS
    )
    games = _parse_games(section, "held_out_games")
    validation_games = _parse_games(section, "validation_games")
    section.reject_unread_keys()
    return construct_at(
        section.where,
        lambda: HoldoutSpec(
            seed=seed,
            tier_ratios=tier_ratios,
            held_out_games=games,
            deck_split_ratios=deck_split_ratios,
            validation_games=validation_games,
        ),
    )


def _parse_games(section: ConfigSection, key: str) -> frozenset[GameId]:
    """section's optional list of game names under key.

    Private helper - single caller is parse_holdout.
    Inputs: section, key. Output: frozenset (empty when absent).
    Side effects: marks key read. Exceptions: ValueError for an unknown game.
    """
    return frozenset(
        parse_game(value, section.location_of(key))
        for value in section.optional_str_list(key)
    )


def _parse_ratios(section: ConfigSection, key: str) -> tuple[float, float, float]:
    """section[key] as (train, validation, test) ratios.

    Private helper - single caller is parse_holdout.
    Inputs: section, key (a required three-number list).
    Output: three floats. Side effects: marks key read.
    Exceptions: ValueError naming the location if key is missing or not a
        list of three numbers.
    """
    location = section.location_of(key)
    ratios = section.required_list(key)
    if len(ratios) != _TIER_COUNT:
        raise ValueError(f"{location} must have {_TIER_COUNT} numbers")
    train, validation, test = (
        checked_scalar(ratio, float, f"{location}.{index}")
        for index, ratio in enumerate(ratios)
    )
    return (train, validation, test)


def parse_game(value: str, where: str) -> GameId:
    """GameId(value), with a message naming the valid games.

    Inputs: value, where (for the message). Output: GameId.
    Side effects: none. Exceptions: ValueError for an unknown game.

    Example:
        >>> parse_game("mtg", "holdout.held_out_games")
        <GameId.MTG: 'mtg'>
    """
    try:
        return GameId(value)
    except ValueError as error:
        choices = sorted(game.value for game in GameId)
        raise ValueError(
            f"{where}: unknown game {value!r}, want one of {choices}"
        ) from error


def parse_regression_loss(top: ConfigSection) -> RegressionLossKind:
    """The top-level `regression_loss:` key -> RegressionLossKind (default
    mse, today's behavior).

        regression_loss: huber

    Inputs: top (the config's top ConfigSection). Output: RegressionLossKind.
    Side effects: marks the key read.
    Exceptions: ValueError, naming the key's config location, for a value
        that is not one of the kind names.

    Example:
        >>> parse_regression_loss(ConfigSection({"regression_loss": "huber"}, "config"))
        <RegressionLossKind.HUBER: 'huber'>
    """
    return top.optional_choice(
        "regression_loss", RegressionLossKind, RegressionLossKind.MSE
    )


def parse_loss_weighting(top: ConfigSection) -> LossWeighting | None:
    """The `loss_weights:` mapping and `baseline_floor:` scalar at the top
    level of the config -> LossWeighting. Both are optional: no weights and
    the default floor still normalize every dojo by its baseline.

        weight_by_baseline: false    # optional, default true

    `weight_by_baseline: false` returns None (train on the raw loss, the
    weights-off control for an experiment); it is an error to combine it
    with `loss_weights:` or `baseline_floor:`.

        loss_weights:
          cross_game.rarity_tier: 2.0
          mtg.card_cmc: 0.75
        baseline_floor: 0.05

    The weight keys are dojo names (dotted), so `--set` overrides cannot
    address them; edit the file.

    Inputs: top (the config's top ConfigSection).
    Output: LossWeighting, or None when weight_by_baseline is false.
    Side effects: marks the keys read.
    Exceptions: ValueError, naming the key's config location, for a weight
        or floor that is not a finite number > 0 (checked here, so the
        message names the key, before LossWeighting is built), or for
        weights or a floor given alongside weight_by_baseline: false.

    Example:
        >>> parse_loss_weighting(ConfigSection({}, "config")).baseline_floor
        0.05
    """
    # weight_by_baseline: false is the raw-loss control; nothing else may be set
    if not top.optional("weight_by_baseline", bool, True):
        if top.has("loss_weights") or top.has("baseline_floor"):
            raise ValueError(
                f"{top.location_of('weight_by_baseline')} is false, so "
                "loss_weights and baseline_floor have no effect; remove them"
            )
        return None

    weights: dict[str, float] = {}
    section = top.optional_section("loss_weights")
    for name in section.keys():
        weights[name] = read_positive_finite(section, name)
    section.reject_unread_keys()
    floor = read_positive_finite(top, "baseline_floor", DEFAULT_BASELINE_FLOOR)
    return LossWeighting(weights, floor)


def read_positive_finite(
    section: ConfigSection, key: str, default: float | None = None
) -> float:
    """The float at key, which must be finite and > 0.

    Inputs: section, key, default (used when key is absent; None makes the
        key required). Output: float. Side effects: marks key read.
    Exceptions: ValueError naming the key's location if missing without a
        default, wrongly typed, or not finite and > 0.

    Example:
        >>> read_positive_finite(ConfigSection({"floor": 0.1}, "config"), "floor")
        0.1
    """
    if default is None:
        value = section.required(key, float)
    else:
        value = section.optional(key, float, default)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{section.location_of(key)} must be finite and > 0")
    return value


def parse_device(text: str, where: str) -> torch.device:
    """torch.device(text), so a malformed string fails at parse time.

    Inputs: text (e.g. "cuda", "cuda:0", "cpu"), where (for the message).
    Output: torch.device.
    Side effects: none (availability is the driver's check).
    Exceptions: ValueError for a string torch rejects.

    Example:
        >>> parse_device("cuda:0", "run.device")
        device(type='cuda', index=0)
    """
    try:
        return torch.device(text)
    except RuntimeError as error:
        raise ValueError(f"{where} {text!r}: {error}") from error
