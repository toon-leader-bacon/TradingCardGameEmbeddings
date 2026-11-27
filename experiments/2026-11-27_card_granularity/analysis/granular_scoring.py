"""Scoring for this experiment: the parent scorer's TEST pass
(2026-11-26_transfer_metrics/analysis/score_population.py: the same
games, decks, probes and measures, same CSV columns), but fed per-game
embeddings computed by this experiment's encoders instead of a head over
whole-card X. `score_embeddings` mirrors the parent's `score_encoder`
line for line, indexing precomputed embeddings where the parent embeds
plan.x.

Also: `raw_by_row`, each row's raw_content in a CardRows order.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Callable

import torch

PARENT = Path("experiments/2026-11-26_transfer_metrics/analysis").resolve()
sys.path.insert(0, str(PARENT))

import score_population as scorer  # noqa: E402
from geometry_measures import between_game_share, label_free_scores  # noqa: E402

from src.schema.game_id import GameId  # noqa: E402
from src.training.resident_training.card_rows import CardRows  # noqa: E402

_logger = logging.getLogger("granular_scoring")
Row = scorer.Row
HEADER = scorer.HEADER
TEST = scorer.ScoringPass.TEST
# U5: deck games no Q5 run trains on (transfer_levers' definition)
U5 = (GameId.GUNDAM, GameId.HEARTHSTONE, GameId.FLESH_AND_BLOOD, GameId.ONE_PIECE, GameId.LORCANA)


def build_plans(games: set[GameId] | None = None) -> list:
    """The parent's TEST-pass plans (every game it scores, or `games`).
    X comes from the games10_d0 model's frozen stages (the same whitening
    as the reference checkpoint; Q4's parity check confirms it), through
    its feature cache's disk tier only: no pinned 4 GiB RAM tier. Holdout:
    the reference's (seed 0, 8:1:1; Gundam TEST, Gwent VALIDATION)."""
    started = time.perf_counter()
    holdout = scorer.load_checkpoint_holdout(scorer.REFERENCE)
    shelf = scorer.CardShelf()
    x_model = x_model_without_ram_tier()
    with scorer.closing_feature_cache(x_model):
        plans = [
            scorer.build_plan(game, role, TEST, x_model, shelf, holdout)
            for game, role in scorer.game_roles(TEST).items()
            if games is None or game in games
        ]
    del x_model
    torch.cuda.empty_cache()
    _logger.info("%d games built in %.0f s", len(plans), time.perf_counter() - started)
    return plans


def x_model_without_ram_tier():
    """The games10_d0 model (frozen stages for X; its head is never used)
    with its feature cache's RAM tier removed, on the GPU."""
    import yaml

    from granular_units import MODEL_CONFIG
    from src.training.common.config_parsing.config_section import ConfigSection
    from src.training.common.config_parsing.model_parsing import parse_model
    from src.training.common.model_building import build_model

    document = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    section = dict(document["model"])
    section["feature_cache"] = {k: v for k, v in section["feature_cache"].items() if k != "ram"}
    spec = parse_model(ConfigSection(section, "config.model"))
    return build_model(spec, seed=0, compute_precision="fp16").to("cuda")


def holdout():
    return scorer.load_checkpoint_holdout(scorer.REFERENCE)


def raw_by_row(rows: CardRows, shelf) -> list[dict | None]:
    """Each row's raw_content (None at the sentinel), rows' order."""
    lookup = shelf.card_lookup([rows.game])
    result: list[dict | None] = []
    for row, uuid in enumerate(rows.card_uuids):
        if row == rows.unknown_row:
            result.append(None)
            continue
        card = lookup.get_by_uuid(uuid)
        if card is None:
            raise ValueError(f"{rows.game.value} row {row}: card {uuid} missing")
        result.append(card.raw_content)
    return result


def score_embeddings(
    embeddings_of: Callable[[object], torch.Tensor], plans: list, decks_only: bool = False
) -> list:
    """The parent's score_encoder, with embeddings_of(plan) -> float32
    [n, D] on the plan's device in place of embed(encoder, plan.x).
    decks_only: deck rows only (Q4's probes)."""
    rows: list = []
    by_tier_units: dict[str, list[torch.Tensor]] = {}
    specialisation: dict[str, list[tuple[torch.Tensor, int]]] = {}
    cached: dict[int, torch.Tensor] = {}
    for code, plan in enumerate(plans):
        embeddings = embeddings_of(plan).float()
        cached[code] = embeddings
        unit = torch.nn.functional.normalize(embeddings, dim=1)
        rows += scorer._deck_rows(plan, embeddings, unit)
        if decks_only:
            continue
        rows += scorer._probe_rows(plan, embeddings)
        for tier, sample in plan.geometry.items():
            for name, value in label_free_scores(embeddings, plan.x, sample).items():
                rows.append(Row(tier, plan.game.value, "geometry", name, "value", value))
            if plan.role == scorer.GameRole.TRAINED:
                pick = sample[: scorer.SPECIALISATION_ROWS]
                by_tier_units.setdefault(tier, []).append(unit[pick])
                specialisation.setdefault(tier, []).append((embeddings[pick], code))
    if decks_only:
        return rows
    cross = _cross_game_rarity(plans, cached)
    if cross == cross:
        rows.append(Row("test", "trained", "cross_game", "rarity_tier_neighbour", "agreement_lift", cross))
    for tier, units in by_tier_units.items():
        rows.append(Row(tier, "trained", "geometry", "between_game_share", "value", between_game_share(units)))
    if "train" in specialisation and "test" in specialisation:
        rows.append(Row("test", "trained", "geometry", "game_id_probe", "lift",
                        scorer._game_id_probe(specialisation)))
    return rows


def _cross_game_rarity(plans: list, cached: dict[int, torch.Tensor]) -> float:
    """The parent's _cross_game_rarity over cached embeddings."""
    units, names, games = [], [], []
    for code, plan in enumerate(plans):
        if plan.role != scorer.GameRole.TRAINED or "test" not in plan.geometry:
            continue
        target = next((p.target for p in plan.probes if p.target.name == "rarity_tier"), None)
        if target is None:
            continue
        sample = plan.geometry["test"]
        sample = sample[target.values[sample] >= 0]
        unit = torch.nn.functional.normalize(cached[code][sample], dim=1)
        units.append(unit)
        names += [target.class_names[int(c)] for c in target.values[sample].tolist()]
        games.append(torch.full((sample.numel(),), code, device=unit.device))
    if len(units) < 2:
        return float("nan")
    unit, game = torch.cat(units), torch.cat(games)
    vocabulary = {name: i for i, name in enumerate(sorted(set(names)))}
    tier = torch.tensor([vocabulary[n] for n in names], device=unit.device)
    similarity = unit @ unit.T
    similarity[game.unsqueeze(0) == game.unsqueeze(1)] = -torch.inf
    hit = (tier[similarity.argmax(dim=1)] == tier).double().mean()
    other = game.unsqueeze(0) != game.unsqueeze(1)
    same = tier.unsqueeze(0) == tier.unsqueeze(1)
    expected = ((same & other).sum(dim=1).double() / other.sum(dim=1).double()).mean()
    return float(hit - expected)


def append(path: Path, label: str, config: str, kind: str, rows: list) -> None:
    scorer.append_rows(
        path, HEADER,
        [(label, config, kind, TEST.value) + (r.tier, r.game, r.family, r.task, r.scalar, r.value)
         for r in rows],
    )


def scored_labels(path: Path) -> set[str]:
    return scorer.scored_labels(path)
