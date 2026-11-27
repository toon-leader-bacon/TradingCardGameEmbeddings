"""Score the population (NOTEBOOK.md, Phases 0-1 and 3) into one long CSV.

Builds each game once (canonical X through the reference checkpoint's
feature cache, card rows, decks, targets, probe splits, sampled rows),
then, one encoder at a time, embeds every game and writes every measure
and panel task:

    encoder, config, kind, pass, tier, game, family, task, scalar, value

The TEST pass reads the trained games' TRAIN-tier and TEST-tier cards and
TEST decks, Gundam (TEST tier), Riftbound and Union Arena (label-only).
The VALIDATION pass reads the trained games' VALIDATION split and Gwent;
it is the experiment's one VALIDATION pass and needs
--this-is-the-validation-pass.

Resumable: encoders already in scores.csv are skipped. timing.csv gets
one row per encoder (seconds, peak VRAM, process peak working set).

    PY=G:/Projects/venvs/tcg-rocm/Scripts/python.exe
    PYTHONPATH=.;experiments/2026-11-26_transfer_metrics/analysis \
        $PY experiments/2026-11-26_transfer_metrics/analysis/score_population.py \
        --pass test --name pilot --only frozen_mean,batch0/base_s0
"""

import argparse
import csv
import ctypes
import json
import logging
import platform
import subprocess
import re
import sys
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch

ANALYSIS = Path(__file__).resolve().parent
sys.path.insert(0, str(ANALYSIS))

from card_targets import (
    CardTarget,
    TargetFamily,
    deck_count_target,
    targets_for_game,
)  # noqa: E402
from deck_tasks import deck_task_scores, intruder_rows  # noqa: E402
from encoder_population import (  # noqa: E402
    SWEEPS,
    EncoderSpec,
    embed,
    enrichment_digest,
    load_encoder,
    population_specs,
)
from geometry_measures import (
    between_game_share,
    label_free_scores,
    sampled_rows,
)  # noqa: E402
from ridge_probes import (  # noqa: E402
    ProbeSplit,
    class_probe_score,
    cross_validated_splits,
    few_shot_splits,
    probe_score,
    tiered_splits,
)

from src.data_refinement.deck_box.deck_box import DeckBox  # noqa: E402
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec  # noqa: E402
from src.evaluation.device_scoring.game_scores import score_game  # noqa: E402
from src.evaluation.device_scoring.scoring_sets import GameScoringSet  # noqa: E402
from src.schema.game_id import GameId  # noqa: E402
from src.schema.splits import Split  # noqa: E402
from src.training.common.card_shelf import CardShelf  # noqa: E402
from src.training.common.model_building import closing_feature_cache  # noqa: E402
from src.training.common.recording.encoder_files import (  # noqa: E402
    load_checkpoint_holdout,
    load_checkpoint_model,
)
from src.training.resident_training.card_inputs import build_card_inputs  # noqa: E402
from src.training.resident_training.card_rows import (
    CardRows,
    card_rows_of,
)  # noqa: E402
from src.training.resident_training.game_scoring import scoring_set_of  # noqa: E402
from src.training.resident_training.variants.variant_factory import (  # noqa: E402
    TEST_SLOT,
    VariantSpec,
)

_logger = logging.getLogger("score_population")
OUTPUT_ROOT = Path("data/runs/2026-11-26_transfer_metrics")
REFERENCE = SWEEPS / "batch0" / "base_s0" / "latest"
TRAINED_GAMES = (
    GameId.MTG,
    GameId.YUGIOH,
    GameId.POKEMON,
    GameId.HEARTHSTONE,
    GameId.FLESH_AND_BLOOD,
    GameId.DIGIMON,
    GameId.ONE_PIECE,
    GameId.SLAY_THE_SPIRE_2,
    GameId.STAR_WARS_UNLIMITED,
    GameId.DRAGON_BALL_MASTERS,
    GameId.DRAGON_BALL_FUSION_WORLD,
    GameId.LORCANA,
    GameId.BATTLE_SPIRITS_SAGA,
    GameId.DOMINION,
)
DECKS = EvaluationDeckSpec(count=512, seed=0, min_cards=4)
GEOMETRY_ROWS = 4096
SPECIALISATION_ROWS = 1024
FOLDS = 5
SHOTS, SHOT_DRAWS = 100, 3
SEED = 0
HEADER = (
    "encoder",
    "config",
    "kind",
    "pass",
    "tier",
    "game",
    "family",
    "task",
    "scalar",
    "value",
)


class ScoringPass(StrEnum):
    """Which data this invocation may read."""

    TEST = "test"
    VALIDATION = "validation"


class GameRole(StrEnum):
    """How a game is scored in a pass."""

    TRAINED = "trained"
    UNSEEN = "unseen"  # held out (Gundam at TEST, Gwent at VALIDATION)
    LABEL_ONLY = "label_only"  # Riftbound, Union Arena


@dataclass(frozen=True, eq=False)
class ProbeSet:
    """One target's splits at one tier: the full fit and the few-shot fit."""

    tier: str
    target: CardTarget
    full: list[ProbeSplit]
    few_shot: list[ProbeSplit]


@dataclass(eq=False)
class GamePlan:
    """Everything one game is scored on, built once per pass."""

    game: GameId
    role: GameRole
    rows: CardRows
    x: torch.Tensor  # float32 [n, 768]
    scoring_set: GameScoringSet | None
    deck_tier: str | None
    intruders: torch.Tensor | None
    probes: list[ProbeSet] = field(default_factory=list)
    geometry: dict[str, torch.Tensor] = field(default_factory=dict)


# ----- building the games -----


def game_roles(scoring_pass: ScoringPass) -> dict[GameId, GameRole]:
    """The games a pass scores, with their roles."""
    roles = {game: GameRole.TRAINED for game in TRAINED_GAMES}
    if scoring_pass == ScoringPass.TEST:
        roles[GameId.GUNDAM] = GameRole.UNSEEN
        roles[GameId.RIFTBOUND] = GameRole.LABEL_ONLY
        roles[GameId.UNION_ARENA] = GameRole.LABEL_ONLY
    else:
        roles[GameId.GWENT] = GameRole.UNSEEN
    return roles


def build_plan(
    game: GameId,
    role: GameRole,
    scoring_pass: ScoringPass,
    x_model,
    shelf: CardShelf,
    holdout,
) -> GamePlan:
    """One game's X, decks, targets, probe splits and sampled rows."""
    device = torch.device("cuda")
    rows = card_rows_of(shelf.card_snapshot(game), holdout)
    inputs = build_card_inputs(
        rows, shelf.card_lookup([game]), VariantSpec(), x_model, "fp16"
    )
    x = inputs.features[:, TEST_SLOT].float()
    split = Split.TEST if scoring_pass == ScoringPass.TEST else Split.VALIDATION
    scoring_set, intruders, deck_tier = None, None, None
    if role != GameRole.LABEL_ONLY:
        scoring_set = scoring_set_of(
            rows, shelf, split, DeckBox.default_output_path(game), (), DECKS
        ).moved_to(device)
        if scoring_set.decks is not None:
            intruders = intruder_rows(
                scoring_set.decks, scoring_set.rows.negative_pool, SEED
            )
            deck_tier = split.value
    plan = GamePlan(game, role, rows, x, scoring_set, deck_tier, intruders)
    _add_probes(plan, split, device)
    _add_geometry_rows(plan, split, device)
    return plan


def _tier_mask(rows: CardRows, split: Split, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(rows.anchored[split].copy()).to(device)


def _all_cards(rows: CardRows, device: torch.device) -> torch.Tensor:
    mask = np.ones(rows.count, dtype=bool)
    mask[rows.unknown_row] = False
    return torch.from_numpy(mask).to(device)


def _add_probes(plan: GamePlan, split: Split, device: torch.device) -> None:
    targets = [t for t in targets_for_game(plan.game, plan.rows)]
    if (
        plan.game == GameId.GUNDAM
        and plan.scoring_set is not None
        and plan.scoring_set.decks
    ):
        counts = torch.bincount(
            plan.scoring_set.decks.members.cpu(), minlength=plan.rows.count
        )
        targets.append(deck_count_target(plan.game, counts.numpy()))
    for target in targets:
        moved = CardTarget(
            target.game,
            target.name,
            target.family,
            target.kind,
            target.values.to(device),
            target.class_count,
            target.class_names,
        )
        for tier, full in _probe_splits(plan, moved, split, device):
            plan.probes.append(
                ProbeSet(
                    tier, moved, full, few_shot_splits(full, SHOTS, SHOT_DRAWS, SEED)
                )
            )


def _probe_splits(
    plan: GamePlan, target: CardTarget, split: Split, device: torch.device
):
    """(tier, splits) pairs for one target: trained games get a TRAIN-tier
    cross-validation (TEST pass only) and TRAIN -> split tier; unseen and
    label-only games get a cross-validation over all their cards."""
    if plan.role != GameRole.TRAINED:
        return [
            (
                split.value,
                cross_validated_splits(
                    target, _all_cards(plan.rows, device), FOLDS, SEED
                ),
            )
        ]
    train = _tier_mask(plan.rows, Split.TRAIN, device)
    result = [
        (
            split.value,
            tiered_splits(target, train, _tier_mask(plan.rows, split, device)),
        )
    ]
    if split == Split.TEST:
        result.append(("train", cross_validated_splits(target, train, FOLDS, SEED)))
    return result


def _add_geometry_rows(plan: GamePlan, split: Split, device: torch.device) -> None:
    if plan.role != GameRole.TRAINED:
        plan.geometry[split.value] = sampled_rows(
            _all_cards(plan.rows, device), GEOMETRY_ROWS, SEED
        )
        return
    plan.geometry[split.value] = sampled_rows(
        _tier_mask(plan.rows, split, device), GEOMETRY_ROWS, SEED
    )
    if split == Split.TEST:
        plan.geometry["train"] = sampled_rows(
            _tier_mask(plan.rows, Split.TRAIN, device), GEOMETRY_ROWS, SEED
        )


# ----- scoring one encoder -----


@dataclass(frozen=True)
class Row:
    """One output row before the encoder columns."""

    tier: str
    game: str
    family: str
    task: str
    scalar: str
    value: float


def score_encoder(encoder, plans: list[GamePlan]) -> list[Row]:
    """Every measure and task of one encoder over every game."""
    rows: list[Row] = []
    by_tier_units: dict[str, list[torch.Tensor]] = {}
    specialisation: dict[str, list[tuple[torch.Tensor, int]]] = {}
    for code, plan in enumerate(plans):
        embeddings = embed(encoder, plan.x).float()
        unit = torch.nn.functional.normalize(embeddings, dim=1)
        rows += _deck_rows(plan, embeddings, unit)
        rows += _probe_rows(plan, embeddings)
        for tier, sample in plan.geometry.items():
            for name, value in label_free_scores(embeddings, plan.x, sample).items():
                rows.append(
                    Row(tier, plan.game.value, "geometry", name, "value", value)
                )
            if plan.role == GameRole.TRAINED:
                pick = sample[:SPECIALISATION_ROWS]
                by_tier_units.setdefault(tier, []).append(unit[pick])
                specialisation.setdefault(tier, []).append((embeddings[pick], code))
    cross = _cross_game_rarity(plans, encoder)
    if cross == cross:
        rows.append(
            Row(
                "test",
                "trained",
                "cross_game",
                "rarity_tier_neighbour",
                "agreement_lift",
                cross,
            )
        )
    for tier, units in by_tier_units.items():
        rows.append(
            Row(
                tier,
                "trained",
                "geometry",
                "between_game_share",
                "value",
                between_game_share(units),
            )
        )
    if "train" in specialisation and "test" in specialisation:
        rows.append(
            Row(
                "test",
                "trained",
                "geometry",
                "game_id_probe",
                "lift",
                _game_id_probe(specialisation),
            )
        )
    return rows


def _cross_game_rarity(plans: list[GamePlan], encoder) -> float:
    """Cross-game pilot: for TEST-tier cards of the trained games with a
    rarity tier, the share whose nearest neighbour among the other games'
    such cards has the same tier, minus the share expected by picking a
    neighbour at random from the other games."""
    units, names, games = [], [], []
    for code, plan in enumerate(plans):
        if plan.role != GameRole.TRAINED or "test" not in plan.geometry:
            continue
        target = next(
            (p.target for p in plan.probes if p.target.name == "rarity_tier"), None
        )
        if target is None:
            continue
        sample = plan.geometry["test"]
        sample = sample[target.values[sample] >= 0]
        unit = torch.nn.functional.normalize(
            embed(encoder, plan.x[sample]).float(), dim=1
        )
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


def _deck_rows(
    plan: GamePlan, embeddings: torch.Tensor, unit: torch.Tensor
) -> list[Row]:
    if (
        plan.scoring_set is None
        or plan.scoring_set.decks is None
        or plan.deck_tier is None
    ):
        return []
    result: list[Row] = []
    scalars = score_game(embeddings, plan.scoring_set).host_scalars()
    for view in ("all", "heldout_anchor"):
        name = f"deck_auc.{view}"
        if name in scalars:
            result.append(
                Row(
                    plan.deck_tier,
                    plan.game.value,
                    "deck_auc",
                    view,
                    "auc",
                    scalars[name],
                )
            )
    assert plan.intruders is not None
    tasks = deck_task_scores(
        unit,
        plan.scoring_set.decks,
        plan.scoring_set.rows.negative_pool,
        plan.intruders,
    )
    for name, value in tasks.as_dict().items():
        family, scalar = name.split(".", 1)
        result.append(
            Row(plan.deck_tier, plan.game.value, family, family, scalar, value)
        )
    return result


def _probe_rows(plan: GamePlan, embeddings: torch.Tensor) -> list[Row]:
    result: list[Row] = []
    for probe in plan.probes:
        family = probe.target.family.value
        for scalar, splits in (("full", probe.full), ("few_shot", probe.few_shot)):
            value = probe_score(embeddings, probe.target, splits)
            result.append(
                Row(
                    probe.tier,
                    plan.game.value,
                    family,
                    probe.target.name,
                    scalar,
                    value,
                )
            )
    return result


def _game_id_probe(specialisation: dict[str, list[tuple[torch.Tensor, int]]]) -> float:
    """Ridge game-id classifier: fit on TRAIN-tier samples, score TEST-tier."""
    fit = specialisation["train"]
    score = specialisation["test"]
    x = torch.cat([e for e, _ in fit] + [e for e, _ in score])
    codes = torch.cat(
        [torch.full((e.shape[0],), c, dtype=torch.int64) for e, c in fit]
        + [torch.full((e.shape[0],), c, dtype=torch.int64) for e, c in score]
    ).to(x.device)
    n_fit = sum(e.shape[0] for e, _ in fit)
    split = ProbeSplit(
        torch.arange(n_fit, device=x.device),
        torch.arange(n_fit, x.shape[0], device=x.device),
    )
    return class_probe_score(x, codes, int(codes.max()) + 1, split)


# ----- memory and output -----


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def working_set_gib() -> tuple[float, float]:
    """(current, peak) working set of this process in GiB (Windows)."""
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.WorkingSetSize / 2**30, counters.PeakWorkingSetSize / 2**30


def scored_labels(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["encoder"] for row in csv.DictReader(handle)}


def append_rows(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def selected_specs(
    only: str | None, pattern: str | None, limit: int | None
) -> list[EncoderSpec]:
    specs = population_specs()
    if only:
        wanted = only.split(",")
        specs = [s for s in specs if s.label in wanted]
        missing = set(wanted) - {s.label for s in specs}
        if missing:
            raise SystemExit(f"unknown encoder labels: {sorted(missing)}")
    if pattern:
        specs = [s for s in specs if re.search(pattern, s.label)]
    return specs[:limit] if limit else specs


def _write_run_info(output: Path, args: argparse.Namespace) -> None:
    """Append this invocation's provenance to run_info.jsonl: commit (and
    whether the tree was dirty), versions, hardware, argv, start time."""

    def git(*command: str) -> str:
        return subprocess.run(
            ["git", *command], capture_output=True, text=True
        ).stdout.strip()

    info = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "argv": sys.argv,
        "commit": git("rev-parse", "HEAD"),
        "dirty_files": [
            line
            for line in git("status", "--porcelain").splitlines()
            if "transfer_metrics" in line
        ],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "args": vars(args),
    }
    with (output / "run_info.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(info) + chr(10))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pass",
        dest="scoring_pass",
        choices=[p.value for p in ScoringPass],
        required=True,
    )
    parser.add_argument(
        "--name",
        required=True,
        help="output folder under data/runs/2026-11-26_transfer_metrics/",
    )
    parser.add_argument("--only", help="comma-separated encoder labels")
    parser.add_argument("--match", help="regex on encoder labels")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--games", help="debug only: comma-separated games to build (smoke runs)"
    )
    parser.add_argument("--this-is-the-validation-pass", action="store_true")
    args = parser.parse_args()
    scoring_pass = ScoringPass(args.scoring_pass)
    if scoring_pass == ScoringPass.VALIDATION and not args.this_is_the_validation_pass:
        raise SystemExit(
            "the VALIDATION pass is run once (NOTEBOOK.md, Phase 3): add --this-is-the-validation-pass"
        )

    output = OUTPUT_ROOT / args.name
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / "run.log", encoding="utf-8"),
        ],
    )
    _write_run_info(output, args)
    specs = selected_specs(args.only, args.match, None)
    done = scored_labels(output / "scores.csv")
    specs = [s for s in specs if s.label not in done]
    if args.limit:
        specs = specs[: args.limit]  # after the skip, so chunked runs resume
    _logger.info(
        "pass %s: %d encoders to score (%d already done)",
        scoring_pass.value,
        len(specs),
        len(done),
    )
    if not specs:
        return 0

    device = torch.device("cuda")
    holdout = load_checkpoint_holdout(REFERENCE)
    reference = enrichment_digest(REFERENCE)
    shelf = CardShelf()
    started = time.perf_counter()
    x_model = load_checkpoint_model(REFERENCE, device, "fp16", keep_feature_cache=True)
    with closing_feature_cache(x_model):
        plans = []
        roles = game_roles(scoring_pass)
        if args.games:
            roles = {g: r for g, r in roles.items() if g.value in args.games.split(",")}
        for game, role in roles.items():
            plan = build_plan(game, role, scoring_pass, x_model, shelf, holdout)
            decks = (
                plan.scoring_set.decks.deck_count
                if plan.scoring_set and plan.scoring_set.decks
                else 0
            )
            _logger.info(
                "%s (%s): %d rows, %d decks, %d probe sets",
                game.value,
                role.value,
                plan.rows.count,
                decks,
                len(plan.probes),
            )
            plans.append(plan)
    del x_model
    torch.cuda.empty_cache()
    _logger.info("games built in %.0f s", time.perf_counter() - started)

    for spec in specs:
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            encoder = load_encoder(spec, reference, device)
        except ValueError as error:
            _logger.warning("skipped %s: %s", spec.label, error)
            continue
        rows = score_encoder(encoder, plans)
        del encoder
        append_rows(
            output / "scores.csv",
            HEADER,
            [
                (
                    spec.label,
                    spec.config,
                    spec.kind.value,
                    scoring_pass.value,
                    r.tier,
                    r.game,
                    r.family,
                    r.task,
                    r.scalar,
                    r.value,
                )
                for r in rows
            ],
        )
        seconds = time.perf_counter() - began
        current, peak = working_set_gib()
        vram = torch.cuda.max_memory_allocated() / 2**30
        append_rows(
            output / "timing.csv",
            (
                "encoder",
                "seconds",
                "peak_vram_gib",
                "working_set_gib",
                "peak_working_set_gib",
            ),
            [
                (
                    spec.label,
                    round(seconds, 2),
                    round(vram, 3),
                    round(current, 3),
                    round(peak, 3),
                )
            ],
        )
        _logger.info(
            "%s: %d rows in %.1f s (VRAM peak %.2f GiB, RAM %.2f GiB)",
            spec.label,
            len(rows),
            seconds,
            vram,
            current,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
