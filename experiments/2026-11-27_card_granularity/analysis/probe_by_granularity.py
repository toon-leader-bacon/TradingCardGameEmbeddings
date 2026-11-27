"""Q4: probe C by granularity. NOTEBOOK.md, Method, "Q4".

For each of the 14 teacher games and each X arm: ridge from X to the
TRAIN teacher's unit vectors on the rows that teacher covers (alpha by
5-fold MSE; out-of-fold predictions for covered rows, the full fit's for
every other row), then the predictions scored as an encoder by the
parent's deck tasks on the TEST decks.

Writes data/runs/2026-11-27_card_granularity/q4/scores.csv (the parent's
long format), results/probe_by_granularity.csv (per arm and game: R^2 on
covered rows out of fold, chosen lambda, deck AUC all / held-out anchor,
completion, intruder AUC), results/probe_parity.csv (this script's
card_mean against the cache's X) and results/truncation.csv.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/probe_by_granularity.py
"""

import csv
import logging
import time
from collections import Counter

import numpy as np
import torch

import granular_scoring as gs
from granular_units import (
    EXPERIMENT,
    MODEL_CONFIG,
    RUNS,
    TokenCounter,
    card_text,
    compact,
    field_text,
    unit_table,
)
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_document import read_config_document
from src.training.common.teacher_assembly import teachers_for
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.teacher_placement import teacher_placement_of

_logger = logging.getLogger("probe_by_granularity")
RESULTS = EXPERIMENT / "results"
OUTPUT = RUNS / "q4"
ARMS = ("card_mean", "card_mmm", "field_mean", "field_tokmean", "field_concat", "value_concat")
FOLDS = 5
SEED = 0
LAMBDAS = torch.logspace(-4, 2, 13)
MIN_KEY_SHARE = 0.01
ENCODER_MAX_TOKENS = 384
DEVICE = torch.device("cuda")


# ----- X per arm, in row order -----


class ArmInputs:
    """Builds every arm's X for one game's rows from the unit tables."""

    def __init__(self, raws: list, tables: dict, counter: TokenCounter) -> None:
        self._raws = raws
        self._tables = tables
        self._counter = counter
        present = [r for r in raws if r is not None]
        counts = Counter(k for r in present for k in r)
        self.slot_keys = [k for k, c in sorted(counts.items(), key=lambda kc: (-kc[1], kc[0]))
                          if c >= MIN_KEY_SHARE * len(present)]

    def x(self, arm: str) -> torch.Tensor:
        width = 768 * (3 if arm == "card_mmm" else len(self.slot_keys) if arm.endswith("_concat") else 1)
        out = torch.zeros((len(self._raws), width), dtype=torch.float32)
        rows = [i for i, r in enumerate(self._raws) if r is not None]
        raws = [self._raws[i] for i in rows]
        index = torch.tensor(rows)
        if arm in ("card_mean", "card_mmm"):
            table = self._tables["card" if arm == "card_mean" else "card_mmm"]
            out[index] = table.vectors_of([card_text(r) for r in raws]).float()
        elif arm in ("field_mean", "field_tokmean"):
            table = self._tables["field"]
            for i, raw in zip(rows, raws):
                texts = [field_text(k, v) for k, v in raw.items()]
                vectors = table.vectors_of(texts).float()
                if arm == "field_mean":
                    out[i] = vectors.mean(0)
                else:
                    # tokens pooled into each field vector: its text's plus CLS and SEP
                    weights = torch.tensor([n + 2 for n in self._counter.many(texts)], dtype=torch.float32)
                    out[i] = (vectors * weights[:, None]).sum(0) / weights.sum()
        else:
            table = self._tables["field" if arm == "field_concat" else "value"]
            for slot, key in enumerate(self.slot_keys):
                holders = [(i, r[key]) for i, r in zip(rows, raws) if key in r]
                if not holders:
                    continue
                texts = [field_text(key, v) if arm == "field_concat" else compact(v) for _, v in holders]
                out[torch.tensor([i for i, _ in holders]), slot * 768 : (slot + 1) * 768] = (
                    table.vectors_of(texts).float()
                )
        return out


# ----- ridge -----


class RidgeFit:
    """Closed-form ridge for one training set, every lambda at once:
    centred X and y; the eigendecomposition of the smaller Gram."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x_mean, self.y_mean = x.mean(0), y.mean(0)
        xc, yc = x - self.x_mean, y - self.y_mean
        self.scale = float((xc * xc).sum()) / x.shape[1]  # tr(X^T X) / p
        self.primal = x.shape[1] <= x.shape[0]
        if self.primal:
            values, vectors = torch.linalg.eigh(xc.T @ xc)
            self.values, self.vectors = values.clamp(min=0), vectors
            self.projected = vectors.T @ (xc.T @ yc)  # [p, D]
        else:
            values, vectors = torch.linalg.eigh(xc @ xc.T)
            self.values, self.vectors = values.clamp(min=0), vectors
            self.projected = vectors.T @ yc  # [n, D]
            self.xc = xc

    def predict(self, x_new: torch.Tensor, ratio: float) -> torch.Tensor:
        alpha = ratio * self.scale
        shrunk = self.projected / (self.values + alpha)[:, None]
        if self.primal:
            weights = self.vectors @ shrunk
            return (x_new - self.x_mean) @ weights + self.y_mean
        dual = self.vectors @ shrunk  # [n, D]
        return ((x_new - self.x_mean) @ self.xc.T) @ dual + self.y_mean


def probe(x: torch.Tensor, y: torch.Tensor, covered: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Out-of-fold predictions on covered rows, full-fit predictions
    elsewhere; lambda by 5-fold MSE. Returns (predictions [n, D], chosen
    lambda ratio, out-of-fold R^2 on covered rows)."""
    x, y = x.to(DEVICE), y.to(DEVICE)
    rows = torch.nonzero(covered).flatten().numpy()
    order = np.random.default_rng(SEED).permutation(rows)
    folds = np.array_split(order, FOLDS)
    errors = torch.zeros(len(LAMBDAS))
    fold_predictions = []
    for k in range(FOLDS):
        test = torch.from_numpy(folds[k])
        train = torch.from_numpy(np.concatenate([folds[j] for j in range(FOLDS) if j != k]))
        fit = RidgeFit(x[train], y[train])
        predicted = [fit.predict(x[test], float(r)) for r in LAMBDAS]
        errors += torch.tensor([float(((p - y[test]) ** 2).sum()) for p in predicted])
        fold_predictions.append((test, predicted))
        del fit
    best = int(errors.argmin())
    result = torch.zeros_like(y)
    for test, predicted in fold_predictions:
        result[test] = predicted[best]
    covered_rows = torch.from_numpy(rows)
    target = y[covered_rows]
    r2 = 1 - float(((result[covered_rows] - target) ** 2).sum()) / float(((target - target.mean(0)) ** 2).sum())
    full = RidgeFit(x[covered_rows], target)
    others = torch.nonzero(~covered).flatten()
    if others.numel():
        result[others] = full.predict(x[others], float(LAMBDAS[best]))
    return result, float(LAMBDAS[best]), r2


# ----- main -----


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = parse_resident_config(read_config_document(MODEL_CONFIG))
    holdout = gs.holdout()
    if config.holdout != holdout:
        raise SystemExit("the games10_d0 holdout differs from the reference checkpoint's")
    games = set(gs.scorer.TRAINED_GAMES)
    plans = gs.build_plans(games)
    shelf = CardShelf()
    counter = TokenCounter()
    raws_by_game = {plan.game: gs.raw_by_row(plan.rows, shelf) for plan in plans}
    every = [r for raws in raws_by_game.values() for r in raws if r is not None]
    tables = {
        "card": unit_table("card", {card_text(r) for r in every}, None),
        "card_mmm": unit_table("card_mmm", {card_text(r) for r in every}, None, kind="mean_max_min"),
        "field": unit_table("field", {field_text(k, v) for r in every for k, v in r.items()}, None),
        "value": unit_table("value", {compact(v) for r in every for v in r.values()}, None),
    }

    # Parity and truncation, before any arm
    parity, truncation = [], []
    targets, inputs = {}, {}
    for plan in plans:
        raws = raws_by_game[plan.game]
        inputs[plan.game] = ArmInputs(raws, tables, counter)
        mine = inputs[plan.game].x("card_mean").to(DEVICE)
        present = torch.tensor([r is not None for r in raws], device=DEVICE)
        cosine = torch.nn.functional.cosine_similarity(mine[present], plan.x[present], dim=1)
        parity.append({"game": plan.game.value, "rows": int(present.sum()),
                       "cosine_min": float(cosine.min()), "cosine_mean": float(cosine.mean()),
                       "rows_below_0.999": int((cosine < 0.999).sum())})
        lengths = counter.many([card_text(r) for r in raws if r is not None])
        truncation.append({"game": plan.game.value, "cards": len(lengths),
                           "over_384_tokens": sum(n + 2 > ENCODER_MAX_TOKENS for n in lengths)})
        teacher = teachers_for(plan.game, shelf, holdout, config.teacher)[Split.TRAIN]
        placement = teacher_placement_of(teacher, plan.rows)
        vectors = torch.from_numpy(np.asarray(teacher.table.vectors, dtype=np.float32))
        vectors = torch.nn.functional.normalize(vectors, dim=1)
        y = torch.zeros((plan.rows.count, vectors.shape[1]))
        y[torch.from_numpy(placement.card_rows)] = vectors
        targets[plan.game] = (y, torch.from_numpy(placement.covered.copy()))
    write(RESULTS / "probe_parity.csv", parity)
    write(RESULTS / "truncation.csv", truncation)
    if any(p["rows_below_0.999"] for p in parity):
        raise SystemExit(f"parity check failed: {parity}")
    _logger.info("parity ok; inputs ready in %.0f s", time.perf_counter() - started)

    summary = []
    done = gs.scored_labels(OUTPUT / "scores.csv")
    for arm in ARMS:
        if arm in done:
            continue
        predictions = {}
        for plan in plans:
            began = time.perf_counter()
            y, covered = targets[plan.game]
            x = inputs[plan.game].x(arm)
            predicted, ratio, r2 = probe(x, y, covered)
            predicted[plan.rows.unknown_row] = 0
            predictions[plan.game] = predicted
            summary.append({"arm": arm, "game": plan.game.value, "width": x.shape[1],
                            "covered_rows": int(covered.sum()), "lambda_ratio": ratio,
                            "r2_out_of_fold": r2})
            _logger.info("%s %s: width %d, lambda %.0e, R^2 %.3f (%.0f s)", arm, plan.game.value,
                         x.shape[1], ratio, r2, time.perf_counter() - began)
            del x
            torch.cuda.empty_cache()
        rows = gs.score_embeddings(lambda plan: predictions[plan.game], plans, decks_only=True)
        gs.append(OUTPUT / "scores.csv", arm, arm, "probe", rows)
        write(OUTPUT / f"fits_{arm}.csv", [s for s in summary if s["arm"] == arm])
    _logger.info("done in %.0f s", time.perf_counter() - started)


def write(path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
