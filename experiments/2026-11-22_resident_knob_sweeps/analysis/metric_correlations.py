"""Which cheap per-round measures go with transfer? Spearman rank
correlations across encoders, from results/eval_styles.csv and
results/eval_final.csv (eval_tables.py), into
results/metric_correlations.csv.

Styles (TEST, the 17 trained encoders; the frozen mean and untrained are
left out): the trained games' held-out-anchor deck AUC, their effective
rank and mean cosine, and Gundam deck AUC, each against the rarity-tier
lift over majority (label information kept in the trained games) and
against Gundam deck AUC.

Final (the 8 trained finalists): Gwent deck AUC and Gwent faction
accuracy against the trained games' VALIDATION deck AUC, Gundam deck AUC
(TEST), Gwent's own effective rank, and two label-free measures a run
records every round (results/probe_summary.csv, final round): Gundam's
effective rank and the trained games' mean effective rank.

Small samples (17 and 8 encoders, mostly one seed each): read the signs
and rough sizes, not the decimals.

    python experiments/2026-11-22_resident_knob_sweeps/analysis/metric_correlations.py
"""

import csv
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
CONTROLS = ("frozen_mean", "untrained_s0")
# evaluation label -> its run in probe_summary.csv, where they differ
PROBE_OF = {"base": "lr0.003_t0.0175"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["encoder"] not in CONTROLS]


def leading(value: str) -> float:
    """The number before any ' [lo, hi]' interval."""
    return float(value.split(" ")[0])


def ranks(values: list[float]) -> list[float]:
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2
        i = j + 1
    return result


def spearman(xs: list[float], ys: list[float]) -> float:
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5


def main() -> None:
    rows_out: list[dict[str, str]] = []
    styles = read(RESULTS / "eval_styles.csv")
    measures = {
        "trained deck AUC (TEST)": [float(r["trained_heldout_anchor"]) for r in styles],
        "trained effective rank (TEST)": [
            float(r["trained_effective_rank"]) for r in styles
        ],
        "trained mean cosine (TEST)": [float(r["trained_mean_cosine"]) for r in styles],
        "Gundam deck AUC (TEST)": [leading(r["gundam_deck_auc"]) for r in styles],
    }
    targets = {
        "rarity lift over majority (TEST)": [
            float(r["rarity_lift_over_majority"]) for r in styles
        ],
        "Gundam deck AUC (TEST)": measures["Gundam deck AUC (TEST)"],
    }
    for target, ys in targets.items():
        for measure, xs in measures.items():
            if measure != target:
                rows_out.append(
                    {
                        "set": "styles (17 trained encoders)",
                        "measure": measure,
                        "target": target,
                        "spearman": f"{spearman(xs, ys):+.2f}",
                    }
                )
    final = read(RESULTS / "eval_final.csv")
    with (RESULTS / "probe_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary = {r["probe"]: r for r in csv.DictReader(handle)}
    gundam_rank = {
        p: float(r["gundam.effective_rank"])
        for p, r in summary.items()
        if r["status"] == "finished"
    }
    trained_rank = {
        p: float(r["mean.effective_rank"])
        for p, r in summary.items()
        if r["status"] == "finished"
    }
    by_label = {r["encoder"]: r for r in styles}
    final_measures = {
        "trained deck AUC (VALIDATION)": [
            float(r["trained_heldout_anchor_validation"]) for r in final
        ],
        "Gundam deck AUC (TEST)": [float(r["gundam_deck_auc"]) for r in final],
        "Gwent effective rank": [float(r["gwent_effective_rank"]) for r in final],
        "Gundam effective rank (TEST, final round)": [
            gundam_rank[PROBE_OF.get(r["encoder"], r["encoder"])] for r in final
        ],
        "trained effective rank (TEST, final round)": [
            trained_rank[PROBE_OF.get(r["encoder"], r["encoder"])] for r in final
        ],
    }
    with_styles = [r for r in final if r["encoder"] in by_label]
    final_targets = {
        "Gwent deck AUC": [leading(r["gwent_deck_auc"]) for r in final],
        "Gwent faction accuracy": [float(r["gwent_faction"]) for r in final],
    }
    for target, ys in final_targets.items():
        for measure, xs in final_measures.items():
            rows_out.append(
                {
                    "set": "final (8 trained finalists)",
                    "measure": measure,
                    "target": target,
                    "spearman": f"{spearman(xs, ys):+.2f}",
                }
            )
    out = RESULTS / "metric_correlations.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {out}  ({len(with_styles)} finalists also in the styles table)")
    for row in rows_out:
        print(f"{row['set']} | {row['measure']} -> {row['target']}: {row['spearman']}")


if __name__ == "__main__":
    main()
