"""Re-centring summary: each candidate cell's 3-seed mean and SD (seed 0
from batch 1, seeds 1-2 from configs/recentre/), beside the base's 5
seeds, for the final ranking statistic and Gundam deck AUC, with the
bar check (3-seed mean > base mean + 2 x base SD). Reads
results/probe_summary.csv (collect_probes.py); writes
results/recentre_summary.csv and prints the same table.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/summarise_recentre.py
"""

import csv
import statistics
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"

CANDIDATES = ("lr0.003_t0.0175", "lr0.001_t0.0175")
MEASURES = (
    ("final_rank_stat", "ranking statistic"),
    ("gundam.deck_auc.all", "gundam"),
)


def finished_rows() -> dict[str, dict[str, str]]:
    """probe -> its row of results/probe_summary.csv, finished probes only."""
    with (RESULTS / "probe_summary.csv").open(newline="") as handle:
        return {
            r["probe"]: r for r in csv.DictReader(handle) if r["status"] == "finished"
        }


def seed_runs(rows: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    """Group name -> its probes: the base's 5 seeds and each candidate's 3."""
    result = {"base": [f"base_s{seed}" for seed in range(5)]}
    for cell in CANDIDATES:
        result[cell] = [cell, f"{cell}_s1", f"{cell}_s2"]
    missing = [p for probes in result.values() for p in probes if p not in rows]
    if missing:
        raise SystemExit(f"not finished yet: {', '.join(missing)}")
    return result


def main() -> None:
    rows = finished_rows()
    groups = seed_runs(rows)
    table = []
    for column, name in MEASURES:
        base = [float(rows[p][column]) for p in groups["base"]]
        base_mean, base_sd = statistics.fmean(base), statistics.stdev(base)
        bar = base_mean + 2 * base_sd
        for group, probes in groups.items():
            values = [float(rows[p][column]) for p in probes]
            mean = statistics.fmean(values)
            table.append(
                {
                    "measure": name,
                    "group": group,
                    "seeds": len(values),
                    "values": " ".join(f"{v:.4f}" for v in values),
                    "mean": f"{mean:.4f}",
                    "sd": f"{statistics.stdev(values):.4f}",
                    "minus_base": "" if group == "base" else f"{mean - base_mean:+.4f}",
                    "bar": f"{bar:.4f}",
                    "clears_bar": "" if group == "base" else str(mean > bar),
                }
            )
    out = RESULTS / "recentre_summary.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(" | ".join(str(v) for v in row.values()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
