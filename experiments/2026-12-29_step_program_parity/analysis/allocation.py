"""Per-dojo examples graded over a whole run, per arm (written after the results, to interpret H).

    python experiments/2026-12-29_step_program_parity/analysis/allocation.py

Sums each dojo's "examples graded N" log lines over the run and writes
results/allocation.csv (arm, dojo, family, examples, share) and
results/allocation_families.csv (per family: share of examples per arm),
so the arms' realized diets can be compared.
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("experiments/2026-12-29_step_program_parity")
LOGS = Path("data/runs/2026-12-29_step_program_parity/logs")
ARMS = ["runway", "mixed_graph", "runway_long"]
FAMILIES = {
    "decks": ("decks.",),
    "deck_styles": ("missing_card.", "odd_one_out.", "cross_slice.", "slice_match.",
                    "card_in_contexts."),
    "self_pairs": ("self_pairs.",),
    "teacher": ("teacher.",),
    "misfits": ("misfits.",),
    "metric": ("metric.",),
}
_DOJO = re.compile(r"resident_trainer:   (\S+): \d+ steps, ")
_GRADED = re.compile(r"examples graded (\d+) \(")


def _family(dojo: str) -> str:
    """The dojo's family name."""
    for family, prefixes in FAMILIES.items():
        if dojo.startswith(prefixes):
            return family
    return "other"


def _examples(arm: str) -> dict[str, int]:
    """Examples graded per dojo over the arm's whole run."""
    result: dict[str, int] = defaultdict(int)
    dojo = None
    for line in (LOGS / f"{arm}.log").read_text(encoding="utf-8", errors="replace").splitlines():
        d = _DOJO.search(line)
        if d:
            dojo = d.group(1)
            continue
        g = _GRADED.search(line)
        if g and dojo is not None:
            result[dojo] += int(g.group(1))
            dojo = None
    return result


def _final_normalized(arm: str) -> dict[str, float]:
    """Last round's normalized VALIDATION loss per dojo."""
    path = Path("data/runs/2026-12-29_step_program_parity") / arm / "run" / "rounds.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    last = max(int(r["round_index"]) for r in rows)
    return {r["dojo"]: float(r["normalized_validation_loss"]) for r in rows
            if int(r["round_index"]) == last and r["normalized_validation_loss"]}


def _write_common(by_arm: dict[str, dict[str, int]]) -> None:
    """results/common_dojos.csv: final diet loss over all dojos and over dojos every arm trained."""
    common = set.intersection(*(set(c) for c in by_arm.values()))
    with open(ROOT / "results" / "common_dojos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "dojos_trained", "diet_loss_all", "dojos_common",
                         "diet_loss_common", "diet_loss_untrained_by_runway"])
        for arm in by_arm:
            final = _final_normalized(arm)
            shared = [final[d] for d in common if d in final]
            missed = [v for d, v in final.items() if d not in by_arm["runway"]]
            writer.writerow([arm, len(by_arm[arm]), f"{sum(final.values()) / len(final):.4f}",
                             len(shared), f"{sum(shared) / len(shared):.4f}",
                             f"{sum(missed) / len(missed):.4f}" if missed else ""])


def main() -> None:
    """Write both allocation tables."""
    by_arm = {arm: _examples(arm) for arm in ARMS}
    with open(ROOT / "results" / "allocation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "dojo", "family", "examples", "share"])
        for arm, counts in by_arm.items():
            total = sum(counts.values())
            for dojo in sorted(counts):
                writer.writerow([arm, dojo, _family(dojo), counts[dojo],
                                 f"{counts[dojo] / total:.5f}"])
    with open(ROOT / "results" / "allocation_families.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["family", *(f"{arm}_share" for arm in ARMS),
                         *(f"{arm}_examples" for arm in ARMS)])
        for family in [*FAMILIES, "other"]:
            sums = {arm: sum(n for d, n in c.items() if _family(d) == family)
                    for arm, c in by_arm.items()}
            totals = {arm: sum(c.values()) for arm, c in by_arm.items()}
            writer.writerow([family, *(f"{sums[a] / totals[a]:.4f}" for a in ARMS),
                             *(sums[a] for a in ARMS)])
    _write_common(by_arm)
    for arm, counts in by_arm.items():
        values = sorted(counts.values())
        print(arm, "dojos", len(values), "total", sum(values), "min", values[0],
              "median", values[len(values) // 2], "max", values[-1])


if __name__ == "__main__":
    main()
