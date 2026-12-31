"""Summarize the sweep's runs into results/ (written before any results were read).

    python experiments/2026-12-31_large_run_config_sweep/analysis/summarize.py

Reuses the parity pilot's readers (experiments/2026-12-29_step_program_parity/
analysis/summarize.py: log windows, rounds.csv, scores.csv), pointed at this
experiment's runs. Writes:
- results/throughput.csv: per arm: steady s/step, cards/s, examples graded/s,
  startup and mean evaluation seconds, peak VRAM (allocated, reserved; GiB);
- results/curves.csv: per arm and round: step, wall, training wall, diet loss,
  dojos below 1.0, mean deck AUC;
- results/matched.csv: per arm: rounds finished, diet loss and deck AUC at
  the last round (equal steps), mean training wall per 500-step round
  (rounds 1-11; a speed figure finer than the log's 1 ms s/step), and diet
  loss at a common training wall time (the shortest last training wall
  among the seed-0 survey arms that finished all 12 rounds, linear between
  rounds; NaN past an arm's last round);
Arms with fewer than 2 log windows get no throughput row.
- results/curves.png: diet loss against steps and training wall time.
"""

import csv
import importlib.util
import math
import re
from pathlib import Path

ROOT = Path("experiments/2026-12-31_large_run_config_sweep")
RUNS = Path("data/runs/2026-12-31_large_run_config_sweep")
ARMS = [
    f"b{cards}{pad}{seed}"
    for seed in ("", "_seed1")
    for cards in (1024, 2048, 3072)
    for pad in ("", "_pad")
] + ["b1024_pad_eqwall", "b3072_pad_eqwall", "b3072_pad_lr15_eqwall"]
SURVEY = [arm for arm in ARMS if not arm.endswith(("_seed1", "_eqwall"))]
ROUNDS = 12
_PEAK = re.compile(r"round \d+ VRAM: peak ([\d.]+) GiB allocated, ([\d.]+) GiB reserved")

_spec = importlib.util.spec_from_file_location(
    "parity_summary", "experiments/2026-12-29_step_program_parity/analysis/summarize.py"
)
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)
parity.ROOT, parity.RUNS = ROOT, RUNS


def _peak(arm: str) -> tuple[float, float]:
    """The arm's largest per-round VRAM peak: (allocated, reserved) GiB."""
    text = (RUNS / "logs" / f"{arm}.log").read_text(encoding="utf-8", errors="replace")
    peaks = [(float(a), float(r)) for a, r in _PEAK.findall(text)]
    return max(peaks, key=lambda p: p[1]) if peaks else (math.nan, math.nan)


def _at_wall(rounds: list, wall: float) -> float:
    """Diet loss at training wall time `wall`, linear between rounds."""
    points = [(r.training_wall, r.diet_loss) for r in rounds]
    for (w0, l0), (w1, l1) in zip(points, points[1:]):
        if w0 <= wall <= w1:
            return l0 + (l1 - l0) * (wall - w0) / (w1 - w0)
    return math.nan


def main() -> None:
    """Write every results/ file for the arms that have finished."""
    curves, speed, peaks = {}, {}, {}
    for arm in ARMS:
        if not (RUNS / arm / "run" / "rounds.csv").exists():
            continue
        lines = parity._log_lines(arm)
        evaluation = parity._evaluation_seconds(lines)
        curves[arm] = parity._rounds(arm, evaluation)
        peaks[arm] = _peak(arm)
        try:
            speed[arm] = parity._throughput(lines, evaluation, parity._cards_per_step(arm))
        except ZeroDivisionError:
            pass  # fewer than 2 log windows: no steady speed
    out = ROOT / "results"
    with open(out / "throughput.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "s_per_step", "cards_per_s", "examples_graded_per_s", "steady_windows",
             "startup_s", "mean_evaluation_s", "peak_allocated_gib", "peak_reserved_gib"]
        )
        for arm, t in speed.items():
            writer.writerow(
                [arm, f"{t.seconds_per_step:.4f}", f"{t.cards_per_second:.0f}",
                 f"{t.examples_per_second:.0f}", t.windows, f"{t.startup_seconds:.0f}",
                 f"{t.evaluation_seconds:.1f}", *peaks[arm]]
            )
    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "round", "step", "wall_s", "training_wall_s", "diet_loss",
             "dojos_below_1", "dojos", "mean_deck_auc_all"]
        )
        for arm, rounds in curves.items():
            for r in rounds:
                writer.writerow(
                    [arm, r.index, r.step, f"{r.wall:.1f}", f"{r.training_wall:.1f}",
                     f"{r.diet_loss:.4f}", r.below_one, r.dojos, f"{r.deck_auc:.4f}"]
                )
    finished = [a for a in SURVEY if a in curves and len(curves[a]) == ROUNDS]
    common = min((curves[a][-1].training_wall for a in finished), default=math.nan)
    with open(out / "matched.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "rounds", "last_step", "last_diet_loss", "last_deck_auc",
             "training_wall_per_round_s", "common_training_wall_s", "diet_loss_at_common_wall"]
        )
        for arm, rounds in curves.items():
            last = rounds[-1]
            per_round = (
                (last.training_wall - rounds[0].training_wall) / (len(rounds) - 1)
                if len(rounds) > 1
                else math.nan
            )
            writer.writerow(
                [arm, len(rounds), last.step, f"{last.diet_loss:.4f}", f"{last.deck_auc:.4f}",
                 f"{per_round:.1f}", f"{common:.1f}", f"{_at_wall(rounds, common):.4f}"]
            )
    if curves:
        parity._plot(curves)
    print((out / "throughput.csv").read_text(encoding="utf-8"))
    print((out / "matched.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
