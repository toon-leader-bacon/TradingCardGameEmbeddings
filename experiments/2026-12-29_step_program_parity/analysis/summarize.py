"""Summarize the parity pilot's runs into results/ (written before any results were read).

    python experiments/2026-12-29_step_program_parity/analysis/summarize.py

Reads, per arm, data/runs/2026-12-29_step_program_parity/<arm>/run/{rounds.csv,
scores.csv} and logs/<arm>.log. Writes:
- results/curves.csv: per arm and round: step, wall, training wall,
  diet loss, dojos below 1.0, mean deck AUC;
- results/families.csv: per arm, last round's mean normalized loss per family;
- results/throughput.csv: per arm: steady s/step, cards/s, examples graded/s
  (windows after the first), startup and mean evaluation seconds;
- results/verdicts.md: the noise band and the verdicts for P1, P2, H and O,
  by the notebook's rules;
- results/curves.png: diet loss against steps and training wall time.

Definitions are the notebook's Method. Diet loss is the mean of
normalized_validation_loss over the dojos in rounds.csv that have one.
"""

import csv
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("experiments/2026-12-29_step_program_parity")
RUNS = Path("data/runs/2026-12-29_step_program_parity")
ARMS = [
    "runway", "one_eager", "mixed_graph", "runway_long", "runway_seed1", "runway_repeat",
    "mixed_graph_seed1", "runway_long_seed1", "mixed_b512", "mixed_b2048", "mixed_b4096",
    "mixed_ledger_fix",
]
BAND_FLOOR = 0.008
HARNESS_TOLERANCE = 0.002
WALL_MATCH = 0.15
KEEP_RATIO = 0.9
FAMILIES = {
    "decks": ("decks.",),
    "deck_styles": (
        "missing_card.",
        "odd_one_out.",
        "cross_slice.",
        "slice_match.",
        "card_in_contexts.",
    ),
    "self_pairs": ("self_pairs.",),
    "teacher": ("teacher.",),
    "misfits": ("misfits.",),
    "metric": ("metric.",),
}

_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d) ")
_WINDOW = re.compile(r"\] (\d+) steps \(\d+ dojo-steps\), ([\d.]+) s/step")
_GRADED = re.compile(r"examples graded (\d+) \(")
_VALIDATION = re.compile(r"round (\d+) \(step \d+\) validation loss")


@dataclass
class Round:
    """One round of one arm."""

    index: int
    step: int
    wall: float
    training_wall: float
    diet_loss: float
    below_one: int
    dojos: int
    deck_auc: float


@dataclass
class Throughput:
    """One arm's steady-state speed and fixed costs."""

    seconds_per_step: float
    cards_per_second: float
    examples_per_second: float
    windows: int
    startup_seconds: float
    evaluation_seconds: float


def _seconds(line: str) -> float | None:
    """The line's HH:MM:SS timestamp in seconds, or None."""
    match = _TIME.match(line)
    if match is None:
        return None
    h, m, s = (int(g) for g in match.groups())
    return h * 3600 + m * 60 + s


def _log_lines(arm: str) -> list[tuple[float, str]]:
    """The arm's console log as (seconds since its first line, text), across midnight."""
    result: list[tuple[float, str]] = []
    start = previous = None
    offset = 0.0
    text = (RUNS / "logs" / f"{arm}.log").read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        t = _seconds(line)
        if t is None:
            continue
        if previous is not None and t + offset < previous - 3600:
            offset += 86400
        t += offset
        start = t if start is None else start
        previous = t
        result.append((t - start, line))
    return result


def _evaluation_seconds(lines: list[tuple[float, str]]) -> dict[int, float]:
    """Per round: seconds from its last log window to its validation line."""
    result: dict[int, float] = {}
    last_window = None
    for t, line in lines:
        if _WINDOW.search(line):
            last_window = t
        match = _VALIDATION.search(line)
        if match and last_window is not None:
            result[int(match.group(1))] = t - last_window
    return result


def _throughput(
    lines: list[tuple[float, str]], evaluation: dict[int, float], cards_per_step: int
) -> Throughput:
    """Steady speed from every log window after the first."""
    windows: list[tuple[int, float, int]] = []
    graded = 0
    first_window = None
    for t, line in lines:
        g = _GRADED.search(line)
        if g:
            graded += int(g.group(1))
        w = _WINDOW.search(line)
        if w:
            first_window = t if first_window is None else first_window
            # A window's per-dojo lines follow its summary line
            if windows:
                steps, sps, _ = windows[-1]
                windows[-1] = (steps, sps, graded)
            windows.append((int(w.group(1)), float(w.group(2)), 0))
            graded = 0
    if windows:
        steps, sps, _ = windows[-1]
        windows[-1] = (steps, sps, graded)
    steady = windows[1:]
    seconds = sum(s * sps for s, sps, _ in steady)
    steps = sum(s for s, _, _ in steady)
    examples = sum(g for _, _, g in steady)
    return Throughput(
        seconds_per_step=seconds / steps,
        cards_per_second=cards_per_step * steps / seconds,
        examples_per_second=examples / seconds,
        windows=len(steady),
        startup_seconds=first_window or math.nan,
        evaluation_seconds=statistics.mean(evaluation.values()),
    )


def _cards_per_step(arm: str) -> int:
    """The arm's B (run.step_budget) from its recorded config."""
    text = (RUNS / arm / "run" / "run_config.yaml").read_text(encoding="utf-8")
    return int(re.search(r"^  step_budget: (\d+)$", text, re.M).group(1))


def _rounds(arm: str, evaluation: dict[int, float]) -> list[Round]:
    """The arm's rounds from rounds.csv and scores.csv."""
    run = RUNS / arm / "run"
    by_round: dict[int, list[dict[str, str]]] = {}
    with open(run / "rounds.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_round.setdefault(int(row["round_index"]), []).append(row)
    auc: dict[int, float] = {}
    with open(run / "scores.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["scalar"] == "mean.deck_auc.all":
                auc[int(row["round_index"])] = float(row["value"])
    result: list[Round] = []
    spent = 0.0
    for index in sorted(by_round):
        rows = by_round[index]
        normalized = [
            float(r["normalized_validation_loss"])
            for r in rows
            if r["normalized_validation_loss"]
        ]
        spent += evaluation.get(index, 0.0)
        wall = float(rows[0]["elapsed_seconds"])
        result.append(
            Round(
                index=index,
                step=int(rows[0]["step"]),
                wall=wall,
                training_wall=wall - spent,
                diet_loss=statistics.mean(normalized),
                below_one=sum(1 for n in normalized if n < 1.0),
                dojos=len(normalized),
                deck_auc=auc.get(index, math.nan),
            )
        )
    return result


def _families(arm: str) -> dict[str, float]:
    """Last round's mean normalized loss per dojo family."""
    rows = list(csv.DictReader(open(RUNS / arm / "run" / "rounds.csv", encoding="utf-8")))
    last = max(int(r["round_index"]) for r in rows)
    result: dict[str, float] = {}
    for family, prefixes in FAMILIES.items():
        values = [
            float(r["normalized_validation_loss"])
            for r in rows
            if int(r["round_index"]) == last
            and r["normalized_validation_loss"]
            and r["dojo"].startswith(prefixes)
        ]
        result[family] = statistics.mean(values) if values else math.nan
    return result


def _outcome(delta: float, band: float) -> str:
    """'better', 'no clear difference' or 'worse', for delta = arm - reference (lower is better)."""
    if delta < -band:
        return "better"
    if delta > band:
        return "worse"
    return "no clear difference"


def _verdicts(curves: dict[str, list[Round]], speed: dict[str, Throughput]) -> list[str]:
    """The notebook's verdict rules, as markdown lines."""
    result: list[str] = []
    final = {arm: rounds[-1] for arm, rounds in curves.items()}
    band = BAND_FLOOR
    if "runway" in final and "runway_seed1" in final:
        gap = abs(final["runway"].diet_loss - final["runway_seed1"].diet_loss)
        band = max(2 * gap / math.sqrt(2), BAND_FLOOR)
        result.append(f"- Seed pair gap {gap:.4f}; noise band {band:.4f} (floor {BAND_FLOOR}).")
    m = final.get("mixed_graph")
    if m and "runway" in final:
        delta = m.diet_loss - final["runway"].diet_loss
        verdict = {"better": "supported", "worse": "refuted"}.get(
            _outcome(delta, band), "no clear difference"
        )
        result.append(
            f"- H (equal steps): M {m.diet_loss:.4f} vs runway {final['runway'].diet_loss:.4f}, "
            f"delta {delta:+.4f}: {verdict}."
        )
    if m and "runway_long" in curves:
        long_rounds = curves["runway_long"]
        last = long_rounds[-1]
        ratio = last.training_wall / m.training_wall
        if abs(ratio - 1) <= WALL_MATCH:
            point, note = last, "final round (on schedule)"
        else:
            point = min(long_rounds, key=lambda r: abs(r.training_wall - m.training_wall))
            note = f"round {point.index}, nearest M's training wall (off-schedule)"
        delta = m.diet_loss - point.diet_loss
        outcome = _outcome(delta, band)
        met = "met" if outcome != "worse" else "not met"
        result.append(
            f"- P1 (equal training wall): runway_long/M training wall ratio {ratio:.2f}; "
            f"compared with runway_long's {note}: M {m.diet_loss:.4f} vs {point.diet_loss:.4f}, "
            f"delta {delta:+.4f} ({outcome}): {met}."
        )
    if "mixed_graph" in speed and "runway" in speed:
        s, r = speed["mixed_graph"], speed["runway"]
        ratios = {
            "examples graded/s": s.examples_per_second / r.examples_per_second,
            "cards/s": s.cards_per_second / r.cards_per_second,
            "steps/s": r.seconds_per_step / s.seconds_per_step,
        }
        best = max(ratios.values())
        parts = ", ".join(f"{k} {v:.2f}x" for k, v in ratios.items())
        met = "met" if best >= KEEP_RATIO else "not met"
        result.append(f"- P2 (throughput, bar {KEEP_RATIO:.2f}x): {parts}: {met}.")
    o = final.get("one_eager")
    if o and "runway" in final:
        gap = abs(o.diet_loss - final["runway"].diet_loss)
        verdict = "matches" if gap <= HARNESS_TOLERANCE else "DIVERGES (harness bug to find)"
        result.append(
            f"- O (harness): one_eager {o.diet_loss:.4f} vs runway "
            f"{final['runway'].diet_loss:.4f}, gap {gap:.4f} (tolerance {HARNESS_TOLERANCE}): {verdict}."
        )
    return result


def _plot(curves: dict[str, list[Round]]) -> None:
    """Diet loss against steps and against training wall time."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for arm, rounds in curves.items():
        left.plot([r.step for r in rounds], [r.diet_loss for r in rounds], marker="o", label=arm)
        right.plot(
            [r.training_wall for r in rounds], [r.diet_loss for r in rounds], marker="o", label=arm
        )
    left.set(xlabel="step", ylabel="diet loss (1.0 = baseline)", title="against steps")
    right.set(xlabel="training wall time (s)", title="against training wall time")
    left.legend()
    figure.tight_layout()
    figure.savefig(ROOT / "results" / "curves.png", dpi=120)


def main() -> None:
    """Write every results/ file for the arms that have finished."""
    curves: dict[str, list[Round]] = {}
    speed: dict[str, Throughput] = {}
    families: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        if not (RUNS / arm / "run" / "rounds.csv").exists():
            continue
        lines = _log_lines(arm)
        evaluation = _evaluation_seconds(lines)
        curves[arm] = _rounds(arm, evaluation)
        speed[arm] = _throughput(lines, evaluation, _cards_per_step(arm))
        families[arm] = _families(arm)
    out = ROOT / "results"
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
    with open(out / "families.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", *FAMILIES])
        for arm, values in families.items():
            writer.writerow([arm, *(f"{values[k]:.4f}" for k in FAMILIES)])
    with open(out / "throughput.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["arm", "s_per_step", "cards_per_s", "examples_graded_per_s",
             "steady_windows", "startup_s", "mean_evaluation_s"]
        )
        for arm, t in speed.items():
            writer.writerow(
                [arm, f"{t.seconds_per_step:.4f}", f"{t.cards_per_second:.0f}",
                 f"{t.examples_per_second:.0f}", t.windows, f"{t.startup_seconds:.0f}",
                 f"{t.evaluation_seconds:.1f}"]
            )
    verdicts = _verdicts(curves, speed)
    (out / "verdicts.md").write_text(
        "# Verdicts (generated by analysis/summarize.py)\n\n" + "\n".join(verdicts) + "\n",
        encoding="utf-8",
    )
    _plot(curves)
    print("\n".join(verdicts))


if __name__ == "__main__":
    main()
