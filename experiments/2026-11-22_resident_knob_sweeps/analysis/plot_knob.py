"""Batch 2 figure for one knob: its probes beside the base
(lr0.003_t0.0175, 3 seeds), TEST, seed 0. Three panels:
  1. final ranking statistic (13 trained games) against the knob's value;
  2. the ranking statistic against cumulative training time (seconds of
     training, X build and scoring left out), one line per probe, so
     values are compared at equal wall time as well as equal steps;
  3. final Gundam deck AUC against the knob's value.
The base's band is its 3-seed mean ± 2 x batch 0's seed SD (the
notebook's "no clear difference"). Reads results/probes.csv and
results/probe_summary.csv (collect_probes.py); writes
results/batch2_<slug>.png and prints the equal-time table.

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/plot_knob.py \
        --knob "batch size B" --base-value 1024 --slug batch_size
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"

BASE_PROBES = ("lr0.003_t0.0175", "lr0.003_t0.0175_s1", "lr0.003_t0.0175_s2")
BAND = {"final_rank_stat": 2 * 0.0040, "gundam.deck_auc.all": 2 * 0.0156}

INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
BASE_COLOUR, BAND_COLOUR = "#52514e", "#e4e3df"
RAMP = ("#a9c9ee", "#78a9e3", "#4f8bd9", "#2a6fc4", "#1d56a0", "#123f7a", "#0b2b57")


def read(name: str) -> list[dict[str, str]]:
    """The rows of results/<name>."""
    with (RESULTS / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


# A ratio "a:b" is the other sources' weight to the named one's, so "off"
# (self-pairs: none) and "decks only" sit past the largest ratio. Game
# balance is ordered by the exponent on each game's card count.
ENDS = {
    "off": float("inf"),
    "teacher only": 0.0,
    "decks only": float("inf"),
    "uniform": 0.0,
    "√cards": 0.5,
    "cards": 1.0,
}


def knob_position(value: str) -> float:
    """A value's place on its knob's axis: a number as itself, a ratio
    "a:b" as a / b, and the named ends ("teacher only" low, "off" and
    "decks only" high). knob_position("16:1") == 16.0."""
    if value in ENDS:
        return ENDS[value]
    if ":" in value:
        numerator, denominator = value.split(":")
        return float(numerator) / float(denominator)
    return float(value)


def knob_order(values: list[str], base_value: str) -> list[str]:
    """The knob's values with the base's, by knob_position if every value
    has one, else in probes.csv order with the base first."""
    result = [base_value, *values]
    try:
        return sorted(result, key=knob_position)
    except ValueError:
        return result


def curves(rows: list[dict[str, str]]) -> dict[str, list[tuple[float, float]]]:
    """probe -> [(cumulative training seconds, ranking statistic)] per round."""
    result: dict[str, list[tuple[float, float]]] = defaultdict(list)
    elapsed: dict[str, float] = defaultdict(float)
    for row in sorted(rows, key=lambda r: (r["probe"], int(r["round_index"]))):
        elapsed[row["probe"]] += float(row["train_seconds"])
        result[row["probe"]].append((elapsed[row["probe"]], float(row["rank_stat"])))
    return result


def at_time(curve: list[tuple[float, float]], seconds: float) -> float | None:
    """The ranking statistic of the last round finished by `seconds`."""
    done = [stat for elapsed, stat in curve if elapsed <= seconds]
    return done[-1] if done else None


def final_panel(axis, order, finals, base, column, title) -> None:
    """Final value per knob value; the base as its seed mean with a band."""
    mean = statistics.fmean(base)
    positions = range(len(order))
    axis.axhspan(mean - BAND[column], mean + BAND[column], color=BAND_COLOUR, lw=0)
    axis.axhline(mean, color=BASE_COLOUR, lw=1, ls=(0, (3, 2)))
    xs = [i for i, v in enumerate(order) if v in finals]
    axis.plot(
        xs,
        [finals[order[i]] for i in xs],
        color=RAMP[4],
        lw=2,
        marker="o",
        ms=8,
        mec=SURFACE,
        mew=2,
        zorder=3,
    )
    base_x = next(i for i, v in enumerate(order) if v not in finals)
    axis.errorbar(
        base_x,
        mean,
        yerr=statistics.stdev(base),
        color=INK,
        marker="D",
        ms=7,
        mec=SURFACE,
        mew=2,
        capsize=3,
        zorder=4,
    )
    axis.annotate(
        "base (3 seeds)",
        (base_x, mean),
        xytext=(6, 8),
        textcoords="offset points",
        fontsize=7.5,
        color=MUTED,
    )
    axis.set_xticks(positions, order)
    axis.set_title(title, loc="left", fontsize=9, color=INK)


def spread_labels(
    ends: list[tuple[float, float, str]], gap: float
) -> list[tuple[float, float, str]]:
    """The end labels (x, y, text), each moved up just enough to sit at
    least `gap` in y from every label whose x is within 25% of its own
    (labels far apart in x never collide). spread_labels([(1, 0.5, "a"),
    (1, 0.5, "b"), (9, 0.5, "c")], 0.1) == [(1, 0.5, "a"), (1, 0.6, "b"),
    (9, 0.5, "c")]."""
    result: list[tuple[float, float, str]] = []
    for x, y, text in sorted(ends, key=lambda end: end[1]):
        near = [placed for px, placed, _ in result if max(x, px) / min(x, px) < 1.25]
        for placed in sorted(near):
            if abs(y - placed) < gap:
                y = placed + gap
        result.append((x, y, text))
    return result


def time_panel(axis, order, probe_of, lines, base_curves) -> None:
    """Ranking statistic against cumulative training time, one line per
    value (light to dark with the value); the base seeds in gray."""
    for curve in base_curves:
        axis.plot(*zip(*curve), color=BASE_COLOUR, lw=1, alpha=0.6)
    shades = iter(RAMP[-len(probe_of) :] if len(probe_of) <= len(RAMP) else RAMP)
    ends: list[tuple[float, float, str]] = []
    for value in order:
        if value not in probe_of:
            continue
        xs, ys = zip(*lines[probe_of[value]])
        axis.plot(xs, ys, color=next(shades), lw=2, marker="o", ms=4)
        ends.append((xs[-1], ys[-1], value))
    every_y = [
        y for c in (*base_curves, *(lines[p] for p in probe_of.values())) for _, y in c
    ]
    for x, y, value in spread_labels(ends, 0.035 * (max(every_y) - min(every_y))):
        axis.annotate(
            value,
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
            va="center",
        )
    # Log time only when the probes' training times differ several-fold
    totals = [x for x, _, _ in ends] + [c[-1][0] for c in base_curves]
    logged = max(totals) / min(totals) > 3
    if logged:
        axis.set_xscale("log")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
    axis.margins(y=0.08)
    axis.set_xlabel(
        "cumulative training time, s" + (" (log)" if logged else ""),
        fontsize=8,
        color=MUTED,
    )
    axis.set_title(
        "Ranking statistic against training time (gray: base seeds)",
        loc="left",
        fontsize=9,
        color=INK,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--knob", required=True, help="the knob, as in probes.csv")
    parser.add_argument("--base-value", required=True, help="the base's value")
    parser.add_argument("--slug", required=True, help="output file name part")
    args = parser.parse_args()

    summary = {
        r["probe"]: r for r in read("probe_summary.csv") if r["status"] == "finished"
    }
    probes = [
        p
        for p, r in summary.items()
        if r["knob"] == args.knob and r["batch"] == "batch2"
    ]
    probe_of = {summary[p]["value"]: p for p in probes}
    order = knob_order(list(probe_of), args.base_value)
    rows = [r for r in read("probes.csv") if r["probe"] in (*probes, *BASE_PROBES)]
    lines = curves(rows)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=SURFACE)
    for axis, (column, title) in zip(
        (axes[0], axes[2]),
        (
            ("final_rank_stat", "Final ranking statistic (13 trained games)"),
            ("gundam.deck_auc.all", "Final Gundam deck AUC (held-out game)"),
        ),
    ):
        finals = {v: float(summary[p][column]) for v, p in probe_of.items()}
        base = [float(summary[p][column]) for p in BASE_PROBES]
        final_panel(axis, order, finals, base, column, title)
        axis.set_xlabel(args.knob, fontsize=8, color=MUTED)
    time_panel(axes[1], order, probe_of, lines, [lines[p] for p in BASE_PROBES])
    for axis in axes:
        axis.set_facecolor(SURFACE)
        axis.grid(axis="y", color=GRID, lw=0.8)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle(
        f"Batch 2: {args.knob}, 100k steps, TEST, seed 0. Band = base mean"
        " ± 2 × batch 0's seed SD (no clear difference)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
    )
    figure.tight_layout()
    out = RESULTS / f"batch2_{args.slug}.png"
    figure.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")

    # Equal-time table: each probe at the base's full training time
    base_time = statistics.fmean(lines[p][-1][0] for p in BASE_PROBES)
    print(f"base training time {base_time:.0f} s")
    print("value | probe | training s | final | at base's time")
    for value in order:
        if value in probe_of:
            curve = lines[probe_of[value]]
            stat = at_time(curve, base_time)
            shown = "no round done" if stat is None else f"{stat:.4f}"
            print(
                f"{value} | {probe_of[value]} | {curve[-1][0]:.0f} | {curve[-1][1]:.4f} | {shown}"
            )


if __name__ == "__main__":
    main()
