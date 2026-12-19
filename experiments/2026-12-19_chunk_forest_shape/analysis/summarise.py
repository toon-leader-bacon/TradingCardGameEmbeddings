"""Turn measure.py's raw run tables into results/ (NOTEBOOK.md, Results).

    PYTHONPATH=. python experiments/2026-12-19_chunk_forest_shape/analysis/summarise.py \
        --run data/runs/2026-12-19_chunk_forest_shape/measure

Writes, under the experiment's results/:
- frontier_by_game.csv: per (game, frontier depth) the per-card width:
  mean, quantiles, max and the widest card;
- depth_profile.csv: per game the share of cards whose tree is deeper
  than each depth, and the deepest tree;
- distinct_nodes.csv: per (game, depth) nodes, distinct texts (concrete
  and wildcard spelling), wildcard keys, and the X rows and GiB if X
  held every node down to that depth;
- leaf_heavy_keys.csv: top-level keys whose leaf count passes the
  config's threshold at p99 over the cards holding them;
- expanding_keys.csv: top-level keys with more than one leaf below
  them on some card (leaves p99 and max over the cards holding them);
- repeated_keys.csv: wildcard keys that occur more than once on a card;
- key_spelling.csv: top-level keys holding ".", "[" or "]", deeper keys
  that needed escaping, and deeper keys spelt like a top-level key;
- sizing.csv: the Method's decision rules applied (W_max, P_max, X size,
  depth-cap flag), with the clamp share per game;
- control.csv: the depth-0/depth-1 control per game;
- frontier_p99.png.
"""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
GIB = 1024**3
NEVER_DECIDES = {"dominion"}
EXPANDING: list[dict] = []  # top-level keys with more than one leaf on some card


def read_csv(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(directory: Path, name: str, rows: list[dict]) -> None:
    with (directory / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def quantile(sorted_values: list[int], q: float) -> int:
    """Nearest-rank quantile (an observed value)."""
    return sorted_values[
        min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))
    ]


def power_of_two_at_least(n: float) -> int:
    return 1 << max(0, math.ceil(math.log2(max(n, 1))))


def frontier_columns(config: dict) -> list[tuple[str, str]]:
    return [
        (str(d), f"frontier_{d}" if d >= 0 else "frontier_all_leaves")
        for d in config["frontier_depths"]
    ]


def frontier_rows(cards_by_game: dict, config: dict) -> list[dict]:
    rows = []
    for game, cards in cards_by_game.items():
        for label, column in frontier_columns(config):
            ordered = sorted(cards, key=lambda c: int(c[column]))
            values = [int(c[column]) for c in ordered]
            row = {
                "game": game,
                "frontier_depth": label,
                "cards": len(values),
                "mean": round(sum(values) / len(values), 2),
            }
            for q in config["quantiles"]:
                row[f"p{q * 100:g}"] = quantile(values, q)
            row["max"] = values[-1]
            row["widest_card"] = ordered[-1]["name"]
            row["widest_uuid"] = ordered[-1]["nocab_uuid"]
            rows.append(row)
    return rows


def depth_profile_rows(cards_by_game: dict) -> list[dict]:
    rows = []
    for game, cards in cards_by_game.items():
        depths = [int(c["max_depth"]) for c in cards]
        deepest = max(depths)
        row = {
            "game": game,
            "cards": len(depths),
            "deepest": deepest,
            "deepest_card": max(cards, key=lambda c: int(c["max_depth"]))["name"],
        }
        for d in range(1, 7):
            row[f"share_deeper_than_{d}"] = round(
                sum(x > d for x in depths) / len(depths), 5
            )
        rows.append(row)
    return rows


def distinct_rows(raw: list[dict], config: dict) -> list[dict]:
    rows = []
    cumulative: dict[str, int] = defaultdict(int)
    width = config["encoder_dimension"] * config["bytes_per_value"]
    for r in sorted(raw, key=lambda r: (r["game"], int(r["depth"]))):
        concrete, wildcard = int(r["distinct_concrete"]), int(r["distinct_wildcard"])
        cumulative[r["game"]] += concrete
        rows.append(
            {
                "game": r["game"],
                "depth": int(r["depth"]),
                "nodes": int(r["nodes"]),
                "distinct_concrete": concrete,
                "distinct_wildcard": wildcard,
                "concrete_over_wildcard": (
                    round(concrete / wildcard, 3) if wildcard else ""
                ),
                "wildcard_keys": int(r["wildcard_keys"]),
                "mean_chars_distinct": round(
                    int(r["distinct_concrete_chars"]) / concrete, 1
                ),
                "x_rows_to_depth": cumulative[r["game"]],
                "x_gib_to_depth": round(cumulative[r["game"]] * width / GIB, 4),
            }
        )
    totals: dict[int, dict] = defaultdict(lambda: {"nodes": 0, "c": 0, "w": 0})
    for r in rows:
        t = totals[r["depth"]]
        t["nodes"] += r["nodes"]
        t["c"] += r["distinct_concrete"]
        t["w"] += r["distinct_wildcard"]
    running = 0
    for depth in sorted(totals):
        t = totals[depth]
        running += t["c"]
        rows.append(
            {
                "game": "ALL",
                "depth": depth,
                "nodes": t["nodes"],
                "distinct_concrete": t["c"],
                "distinct_wildcard": t["w"],
                "concrete_over_wildcard": round(t["c"] / t["w"], 3),
                "x_rows_to_depth": running,
                "x_gib_to_depth": round(running * width / GIB, 4),
            }
        )
    return rows


def key_tables(
    keys: list[dict], config: dict
) -> tuple[list[dict], list[dict], list[dict]]:
    heavy, repeated, spelling = [], [], []
    for k in keys:
        if k.get("leaves_max") and int(k["leaves_max"]) > 1:
            EXPANDING.append(
                {
                    "game": k["game"],
                    "key": k["key"],
                    "cards": int(k["cards"]),
                    "leaves_p99": int(k["leaves_p99"]),
                    "leaves_max": int(k["leaves_max"]),
                }
            )
        if (
            k.get("leaves_p99")
            and int(k["leaves_p99"]) > config["leaf_heavy_key_threshold"]
        ):
            heavy.append(
                {
                    "game": k["game"],
                    "key": k["key"],
                    "cards": int(k["cards"]),
                    "leaves_p99": int(k["leaves_p99"]),
                    "leaves_max": int(k["leaves_max"]),
                }
            )
        if int(k["max_per_card"]) > 1:
            repeated.append(
                {
                    "game": k["game"],
                    "key": k["key"],
                    "depth": int(k["depth"]),
                    "cards": int(k["cards"]),
                    "cards_repeated": int(k["cards_repeated"]),
                    "share_repeated": round(
                        int(k["cards_repeated"]) / int(k["cards"]), 4
                    ),
                    "max_per_card": int(k["max_per_card"]),
                }
            )
        for flag in ("top_level_special", "deep_escaped", "spelt_like_top_level_key"):
            if k[flag] == "True":
                spelling.append(
                    {
                        "game": k["game"],
                        "key": k["key"],
                        "depth": int(k["depth"]),
                        "issue": flag,
                        "cards": int(k["cards"]),
                    }
                )
    heavy.sort(key=lambda r: -r["leaves_p99"])
    repeated.sort(key=lambda r: -r["max_per_card"])
    return heavy, repeated, spelling


def sizing_rows(
    cards_by_game: dict,
    frontier: list[dict],
    distinct: list[dict],
    heavy: list[dict],
    config: dict,
) -> list[dict]:
    """The Method's decision rules (NOTEBOOK.md, Method, Predictions and
    decision rules)."""
    p999 = {(r["game"], r["frontier_depth"]): r["p99.9"] for r in frontier}
    means = {(r["game"], r["frontier_depth"]): r["mean"] for r in frontier}
    rows = []
    batch = config["batch_size"]
    # Dominion is reported apart and never decides (NOTEBOOK.md, Method)
    deciding = [g for g in cards_by_game if g not in NEVER_DECIDES]
    for label in ("1", "2", "-1"):
        width_game = max(deciding, key=lambda g: p999[(g, label)])
        worst = p999[(width_game, label)]
        w_max = power_of_two_at_least(worst)
        column = f"frontier_{label}" if label != "-1" else "frontier_all_leaves"
        clamp = {
            g: round(sum(int(c[column]) > w_max for c in cards) / len(cards), 5)
            for g, cards in cards_by_game.items()
        }
        mean_game = max(deciding, key=lambda g: means[(g, label)])
        worst_mean = means[(mean_game, label)]
        rows.append(
            {
                "frontier_depth": label,
                "w_max_rule": "power of two >= max over games of p99.9 width",
                "max_p99_9": worst,
                "w_max_deciding_game": width_game,
                "w_max": w_max,
                "clamped_share_max": max(clamp.values()),
                "clamped_share_by_game": json.dumps(clamp),
                "p_max_rule": f"power of two >= B ({batch}) x max over games of mean width",
                "worst_game_mean": worst_mean,
                "p_max_deciding_game": mean_game,
                "p_max": power_of_two_at_least(batch * worst_mean),
                "padded_slots_at_w_max": batch * w_max,
            }
        )
    full = max(r["x_gib_to_depth"] for r in distinct if r["game"] == "ALL")
    rows.append(
        {
            "frontier_depth": "X",
            "x_gib_all_nodes": full,
            "x_rule": "depth cap or tiering needed if > 4 GiB",
            "x_over_bar": full > 4,
            "leaf_heavy_keys": len(heavy),
            "deep_card_threshold": config["deep_card_threshold"],
        }
    )
    return rows


def plot(frontier: list[dict], config: dict, directory: Path) -> None:
    """p99 width per frontier depth. Games whose width changes past
    depth 1 are drawn in colour; games flat from depth 1 on in grey."""
    labels = [str(d) for d in config["frontier_depths"]]
    lookup = {(r["game"], r["frontier_depth"]): r for r in frontier}
    games = sorted({r["game"] for r in frontier})

    def series(game: str) -> list[int]:
        return [int(lookup[(game, label)]["p99"]) for label in labels]

    def p999(game: str) -> list[int]:
        return [int(lookup[(game, label)]["p99.9"]) for label in labels]

    changing = [
        g for g in games if len(set(series(g)[1:])) > 1 or len(set(p999(g)[1:])) > 1
    ]
    flat = [g for g in games if g not in changing]
    figure, axis = plt.subplots(figsize=(10, 6))
    x = range(len(labels))
    for i, game in enumerate(flat):
        axis.plot(
            x,
            series(game),
            color="#b0b0b0",
            linewidth=1,
            label=f"{len(flat)} games flat from depth 1" if i == 0 else None,
        )
    palette = ["#2a6fbb", "#d1495b", "#edae49", "#00798c", "#66a182", "#8d5a97"]
    for color, game in zip(palette, changing):
        axis.plot(
            x, series(game), color=color, marker="o", linewidth=2, label=f"{game}, p99"
        )
        axis.plot(
            x,
            p999(game),
            color=color,
            linestyle="--",
            linewidth=1,
            label=f"{game}, p99.9",
        )
    axis.set_xticks(list(x), [v if v != "-1" else "all leaves" for v in labels])
    axis.set_yscale("log", base=2)
    axis.set_xlabel("frontier depth (0 = whole card, 1 = top-level fields)")
    axis.set_ylabel("chunks per card over the game's cards (log 2)")
    axis.set_title("How wide a card gets as its tree is expanded")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(directory / "frontier_p99.png", dpi=130)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    out = args.results
    info = json.loads((args.run / "run_info.json").read_text(encoding="utf-8"))
    config = info["config"]
    out.mkdir(exist_ok=True)
    cards_by_game: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv(args.run / "cards.csv.gz"):
        cards_by_game[row["game"]].append(row)
    frontier = frontier_rows(cards_by_game, config)
    distinct = distinct_rows(read_csv(args.run / "distinct_nodes.csv"), config)
    heavy, repeated, spelling = key_tables(read_csv(args.run / "keys.csv"), config)
    write_csv(out, "frontier_by_game.csv", frontier)
    write_csv(out, "depth_profile.csv", depth_profile_rows(cards_by_game))
    write_csv(out, "distinct_nodes.csv", distinct)
    write_csv(
        out,
        "leaf_heavy_keys.csv",
        heavy
        or [
            {"game": "", "key": "(none: no top-level key passes the threshold at p99)"}
        ],
    )
    write_csv(out, "expanding_keys.csv", EXPANDING)
    write_csv(out, "repeated_keys.csv", repeated or [{"game": "", "key": "(none)"}])
    write_csv(
        out,
        "key_spelling.csv",
        spelling
        or [
            {
                "game": "",
                "key": "(none: no top_level_special, deep_escaped or "
                "spelt_like_top_level_key key in any game)",
            }
        ],
    )
    write_csv(
        out, "sizing.csv", sizing_rows(cards_by_game, frontier, distinct, heavy, config)
    )
    write_csv(
        out,
        "control.csv",
        [
            {
                "game": g,
                "cards": v["cards"],
                "mismatches": v["control_mismatches"],
                "structure_mismatches": v["structure_mismatches"],
                "width_shrinks": v["width_shrinks"],
                "binder_version": v["binder_version"],
            }
            for g, v in info["games"].items()
        ],
    )
    plot(frontier, config, out)
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
