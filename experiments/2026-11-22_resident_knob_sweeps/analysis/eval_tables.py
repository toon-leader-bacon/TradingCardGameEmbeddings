"""Tables from the scoring pass and the Gwent check (score_encoders.py
outputs under data/evaluations/), into results/:

1. results/eval_styles.csv: one row per encoder of evaluation
   2026-11-22_resident_knob_sweeps_styles (TEST split): the trained games'
   mean held-out-anchor deck AUC (the ranking statistic's view; the
   scorer's "mean" is over the 14 trained games), Gundam deck AUC with its
   bootstrap interval, rarity-tier label recovery (nearest label centroid,
   and its lift over the majority label, both averaged over the five
   games with rarity labels), effective rank and mean cosine.
2. results/eval_final.csv: one row per encoder of evaluation
   2026-11-22_resident_knob_sweeps_final (--final): Gwent deck AUC with
   its interval, Gwent faction, type and rarity-tier nearest-centroid
   accuracy, Gwent effective rank and mean cosine, Gundam deck AUC (TEST),
   and the trained games' mean held-out-anchor deck AUC on VALIDATION.

Prints both as markdown, with the majority-label baselines.

    python experiments/2026-11-22_resident_knob_sweeps/analysis/eval_tables.py
"""

import csv
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
RESULTS = EXPERIMENT / "results"
EVALUATIONS = EXPERIMENT.parents[1] / "data" / "evaluations"
STYLES = EVALUATIONS / "2026-11-22_resident_knob_sweeps_styles" / "scores.csv"
FINAL = EVALUATIONS / "2026-11-22_resident_knob_sweeps_final" / "scores.csv"
RARITY_GAMES = ("mtg", "pokemon", "hearthstone", "flesh_and_blood", "slay_the_spire_2")

# (encoder, role, split, game, scalar) -> (value, lo95, hi95)
Scores = dict[tuple[str, str, str, str, str], tuple[float, str, str]]


def read_scores(path: Path) -> tuple[Scores, list[str]]:
    """The scores keyed by (encoder, role, split, game, scalar), and the
    encoders in file order."""
    scores: Scores = {}
    order: list[str] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["encoder"],
                row["role"],
                row["split"],
                row["game"],
                row["scalar"],
            )
            scores[key] = (float(row["value"]), row["lo95"], row["hi95"])
            if row["encoder"] not in order:
                order.append(row["encoder"])
    return scores, order


def interval(scores: Scores, key: tuple[str, str, str, str, str]) -> str:
    """'value [lo, hi]' to 3 decimals."""
    value, lo, hi = scores[key]
    return f"{value:.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def rarity_mean(scores: Scores, encoder: str, split: str, scalar: str) -> float:
    """The rarity-tier label scalar averaged over RARITY_GAMES."""
    values = [
        scores[(encoder, "trained", split, game, f"label.rarity_tier.{scalar}")][0]
        for game in RARITY_GAMES
    ]
    return sum(values) / len(values)


def styles_rows(scores: Scores, order: list[str]) -> list[dict[str, str]]:
    """One row per encoder of the scoring pass (TEST)."""
    result = []
    for encoder in order:
        nearest = rarity_mean(scores, encoder, "test", "nearest_centroid")
        majority = rarity_mean(scores, encoder, "test", "majority")
        result.append(
            {
                "encoder": encoder,
                "trained_heldout_anchor": f"{scores[(encoder, 'trained', 'test', 'mean', 'deck_auc.heldout_anchor')][0]:.4f}",
                "gundam_deck_auc": interval(
                    scores, (encoder, "held_out_test", "test", "gundam", "deck_auc.all")
                ),
                "rarity_nearest_centroid": f"{nearest:.3f}",
                "rarity_lift_over_majority": f"{nearest - majority:+.3f}",
                "trained_effective_rank": f"{scores[(encoder, 'trained', 'test', 'mean', 'effective_rank')][0]:.1f}",
                "trained_mean_cosine": f"{scores[(encoder, 'trained', 'test', 'mean', 'mean_cosine')][0]:.3f}",
            }
        )
    return result


def final_rows(scores: Scores, order: list[str]) -> list[dict[str, str]]:
    """One row per encoder of the Gwent check (--final)."""
    result = []
    gwent = ("held_out_validation", "validation", "gwent")
    for encoder in order:
        label = {
            name: scores[(encoder, *gwent, f"label.{name}.nearest_centroid")][0]
            for name in ("faction", "type", "rarity_tier")
        }
        result.append(
            {
                "encoder": encoder,
                "gwent_deck_auc": interval(scores, (encoder, *gwent, "deck_auc.all")),
                "gwent_faction": f"{label['faction']:.3f}",
                "gwent_type": f"{label['type']:.3f}",
                "gwent_rarity_tier": f"{label['rarity_tier']:.3f}",
                "gwent_effective_rank": f"{scores[(encoder, *gwent, 'effective_rank')][0]:.1f}",
                "gwent_mean_cosine": f"{scores[(encoder, *gwent, 'mean_cosine')][0]:.3f}",
                "gundam_deck_auc": f"{scores[(encoder, 'held_out_test', 'test', 'gundam', 'deck_auc.all')][0]:.3f}",
                "trained_heldout_anchor_validation": f"{scores[(encoder, 'trained', 'validation', 'mean', 'deck_auc.heldout_anchor')][0]:.4f}",
            }
        )
    return result


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def print_markdown(rows: list[dict[str, str]]) -> None:
    columns = list(rows[0])
    print("| " + " | ".join(columns) + " |")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("| " + " | ".join(row[c] for c in columns) + " |")
    print()


def main() -> None:
    styles, styles_order = read_scores(STYLES)
    final, final_order = read_scores(FINAL)
    style_rows = styles_rows(styles, styles_order)
    gwent_rows = final_rows(final, final_order)
    write_csv(RESULTS / "eval_styles.csv", style_rows)
    write_csv(RESULTS / "eval_final.csv", gwent_rows)
    print_markdown(style_rows)
    print_markdown(gwent_rows)
    any_encoder = final_order[0]
    gwent = ("held_out_validation", "validation", "gwent")
    baselines = {
        name: final[(any_encoder, *gwent, f"label.{name}.majority")][0]
        for name in ("faction", "type", "rarity_tier")
    }
    print(
        "Gwent majority-label baselines:",
        {k: round(v, 3) for k, v in baselines.items()},
    )
    print(
        "Rarity majority baseline (5 trained games, TEST):",
        round(rarity_mean(styles, styles_order[0], "test", "majority"), 3),
    )


if __name__ == "__main__":
    main()
