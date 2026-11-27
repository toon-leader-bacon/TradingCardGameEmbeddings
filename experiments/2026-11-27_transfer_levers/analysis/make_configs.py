"""Write the arms' run configs into configs/ from the knob-sweeps base
(NOTEBOOK.md, Method). Only run_directory and, for arm G, the sources
change; everything else (whitening stats, feature cache, teacher, holdout,
schedule) is the base's, so X and the teacher caches are shared and every
checkpoint's enrichment matches the scorer's reference.

    python experiments/2026-11-27_transfer_levers/analysis/make_configs.py
"""

from pathlib import Path

import numpy as np
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
BASE = Path("experiments/2026-11-22_resident_knob_sweeps/configs/base.yaml")
RUNS = "data/runs/2026-11-27_transfer_levers"
ANCHORS = {"recon": (0.3, 1.0, 3.0), "relational": (0.3, 1.0, 3.0)}
# arm G: four trained games held out of every run, scored as unseen
EVALUATION_GAMES = ("hearthstone", "flesh_and_blood", "one_piece", "lorcana")
GAME_COUNTS = {1: 2, 3: 2, 5: 2, 10: 1}  # k -> draws
SUBSET_SEED = 0
CONTROL_SEEDS = (1, 2)


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    base = yaml.safe_load((root / BASE).read_text())
    out = EXPERIMENT / "configs"
    out.mkdir(exist_ok=True)
    pool = sorted(
        {s["game"] for s in base["sources"]} - set(EVALUATION_GAMES),
        key=[s["game"] for s in base["sources"]].index,
    )
    pool_sources = [s for s in base["sources"] if s["game"] in pool]
    # arm A: the 10-game pool with an anchor (the anchor is a driver flag)
    for kind, betas in ANCHORS.items():
        for beta in betas:
            name = f"anchor_{kind}_b{beta:g}"
            _write(
                out / f"{name}.yaml",
                {**base, "run_directory": f"{RUNS}/{name}", "sources": pool_sources},
            )
    # the arm-A control's extra seeds (games10_d0 is seed 0)
    for seed in CONTROL_SEEDS:
        name = f"games10_d0_s{seed}"
        _write(
            out / f"{name}.yaml",
            {
                **base,
                "run_directory": f"{RUNS}/{name}",
                "seed": seed,
                "sources": pool_sources,
            },
        )
    rng = np.random.default_rng(SUBSET_SEED)
    subsets = {}
    for k, draws in GAME_COUNTS.items():
        for draw in range(draws):
            chosen = sorted(rng.choice(len(pool), size=k, replace=False))
            games = [pool[i] for i in chosen]
            name = f"games{k}_d{draw}"
            subsets[name] = games
            sources = [s for s in base["sources"] if s["game"] in games]
            _write(
                out / f"{name}.yaml",
                {**base, "run_directory": f"{RUNS}/{name}", "sources": sources},
            )
    # the data-volume check (design review): one game, the largest
    subsets["games1_mtg"] = ["mtg"]
    _write(
        out / "games1_mtg.yaml",
        {
            **base,
            "run_directory": f"{RUNS}/games1_mtg",
            "sources": [s for s in base["sources"] if s["game"] == "mtg"],
        },
    )
    _write(out / "game_subsets.yaml", subsets)


def _write(path: Path, document: dict) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
