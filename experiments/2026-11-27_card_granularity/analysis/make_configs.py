"""Q5's launch configs, from transfer_levers' 10-game pool control
(configs/games10_d0.yaml), into configs/<run>.yaml. NOTEBOOK.md, Method,
"Q5": every run drops the self_pairs sources, cuts `inputs:` to the
canonical recipe (V = 1), has no `evaluation:` block and no pinned RAM
cache tier (memory; numbers unchanged); token8 runs also drop MTG's and
Pokémon's sources. The arm itself is the training
script's --arm flag; run names are <arm>[_s<seed>].

Also prints the diff against games10_d0.yaml, for the Log.

    python experiments/2026-11-27_card_granularity/analysis/make_configs.py [run ...]

With run names, writes only those (a finished run's config is replaced by
its recorded resident_config.yaml and must not be overwritten).
"""

import copy
import difflib
import sys
from pathlib import Path

import yaml

SOURCE = Path("experiments/2026-11-27_transfer_levers/configs/games10_d0.yaml")
OUT = Path("experiments/2026-11-27_card_granularity/configs")
RUNS = Path("data/runs/2026-11-27_card_granularity")
POOL8_DROPPED = {"mtg", "pokemon"}
RUN_SEEDS = {
    "card_mean": (0, 1, 2),
    "field_meanpool": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_tokmeanpool": (0,),
    "field_attn": (0, 1, 2),  # re-seeded
    "valuekey_attn": (0, 1, 2),  # re-seeded
    "sentence_attn": (0, 1, 2),  # re-seeded
    "hybrid_attn": (0,),
    "token8_card_mean": (0,),
    "token8_attn": (0,),
    # Q6
    "field_mq4": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_mq8": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_mq4_tied": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_xf2": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_slots_dense": (0, 1, 2),  # re-seeded: passed its one-seed test
    "field_slots_flat": (0, 1, 2),  # re-seeded: passed its one-seed test
    # Q6 follow-up (human, 2026-11-29): 3 seeds from the start
    "field_slots_shuffled": (0, 1, 2),
    # Q7 (human, 2026-11-29): the field-set encoder's shape
    # seed 0 first; seeds 1 and 2 under the re-seed rule (Method, Q7)
    "field_sa_mean": (0,),
    "field_sa_mq8": (0,),
    "field_mq8_sa": (0,),
    "field_saself_mq8": (0,),  # capacity control for H7a: the blocks with self-only attention
}


def run_name(arm: str, seed: int) -> str:
    return arm if seed == 0 else f"{arm}_s{seed}"


def config_for(base: dict, arm: str, seed: int) -> dict:
    config = copy.deepcopy(base)
    config["run_directory"] = str(RUNS / run_name(arm, seed)).replace("\\", "/")
    config["seed"] = seed
    sources = [s for s in config["sources"] if s["positives"] != "self_pairs"]
    if arm.startswith("token8"):
        sources = [s for s in sources if s["game"] not in POOL8_DROPPED]
    config["sources"] = sources
    config["positives"].pop("self_pairs", None)
    config["inputs"] = {"recipes": [{"name": "canonical", "weight": 1, "steps": []}]}
    config.pop("evaluation", None)
    # No pinned RAM tier: it preallocates 4 GiB of non-pageable host memory
    # on its first put and only speeds lookups (rows round the same either way)
    config["model"]["feature_cache"].pop("ram", None)
    return config


def main() -> None:
    base = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    for arm, seeds in RUN_SEEDS.items():
        for seed in seeds:
            if wanted and run_name(arm, seed) not in wanted:
                continue
            config = config_for(base, arm, seed)
            path = OUT / f"{run_name(arm, seed)}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    shown = yaml.safe_dump(base, sort_keys=False).splitlines()
    for arm in ("field_attn", "token8_attn"):
        new = (OUT / f"{arm}.yaml").read_text(encoding="utf-8").splitlines()
        print(f"--- diff games10_d0 -> {arm}")
        print("\n".join(difflib.unified_diff(shown, new, lineterm="", n=0)))


if __name__ == "__main__":
    main()
