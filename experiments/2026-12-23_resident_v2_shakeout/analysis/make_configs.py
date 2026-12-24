"""Write this experiment's launch configs from configs/resident_v2/scale_full.yaml.

Every arm is the main config with one change (see the notebook's Method).
Dojos whose data is missing on this machine are dropped by name through
--drop (each drop is logged in the notebook).

    python experiments/2026-12-23_resident_v2_shakeout/analysis/make_configs.py \
        [--drop name ...]
"""

import argparse
import copy
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path("experiments/2026-12-23_resident_v2_shakeout")
RUNS = "data/runs/2026-12-23_resident_v2_shakeout"
SOURCE = Path("configs/resident_v2/scale_full.yaml")

# The short arms: one round, no sweep (round scoring only runs on swept rounds)
ARM_STEPS = 4000
NEVER = 1000
# The pilot: enough steps for the profiler's files and a few log windows
SMOKE_STEPS = 300


def _main(config: dict[str, Any]) -> dict[str, Any]:
    """The main run: scale_full under the tree chunker, 4 rounds of 10k
    steps, swept every 2 rounds."""
    result = copy.deepcopy(config)
    result["model"]["chunker"] = "tree"
    phase = result["phases"][0]
    phase["max_rounds"] = 4
    result["staging"]["sweep"]["every_rounds"] = 2
    result["staging"]["sweep"]["examples_per_dojo"] = 2048
    return result


def _arm(config: dict[str, Any]) -> dict[str, Any]:
    """An arm's base: the main config, one round of ARM_STEPS, no sweep."""
    result = copy.deepcopy(config)
    phase = result["phases"][0]
    phase["max_rounds"] = 1
    phase["steps_per_round"] = ARM_STEPS
    phase["lr_schedule"]["warmup_steps"] = 500
    result["staging"]["sweep"]["every_rounds"] = NEVER
    return result


def _slots(count: int) -> Callable[[dict[str, Any]], None]:
    def change(config: dict[str, Any]) -> None:
        config["run"]["slot_budget"] = count

    return change


def _inline(config: dict[str, Any]) -> None:
    config["run"]["planner_runway"] = 0


def _expanded(config: dict[str, Any]) -> None:
    config["chunk_mods"]["expanded"] = [
        {"kind": "expand", "select": {"kind": "rate", "rate": 0.5}}
    ]
    config["shared_augmentations"] = {"every_card": "expanded"}


def _tight(config: dict[str, Any]) -> None:
    config["run"]["vram_budget_mib"] = 7000  # 3.09 GiB fixed (a6 try 1) + ~3.75 GiB for 5.29 GiB of units
    config["staging"]["policy"] = {"kind": "exhaustion_rotation", "passes": 1}


def _rotate(config: dict[str, Any]) -> None:
    # Added 01:10: a6 at 7000 MiB held everything (3.09 GiB fixed + 2.2 GiB
    # of units); 4700 MiB sits between fixed + the largest unit (3.88 GiB)
    # and fixed + every unit (5.29 GiB), so the StageManager must rotate.
    _tight(config)
    config["run"]["vram_budget_mib"] = 4700


def _inline_p16k(config: dict[str, Any]) -> None:
    # Added 01:20: does inline planning still beat the runway at the shorter step?
    _slots(16384)(config)
    _inline(config)


def _unchanged(config: dict[str, Any]) -> None:
    del config


ARMS: dict[str, Callable[[dict[str, Any]], None]] = {
    "a1_p32k": _unchanged,
    "a2_p16k": _slots(16384),
    "a3_p64k": _slots(65536),
    "a4_inline": _inline,
    "a5_expand": _expanded,
    "a6_tight": _tight,
    "a7_p32k_rep": _unchanged,
    "a6b_rotate": _rotate,
    # Added 01:20, follow-ups on the slot budget (notebook Log 01:20)
    "a8_p8k": _slots(8192),
    "a9_p24k": _slots(24576),
    "a10_p16k_inline": _inline_p16k,
}


def _written(name: str, config: dict[str, Any]) -> None:
    config["run"]["run_directory"] = f"{RUNS}/{name}/run"
    path = ROOT / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, width=100))
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drop", nargs="*", default=[])
    args = parser.parse_args()

    source = yaml.safe_load(SOURCE.read_text())
    dropped = set(args.drop)
    unknown = dropped - {dojo["name"] for dojo in source["dojos"]}
    if unknown:
        raise SystemExit(f"no such dojos: {sorted(unknown)}")
    source["dojos"] = [d for d in source["dojos"] if d["name"] not in dropped]

    main_config = _main(source)
    _written("r1_main", main_config)
    smoke = _arm(main_config)
    smoke["phases"][0]["steps_per_round"] = SMOKE_STEPS
    smoke["phases"][0]["lr_schedule"]["warmup_steps"] = 50
    _written("p0_smoke", smoke)
    for name, change in ARMS.items():
        config = _arm(main_config)
        change(config)
        _written(name, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
