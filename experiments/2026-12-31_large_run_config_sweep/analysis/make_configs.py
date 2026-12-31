"""Write this experiment's configs from the parity pilot's mixed_graph arm.

Every arm is experiments/2026-12-29_step_program_parity/configs/mixed_graph.yaml
(p0_smoke's 152 diet dojos over 15 games; program engine, reserved_shares,
graph mode; 12 rounds x 500 steps; every round swept) with only B (cards a
step), the slot budget (32 slots a card, as the 12-29 survey) and
step.pad_head_banks changed, and the seed for the second-seed arms.

    python experiments/2026-12-31_large_run_config_sweep/analysis/make_configs.py
"""

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path("experiments/2026-12-31_large_run_config_sweep")
RUNS = "data/runs/2026-12-31_large_run_config_sweep"
SOURCE = Path("experiments/2026-12-29_step_program_parity/configs/mixed_graph.yaml")
SIZES = (1024, 2048, 3072)
SLOTS_PER_CARD = 32
# Added 2026-12-31 after the survey (the equal-wall pair, Method): b1024_pad
# with steps per round scaled to b2048_pad's training wall per round
# (14.3 s / 11.4 s, results/matched.csv), 500 x 14.3 / 11.4 = 627
EQUAL_WALL_STEPS = 627
# Added 2026-12-31 after the follow-up read (the B 3,072 pair, Log): b3072_pad
# at b2048_pad's training wall per round, 500 x 14.3 / 16.7 = 428 steps, at
# the base learning rates and at 1.5x both (linear scaling from B 2,048)
B3072_EQUAL_WALL_STEPS = 428
LR_SCALE = 1.5


def _arm(base: dict[str, Any], cards: int, padded: bool, seed: int) -> tuple[str, dict[str, Any]]:
    """One arm: its name and config."""
    name = f"b{cards}" + ("_pad" if padded else "") + (f"_seed{seed}" if seed else "")
    result = copy.deepcopy(base)
    result["run"]["run_directory"] = f"{RUNS}/{name}/run"
    result["run"]["step_budget"] = cards
    result["run"]["slot_budget"] = SLOTS_PER_CARD * cards
    result["seed"] = seed
    if padded:
        result["step"]["pad_head_banks"] = True
    return name, result


def main() -> None:
    """Write configs/<arm>.yaml for the survey (seed 0) and the second seeds."""
    base = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    for seed in (0, 1):
        for cards in SIZES:
            for padded in (False, True):
                name, config = _arm(base, cards, padded, seed)
                path = ROOT / "configs" / f"{name}.yaml"
                path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
                print(path)
    name, config = _arm(base, 1024, True, 0)
    name = "b1024_pad_eqwall"
    config["run"]["run_directory"] = f"{RUNS}/{name}/run"
    config["phases"][0]["steps_per_round"] = EQUAL_WALL_STEPS
    path = ROOT / "configs" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(path)
    for name, scale in (("b3072_pad_eqwall", 1.0), ("b3072_pad_lr15_eqwall", LR_SCALE)):
        _, config = _arm(base, 3072, True, 0)
        config["run"]["run_directory"] = f"{RUNS}/{name}/run"
        phase = config["phases"][0]
        phase["steps_per_round"] = B3072_EQUAL_WALL_STEPS
        phase["encoder_lr"] = round(phase["encoder_lr"] * scale, 12)
        phase["head_lr"] = round(phase["head_lr"] * scale, 12)
        path = ROOT / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
