"""Write this experiment's launch configs from the shake-out's p0_smoke config.

Every arm is p0_smoke (every dojo kind over the 15 games, 152 diet dojos)
with a longer budget, a sweep every round (so every round is validated,
scored and checkpointed), and the engine settings of its arm (see the
notebook's Method).

    python experiments/2026-12-29_step_program_parity/analysis/make_configs.py
"""

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path("experiments/2026-12-29_step_program_parity")
RUNS = "data/runs/2026-12-29_step_program_parity"
SOURCE = Path("experiments/2026-12-23_resident_v2_shakeout/configs/p0_smoke.yaml")

ROUNDS = 12
STEPS_PER_ROUND = 500
# The runway's steps per round when matched to the mixed graph arm's wall
# time: 33 ms vs 13 ms per step in the 2026-12-29 dev benchmark, so 2.5x.
LONG_STEPS_PER_ROUND = 1250
LOG_EVERY = 250
PROFILE_ROUNDS = 3
SLOTS_PER_CARD = 32


def _arm(
    base: dict[str, Any],
    name: str,
    steps_per_round: int,
    seed: int,
    engine: str,
    step: dict[str, Any] | None,
) -> dict[str, Any]:
    """One arm: base with its run directory, budget, seed and engine."""
    result = copy.deepcopy(base)
    result["run"]["run_directory"] = f"{RUNS}/{name}/run"
    result["run"]["log_every"] = LOG_EVERY
    result["run"]["engine"] = engine
    result["seed"] = seed
    phase = result["phases"][0]
    phase["steps_per_round"] = steps_per_round
    phase["max_rounds"] = ROUNDS
    result["staging"]["sweep"]["every_rounds"] = 1
    if step is not None:
        result["step"] = step
    return result


def main() -> None:
    """Write configs/<arm>.yaml for every arm."""
    base = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    one = {"composer": {"kind": "one_dojo"}, "mode": "eager"}
    mixed = {"composer": {"kind": "reserved_shares"}, "mode": "graph"}
    arms = {
        "runway": _arm(base, "runway", STEPS_PER_ROUND, 0, "runway", None),
        "one_eager": _arm(base, "one_eager", STEPS_PER_ROUND, 0, "program", one),
        "mixed_graph": _arm(base, "mixed_graph", STEPS_PER_ROUND, 0, "program", mixed),
        "runway_long": _arm(
            base, "runway_long", LONG_STEPS_PER_ROUND, 0, "runway", None
        ),
        "runway_seed1": _arm(base, "runway_seed1", STEPS_PER_ROUND, 1, "runway", None),
        # Added 2026-12-29 after the first queue: a same-seed repeat of the
        # control, to tell run-to-run divergence from a harness difference
        "runway_repeat": _arm(base, "runway_repeat", STEPS_PER_ROUND, 0, "runway", None),
        # Added 2026-12-29 after the results: second seeds of the two arms P1 rests on
        "mixed_graph_seed1": _arm(
            base, "mixed_graph_seed1", STEPS_PER_ROUND, 1, "program", mixed
        ),
        "runway_long_seed1": _arm(
            base, "runway_long_seed1", LONG_STEPS_PER_ROUND, 1, "runway", None
        ),
    }
    # Added 2026-12-29: a short profiled mixed run (py-spy), and a batch-size
    # survey of the mixed graph arm (B 512 / 2,048 / 4,096; B 1,024 is
    # mixed_graph), with the slot budget scaled with B (32 slots per card)
    profiled = _arm(base, "prof_mixed_graph", STEPS_PER_ROUND, 0, "program", mixed)
    profiled["phases"][0]["max_rounds"] = PROFILE_ROUNDS
    arms["prof_mixed_graph"] = profiled
    for cards in (512, 2048, 4096):
        name = f"mixed_b{cards}"
        config = _arm(base, name, STEPS_PER_ROUND, 0, "program", mixed)
        config["run"]["step_budget"] = cards
        config["run"]["slot_budget"] = SLOTS_PER_CARD * cards
        arms[name] = config
    # Added 2026-12-29 after commit 13b9e24 (vectorized ledger, device
    # memory guard): the profiled run's config timed without py-spy, and
    # B 4,096 again, expected to stop with DeviceMemoryOverrun
    timed = copy.deepcopy(profiled)
    timed["run"]["run_directory"] = f"{RUNS}/mixed_ledger_fix/run"
    arms["mixed_ledger_fix"] = timed
    guarded = copy.deepcopy(arms["mixed_b4096"])
    guarded["run"]["run_directory"] = f"{RUNS}/mixed_b4096_guard/run"
    arms["mixed_b4096_guard"] = guarded
    for name, config in arms.items():
        path = ROOT / "configs" / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
