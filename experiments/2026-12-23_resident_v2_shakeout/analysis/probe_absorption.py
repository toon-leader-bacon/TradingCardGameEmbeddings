"""Per step style: how much of a probe's GPU sleep the host absorbed.

A probe queues a GPU sleep before the step. A step that waits for the GPU
inside take() grows by about the sleep; one that never waits does not.
Usage: python probe_absorption.py <steps.csv> [--skip 20]
Prints, per style (the dojo name's first part), unprobed vs probed median
take_ms and each timed section's median growth on probed steps.
"""

import argparse
import csv
import statistics
from collections import defaultdict

SECTIONS = ["take_ms", "wait_ms", "copy_host_ms", "assemble_ms", "task_ms",
            "task_loss_ms", "loss_of_ms", "backward_ms", "clip_ms", "optim_ms",
            "model_ms", "normalization_ms", "reader_ms", "head_ms", "context_ms",
            "stage_wait_ms"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("steps")
    parser.add_argument("--skip", type=int, default=20)
    args = parser.parse_args()
    rows = list(csv.DictReader(open(args.steps, encoding="utf-8")))[args.skip:]
    columns = [c for c in SECTIONS if c in rows[0]]
    sleeps = [float(r["sleep_gpu_ms"]) for r in rows if r["probe"] == "1"]
    print(f"probes {len(sleeps)}, sleep median {statistics.median(sleeps):.2f} ms, "
          f"min {min(sleeps):.2f}, max {max(sleeps):.2f}")
    groups: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: {"0": [], "1": []})
    for row in rows:
        groups[row["dojo"].split(".")[0]][row["probe"]].append(row)
    print("style              n0  n1  " + " ".join(f"{c[:-3]:>9}" for c in columns))
    for style, parts in sorted(groups.items()):
        if not parts["0"] or not parts["1"]:
            continue
        growth = []
        for column in columns:
            base = statistics.median(float(r[column]) for r in parts["0"])
            probed = statistics.median(float(r[column]) for r in parts["1"])
            growth.append(f"{base:5.2f}{probed - base:+5.1f}" if column == "take_ms"
                          else f"{probed - base:+9.2f}")
        print(f"{style:18} {len(parts['0']):3} {len(parts['1']):3}  " + " ".join(growth))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
