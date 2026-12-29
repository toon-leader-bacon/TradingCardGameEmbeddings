"""Split a py-spy raw profile's training-step samples by function.

    python experiments/2026-12-29_step_program_parity/analysis/pyspy_split.py <arm>

Reads data/runs/2026-12-29_step_program_parity/<arm>/pyspy.txt (py-spy
--format raw: "frame;frame;... count", outermost first) and keeps the
stacks under the program engine's take (one training step). Writes
results/pyspy_<arm>_inclusive.csv (per function: share of take's samples
with it anywhere on the stack) and results/pyspy_<arm>_leaf.csv (per
function: share as the innermost frame), and prints the top of each.
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/2026-12-29_step_program_parity")
RUNS = Path("data/runs/2026-12-29_step_program_parity")
_FRAME = re.compile(r"^(?P<name>.+?) \((?P<file>[^:()]+(?::[^:()]+)?):\d+\)$")
TOP = 30


def _short(frame: str) -> str:
    """'name (file:line)' as 'name (file)', with the path cut to src/... or the file name."""
    match = _FRAME.match(frame.strip())
    if match is None:
        return frame.strip()
    path = match.group("file").replace("\\", "/")
    cut = path.find("src/")
    return f"{match.group('name')} ({path[cut:] if cut >= 0 else path.split('/')[-1]})"


def _is_take(frame: str) -> bool:
    """Whether frame is the program engine's take."""
    return frame.startswith("take (") and "program_engine.py" in frame


def main() -> None:
    """Write both tables for the arm given on the command line."""
    arm = sys.argv[1]
    inclusive: Counter[str] = Counter()
    leaf: Counter[str] = Counter()
    total = in_take = 0
    for line in (RUNS / arm / "pyspy.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        stack, _, count_text = line.rpartition(" ")
        if not count_text.isdigit():
            continue
        count = int(count_text)
        total += count
        frames = stack.split(";")
        starts = [i for i, f in enumerate(frames) if _is_take(f)]
        if not starts:
            continue
        in_take += count
        below = [_short(f) for f in frames[starts[0]:]]
        for name in set(below):
            inclusive[name] += count
        leaf[below[-1]] += count
    for kind, counter in (("inclusive", inclusive), ("leaf", leaf)):
        path = ROOT / "results" / f"pyspy_{arm}_{kind}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["function", "samples", "share_of_take"])
            for name, n in counter.most_common():
                writer.writerow([name, n, f"{n / in_take:.4f}"])
    print(f"samples {total}, under take {in_take} ({in_take / max(total, 1):.1%})")
    for kind, counter in (("inclusive", inclusive), ("leaf", leaf)):
        print(f"-- {kind}")
        for name, n in counter.most_common(TOP):
            print(f"{n / in_take:6.1%}  {name}")


if __name__ == "__main__":
    main()
