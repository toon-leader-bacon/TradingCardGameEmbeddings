"""Attribute a py-spy raw profile of assembly to its stages: for each
sample (one line of collapsed stack plus a count), the first frame whose
function names a known stage; prints samples and share per stage.

    python experiments/2026-12-23_resident_v2_shakeout/analysis/pyspy_stages.py <raw.txt> [--depth N]
"""

import sys
from collections import Counter

STAGES = [
    ("probe", "measured_vram"),
    ("model load (from_pretrained)", "from_pretrained"),
    ("X build", "open_run_tables"),
    ("teachers", "teacher"),
    ("dojo build", "_built_dojos"),
    ("stage manager / units", "stage"),
    ("imports", "_find_and_load"),
]

path = sys.argv[1]
totals: Counter[str] = Counter()
leaves: dict[str, Counter[str]] = {}
for line in open(path, encoding="utf-8", errors="replace"):
    stack, _, count = line.rstrip().rpartition(" ")
    if not count.isdigit():
        continue
    frames = stack.split(";")
    stage = "other"
    for name, key in STAGES:
        if any(key in frame for frame in frames):
            stage = name
            break
    totals[stage] += int(count)
    leaves.setdefault(stage, Counter())[frames[-1][:110]] += int(count)
whole = sum(totals.values())
for stage, count in totals.most_common():
    print(f"{stage:32s} {count:6d} {100 * count / whole:5.1f}%  ({count / 50:.0f} s at 50 Hz)")
    for leaf, n in leaves[stage].most_common(4):
        print(f"      {n:6d}  {leaf}")
