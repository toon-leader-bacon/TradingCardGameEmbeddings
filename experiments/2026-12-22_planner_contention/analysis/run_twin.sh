#!/usr/bin/env bash
# Step 4 of 2026-12-22_planner_contention: the process twin. A planner-only
# run in its own process (configs/twin_planner_input.yaml: 12 rounds, so it
# outlasts the training run) plans flat out while an inline training run
# (no planner thread) runs beside it.
# From the project root: bash experiments/2026-12-22_planner_contention/analysis/run_twin.sh
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-22_planner_contention
R=data/runs/2026-12-22_planner_contention
CONFIG=experiments/2026-12-21_step_path_profile/configs/base_b1024.yaml
if [ -e "$R/twin_inline/run" ] || [ -e "$R/twin_planner/run" ]; then echo "exists"; exit 1; fi
mkdir -p "$R/twin_planner" "$R/twin_inline"

echo "$(date -Iseconds) start twin_planner"
PYTHONPATH=. "$PY" $E/analysis/planner_probe_run.py --planner-only --probe-out "$R/twin_planner/probe" \
  $E/configs/twin_planner_input.yaml --out "$R/twin_planner/profile" --probe-every 0 \
  > "$R/twin_planner/console.log" 2>&1 &
planner=$!

# Wait until the planner process is planning (its runway started)
for _ in $(seq 1 180); do
  grep -q "planner runway:" "$R/twin_planner/console.log" 2>/dev/null && break
  sleep 1
done
echo "$(date -Iseconds) planner planning; start twin_inline"
PYTHONPATH=. "$PY" $E/analysis/dummy_run.py --dummy none \
  "$CONFIG" --out "$R/twin_inline/profile" --probe-every 20 --sleep-ms 120 \
  --set "run.run_directory=$R/twin_inline/run" --set run.planner_runway=0 \
  > "$R/twin_inline/console.log" 2>&1
echo "$(date -Iseconds) end twin_inline exit $?"
if kill -0 $planner 2>/dev/null; then echo "planner still running at training end (good)"; \
  else echo "WARNING: planner ended before training"; fi
wait $planner
echo "$(date -Iseconds) end twin_planner exit $?"
