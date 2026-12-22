#!/usr/bin/env bash
# Step 2 of 2026-12-22_planner_contention: inline runway beside a dummy thread.
# From the project root: bash experiments/2026-12-22_planner_contention/analysis/run_dummies.sh
# Each arm: data/runs/2026-12-22_planner_contention/<arm>/{run,profile,console.log}.
# An arm whose run/ exists is skipped.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-22_planner_contention
R=data/runs/2026-12-22_planner_contention
CONFIG=experiments/2026-12-21_step_path_profile/configs/base_b1024.yaml

run_arm() {  # arm, dummy kind
  local arm=$1 dummy=$2
  if [ -e "$R/$arm/run" ]; then echo "skip $arm (exists)"; return; fi
  mkdir -p "$R/$arm"
  echo "$(date -Iseconds) start $arm dummy=$dummy"
  PYTHONPATH=. "$PY" $E/analysis/dummy_run.py --dummy "$dummy" --work-ms 4.4 --idle-ms 1.9 \
    "$CONFIG" --out "$R/$arm/profile" --probe-every 20 --sleep-ms 120 \
    --set "run.run_directory=$R/$arm/run" --set run.planner_runway=0 \
    > "$R/$arm/console.log" 2>&1
  echo "$(date -Iseconds) end $arm exit $?"
}

run_arm inline_ctl none
run_arm dummy_spin spin
run_arm dummy_copy copy
run_arm inline_ctl2 none
