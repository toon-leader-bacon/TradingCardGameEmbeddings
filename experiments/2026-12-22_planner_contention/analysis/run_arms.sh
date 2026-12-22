#!/usr/bin/env bash
# The runs of 2026-12-22_planner_contention, one after another.
# From the project root: bash experiments/2026-12-22_planner_contention/analysis/run_arms.sh
# Each arm: data/runs/2026-12-22_planner_contention/<arm>/{run,profile,console.log}.
# An arm whose run/ exists is skipped: delete a crashed arm's directory
# (after recording it in the Log) to re-run it.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-22_planner_contention
R=data/runs/2026-12-22_planner_contention
CONFIG=experiments/2026-12-21_step_path_profile/configs/base_b1024.yaml

run_arm() {  # arm, switch interval (ms), then extra overrides
  local arm=$1 interval=$2; shift 2
  if [ -e "$R/$arm/run" ]; then echo "skip $arm (exists)"; return; fi
  mkdir -p "$R/$arm"
  echo "$(date -Iseconds) start $arm interval=${interval}ms $*"
  PYTHONPATH=. "$PY" $E/analysis/contention_run.py --switch-interval-ms "$interval" \
    "$CONFIG" --out "$R/$arm/profile" --probe-every 20 --sleep-ms 120 \
    --set "run.run_directory=$R/$arm/run" "$@" > "$R/$arm/console.log" 2>&1
  local rc=$?
  echo "$(date -Iseconds) end $arm exit $rc"
}

run_arm si0p5 0.5
run_arm inline 0.5 --set run.planner_runway=0
run_arm si1 1
run_arm si2 2
run_arm si5 5
run_arm si20 20
run_arm si0p5_rep 0.5
