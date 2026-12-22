#!/usr/bin/env bash
# The main runs of 2026-12-21_step_path_profile, one after another.
# From the project root: bash experiments/2026-12-21_step_path_profile/analysis/run_arms.sh
# Each arm: data/runs/2026-12-21_step_path_profile/<arm>/{run,profile,console.log}.
# An arm whose run/ exists is skipped: delete a crashed arm's directory
# (after recording it in the Log) to re-run it.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-21_step_path_profile
R=data/runs/2026-12-21_step_path_profile
CONFIG=$E/configs/base_b1024.yaml

run_arm() {  # arm, then extra flags/overrides
  local arm=$1; shift
  if [ -e "$R/$arm/run" ]; then echo "skip $arm (exists)"; return; fi
  mkdir -p "$R/$arm"
  echo "$(date -Iseconds) start $arm $*"
  PYTHONPATH=. "$PY" $E/analysis/profile_run.py "$CONFIG" --out "$R/$arm/profile" \
    --probe-every 20 --sleep-ms 120 \
    --set "run.run_directory=$R/$arm/run" "$@" > "$R/$arm/console.log" 2>&1
  local rc=$?
  echo "$(date -Iseconds) end $arm exit $rc"
}

run_arm base_b1024
run_arm base_b1024_rep
run_arm bare_b1024 --bare
run_arm inline_b1024 --set run.planner_runway=0
run_arm pinned_b1024 --pin-tasks
run_arm pinned_inline_b1024 --pin-tasks --set run.planner_runway=0
run_arm pinned_b512 --pin-tasks --set run.step_budget=512
run_arm pinned_b2048 --pin-tasks --set run.step_budget=2048
