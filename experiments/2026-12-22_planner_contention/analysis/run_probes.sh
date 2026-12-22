#!/usr/bin/env bash
# Step 3 of 2026-12-22_planner_contention: the planner's GIL share and memory.
# From the project root: bash experiments/2026-12-22_planner_contention/analysis/run_probes.sh
# Each arm: data/runs/2026-12-22_planner_contention/<arm>/{run,profile,probe,console.log}.
# An arm whose run/ exists is skipped.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-22_planner_contention
R=data/runs/2026-12-22_planner_contention
CONFIG=experiments/2026-12-21_step_path_profile/configs/base_b1024.yaml

common() {  # arm: the harness arguments every arm shares
  echo "$CONFIG --out $R/$1/profile --probe-every 20 --sleep-ms 120 --set run.run_directory=$R/$1/run"
}

probe_arm() {  # arm, then probe flags and overrides
  local arm=$1; shift
  if [ -e "$R/$arm/run" ]; then echo "skip $arm (exists)"; return; fi
  mkdir -p "$R/$arm"
  echo "$(date -Iseconds) start $arm $*"
  # shellcheck disable=SC2046
  # The config path first, then this arm's probe flags and overrides
  PYTHONPATH=. "$PY" $E/analysis/planner_probe_run.py --probe-out "$R/$arm/probe" \
    $(common "$arm") "$@" > "$R/$arm/console.log" 2>&1
  echo "$(date -Iseconds) end $arm exit $?"
}

dummy_arm() {  # arm, dummy kind
  local arm=$1 dummy=$2
  if [ -e "$R/$arm/run" ]; then echo "skip $arm (exists)"; return; fi
  mkdir -p "$R/$arm"
  echo "$(date -Iseconds) start $arm dummy=$dummy"
  # shellcheck disable=SC2046
  PYTHONPATH=. "$PY" $E/analysis/dummy_run.py --dummy "$dummy" --work-ms 4.4 --idle-ms 1.9 \
    $(common "$arm") --set run.planner_runway=0 > "$R/$arm/console.log" 2>&1
  echo "$(date -Iseconds) end $arm exit $?"
}

probe_arm po_gil --planner-only --gil
probe_arm po_mem --planner-only --mem
probe_arm inline_gil --gil --set run.planner_runway=0
probe_arm si5_gil --gil
dummy_arm dummy_sort sort
dummy_arm dummy_trickle trickle
