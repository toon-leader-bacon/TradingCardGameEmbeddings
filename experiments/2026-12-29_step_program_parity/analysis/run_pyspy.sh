#!/usr/bin/env bash
# One run under py-spy (raw collapsed stacks, 100 Hz, non-blocking,
# subprocesses) and the RAM watchdog.
#   bash experiments/2026-12-29_step_program_parity/analysis/run_pyspy.sh <arm>
# Writes data/runs/2026-12-29_step_program_parity/<arm>/{run,pyspy.txt,provenance.txt}, logs/<arm>.log.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
SPY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/py-spy.exe
E=experiments/2026-12-29_step_program_parity
R=data/runs/2026-12-29_step_program_parity
run=$1
mkdir -p "$R/$run" "$R/logs"
if [ -e "$R/$run/run" ]; then echo "refused: $R/$run/run exists"; exit 2; fi
{ echo "commit $(git rev-parse HEAD)"; git status --short; git diff; } > "$R/$run/provenance.txt" 2>&1
echo "$(date -Iseconds) start $run (py-spy)" | tee -a "$R/logs/queue.log"
PYTHONPATH=. "$PY" experiments/2026-12-23_resident_v2_shakeout/analysis/ram_watch.py \
  --csv "$R/logs/$run.ram.csv" --floor-gb 3 -- \
  "$SPY" record --subprocesses --rate 100 --nonblocking --format raw -o "$R/$run/pyspy.txt" -- \
  "$PY" scripts/run_resident_training.py "$E/configs/$run.yaml" > "$R/logs/$run.log" 2>&1
rc=$?
echo "$(date -Iseconds) end $run exit $rc" | tee -a "$R/logs/queue.log"
exit $rc
