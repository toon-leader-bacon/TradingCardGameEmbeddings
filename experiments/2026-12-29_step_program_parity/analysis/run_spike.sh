#!/usr/bin/env bash
# The compose-ahead spike's real runs, one after another (project root):
# bash experiments/2026-12-29_step_program_parity/analysis/run_spike.sh
# Each: spike_real.py <mode> under ram_watch (stopped below 3 GB free, exit 99);
# logs/<arm>.log, results/<arm>.json.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-29_step_program_parity
R=data/runs/2026-12-29_step_program_parity
for pair in timing:spike_timing gil:spike_gil capture:spike_capture; do
  mode=${pair%%:*}; arm=${pair##*:}
  if [ -e "$R/$arm/run" ]; then echo "refused: $R/$arm/run exists"; continue; fi
  mkdir -p "$R/$arm"
  git rev-parse HEAD > "$R/$arm/provenance.txt"
  echo "$(date -Iseconds) start $arm" | tee -a "$R/logs/queue.log"
  PYTHONPATH=. "$PY" experiments/2026-12-23_resident_v2_shakeout/analysis/ram_watch.py \
    --csv "$R/logs/$arm.ram.csv" --floor-gb 3 -- \
    "$PY" "$E/analysis/spike_real.py" "$mode" "$E/configs/$arm.yaml" "$E/results/$arm" \
    > "$R/logs/$arm.log" 2>&1
  echo "$(date -Iseconds) end $arm exit $?" | tee -a "$R/logs/queue.log"
done
