#!/usr/bin/env bash
# Profile one config's assembly (--check: nothing trained) with py-spy
# (raw collapsed stacks, 50 Hz, non-blocking, subprocesses), under the RAM
# watchdog. Writes data/runs/<id>/pyspy/<name>.txt and logs/<name>.log.
#   bash experiments/2026-12-23_resident_v2_shakeout/analysis/run_pyspy_check.sh <config name> <out name>
set -u
cfg="$1"; name="$2"
E=experiments/2026-12-23_resident_v2_shakeout
R=data/runs/2026-12-23_resident_v2_shakeout
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
SPY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/py-spy.exe
mkdir -p $R/pyspy
echo "$(date -Iseconds) start $name (py-spy --check of $cfg)" >> $R/logs/queue.log
PYTHONPATH=. "$PY" "$E/analysis/ram_watch.py" --csv "$R/logs/$name.ram.csv" --floor-gb 3 -- \
  "$SPY" record --subprocesses --rate 50 --nonblocking --format raw -o "$R/pyspy/$name.txt" -- \
  "$PY" scripts/run_resident_training.py "$E/configs/$cfg.yaml" --check > "$R/logs/$name.log" 2>&1
code=$?
echo "$(date -Iseconds) end $name exit $code" >> $R/logs/queue.log
exit $code
