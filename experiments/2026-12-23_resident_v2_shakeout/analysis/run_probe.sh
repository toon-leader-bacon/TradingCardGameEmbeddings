#!/usr/bin/env bash
# One run of 2026-12-23_resident_v2_shakeout, under profile_run_v2.py (the parent profiler plus finer timers and a self-correcting probe).
# From the project root: bash experiments/2026-12-23_resident_v2_shakeout/analysis/run_probe.sh <run> [--check]
# Outputs: data/runs/2026-12-23_resident_v2_shakeout/<run>/{run,profile,provenance.txt}
# and logs/<run>.log (console), logs/<run>.resources.csv (RAM/VRAM every 30 s),
# logs/<run>.ram.csv (free RAM every 2 s; the run is stopped below 3 GB free, exit 99).
# A run whose run/ exists is refused: record a crashed attempt, then move it aside.
set -u
PY=/c/Users/ender/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-12-23_resident_v2_shakeout
R=data/runs/2026-12-23_resident_v2_shakeout
run=$1; shift
mkdir -p "$R/$run" "$R/logs"
if [ -e "$R/$run/run" ]; then echo "refused: $R/$run/run exists"; exit 2; fi
log="$R/logs/$run.log"
[ -e "$log" ] && log="$R/logs/$run.attempt$(date +%H%M%S).log"
{
  echo "commit $(git rev-parse HEAD)"; git status --short; git diff
  "$PY" -c "import torch, sys; print(sys.version); print(torch.__version__, torch.cuda.get_device_name(0))"
} > "$R/$run/provenance.txt" 2>&1
rm -f "$R/logs/$run.finished"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$E/analysis/sample_resources.ps1" "$run" > /dev/null 2>&1 &
sampler=$!
echo "$(date -Iseconds) start $run $*" | tee -a "$R/logs/queue.log"
PYTHONPATH=. "$PY" "$E/analysis/ram_watch.py" --csv "$R/logs/$run.ram.csv" --floor-gb 3 -- \
  "$PY" "$E/analysis/profile_run_v2.py" \
  "$E/configs/$run.yaml" --out "$R/$run/profile" --probe-every 200 --sleep-ms 30 "$@" > "$log" 2>&1
rc=$?
touch "$R/logs/$run.finished"
wait $sampler 2>/dev/null
echo "$(date -Iseconds) end $run exit $rc" | tee -a "$R/logs/queue.log"
exit $rc
