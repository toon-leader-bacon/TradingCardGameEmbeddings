#!/usr/bin/env bash
# Run the arms in order, one at a time. Before each, wait up to 10 min for
# at least 12 GB of free RAM; if it never comes, stop the queue (exit 3).
#   bash experiments/2026-12-31_large_run_config_sweep/analysis/run_queue.sh runway one_eager ...
E=experiments/2026-12-31_large_run_config_sweep
R=data/runs/2026-12-31_large_run_config_sweep
mkdir -p $R/logs
free_gb() { powershell.exe -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB)" | tr -d '\r'; }
for run in "$@"; do
  for i in $(seq 1 20); do
    f=$(free_gb); [ "$f" -ge 12 ] && break
    echo "$(date -Iseconds) wait $run: ${f} GB free" >> $R/logs/queue.log; sleep 30
  done
  f=$(free_gb)
  if [ "$f" -lt 12 ]; then echo "$(date -Iseconds) halt before $run: ${f} GB free" >> $R/logs/queue.log; exit 3; fi
  echo "$(date -Iseconds) $run: ${f} GB free at start" >> $R/logs/queue.log
  bash $E/analysis/run_one.sh "$run"
done
echo "$(date -Iseconds) queue done" >> $R/logs/queue.log
