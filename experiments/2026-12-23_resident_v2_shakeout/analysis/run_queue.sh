#!/usr/bin/env bash
# Run the shake-out queue in order, one run at a time; skip runs that
# would start after the cut-off (CUTOFF, HH:MM, default 06:00).
#   bash experiments/2026-12-23_resident_v2_shakeout/analysis/run_queue.sh a1_p32k a2_p16k ...
E=experiments/2026-12-23_resident_v2_shakeout
R=data/runs/2026-12-23_resident_v2_shakeout
CUTOFF=${CUTOFF:-06:00}
for run in "$@"; do
  now=$(date +%H:%M)
  if [[ "$now" > "$CUTOFF" && "$now" < "12:00" ]]; then
    echo "$(date -Iseconds) skip $run (past $CUTOFF)" >> $R/logs/queue.log
    continue
  fi
  bash $E/analysis/run_one.sh "$run"
done
echo "$(date -Iseconds) queue done" >> $R/logs/queue.log
