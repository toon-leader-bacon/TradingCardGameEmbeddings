#!/bin/sh
# Train every arm's run in order (control, anchors, game count), one at a
# time, skipping runs that already have latest/encoder.pt; then score.
# A failed run is logged and skipped (its directory is left for triage).
#   sh experiments/2026-11-27_transfer_levers/analysis/run_queue.sh [names...]
cd "$(dirname "$0")/../../.." || exit 1
PY=G:/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-11-27_transfer_levers
RUNS=data/runs/2026-11-27_transfer_levers
LOG=$RUNS/queue.log
mkdir -p $RUNS
NAMES=${*:-"games10_d0 games10_d0_s1 games10_d0_s2 anchor_relational_b0.3 anchor_relational_b1 anchor_relational_b3 anchor_recon_b0.3 anchor_recon_b1 anchor_recon_b3 games1_d0 games1_d1 games1_mtg games3_d0 games3_d1 games5_d0 games5_d1"}
for name in $NAMES; do
  if [ -f $RUNS/$name/latest/encoder.pt ]; then
    echo "$(date +%H:%M:%S) skip $name (done)" >> $LOG
    continue
  fi
  echo "$(date +%H:%M:%S) start $name" >> $LOG
  case $name in
    anchor_*)
      kind=$(echo $name | sed 's/^anchor_\([a-z]*\)_b.*/\1/')
      beta=$(echo $name | sed 's/^anchor_[a-z]*_b//')
      PYTHONPATH=. $PY $E/analysis/anchored_training.py $E/configs/$name.yaml \
        --anchor $kind --beta $beta > $RUNS/$name.console.log 2>&1 ;;
    *)
      PYTHONPATH=. $PY scripts/run_resident_training.py $E/configs/$name.yaml \
        > $RUNS/$name.console.log 2>&1 ;;
  esac
  rc=$?
  echo "$(date +%H:%M:%S) end $name exit $rc" >> $LOG
done
echo "$(date +%H:%M:%S) scoring" >> $LOG
PYTHONPATH=. $PY $E/analysis/score_levers.py > $RUNS/scores.console.log 2>&1
rc=$?
echo "$(date +%H:%M:%S) scoring exit $rc" >> $LOG
