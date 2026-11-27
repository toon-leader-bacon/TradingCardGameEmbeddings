#!/bin/sh
# Q5's run queue (lab_technician): each name in order, one GPU job at a
# time. Before each run: a health check (free RAM >= 12 GB, free VRAM >=
# 13 GB, data drive >= 100 GB); a failed check waits 20 min and checks
# once more, then the queue stops. Each run: provenance (commit, patch,
# versions) into its run directory, console to logs/<run>.log, a line in
# queue.log. Runs with latest/encoder.pt are skipped. Names ending in
# "@pilot" run 2,000 steps into pilots/<arm>.
#   sh experiments/2026-11-27_card_granularity/analysis/run_queue.sh name [name...]
cd "$(dirname "$0")/../../.." || exit 1
PY=G:/Projects/venvs/tcg-rocm/Scripts/python.exe
E=experiments/2026-11-27_card_granularity
RUNS=data/runs/2026-11-27_card_granularity
LOG=$RUNS/queue.log
mkdir -p $RUNS/logs $RUNS/pilots
export HF_HUB_OFFLINE=1
export PYTHONPATH=".;$E/analysis"

health() {
  $PY -c "
import shutil, torch, ctypes
class M(ctypes.Structure):
    _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong), ('avail', ctypes.c_ulonglong),
                ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('x', ctypes.c_ulonglong)]
m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
ram = m.avail / 2**30
vram = torch.cuda.mem_get_info()[0] / 2**30
disk = shutil.disk_usage('G:/').free / 2**30
ok = ram >= 12 and vram >= 13 and disk >= 100
print(f'ram {ram:.1f} GiB free, vram {vram:.1f} GiB free, disk {disk:.0f} GiB free: {\"ok\" if ok else \"FAIL\"}')
raise SystemExit(0 if ok else 1)
"
}

for name in "$@"; do
  arm=${name%@pilot}
  arm=$(echo $arm | sed 's/_s[0-9]*$//')
  config=$E/configs/${name%@pilot}.yaml
  extra=""
  if [ "$name" != "${name%@pilot}" ]; then
    run=$RUNS/pilots/$arm
    extra="--pilot --set run_directory=$run --set schedule.steps_per_round=2000 --set schedule.max_rounds=1 --set schedule.warmup_steps=200"
    logname=pilot_$arm
  else
    run=$RUNS/${name}
    logname=$name
  fi
  if [ -f $run/latest/encoder.pt ]; then
    echo "$(date '+%F %T') skip $name (done)" >> $LOG
    continue
  fi
  if ! check=$(health); then
    echo "$(date '+%F %T') health $name: $check; waiting 20 min" >> $LOG
    sleep 1200
    if ! check=$(health); then
      echo "$(date '+%F %T') health $name: $check; QUEUE STOPPED" >> $LOG
      exit 2
    fi
  fi
  echo "$(date '+%F %T') health $name: $check" >> $LOG
  echo "$(date '+%F %T') start $name (arm $arm)" >> $LOG
  $PY $E/analysis/granular_training.py $config --arm $arm $extra > $RUNS/logs/$logname.log 2>&1
  rc=$?
  if [ -d $run ]; then
    git rev-parse HEAD > $run/provenance_commit.txt
    git diff HEAD -- $E src scripts > $run/provenance.patch
    $PY -c "import torch, transformers, platform; print('torch', torch.__version__, '| transformers', transformers.__version__, '| python', platform.python_version(), '|', torch.cuda.get_device_name(0))" > $run/provenance_versions.txt 2>/dev/null
  fi
  echo "$(date '+%F %T') end $name exit $rc" >> $LOG
done
echo "$(date '+%F %T') queue empty" >> $LOG
