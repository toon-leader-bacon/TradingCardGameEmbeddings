# 2026-12-24 00:03 · incident: the third --check was stopped for low memory

What happened: the third `--check` (23:59, the 74 metric dojos dropped;
`data/runs/2026-12-23_resident_v2_shakeout/logs/s2_check3.log`) was
stopped by Claude Code's memory check at about 00:03, during dojo
building: its last lines (00:02:46-00:02:49) build the remaining metric
dojos' tensor tables. A separate 40 s sampler test at 00:00:47-00:01:19
saw the check's Python at 5.3-5.4 GB working set with 13.7-13.8 GB
free. At 00:03:17 19.3 GB was free again.

Classed as: memory stop (2), the second in the check step (the first:
`2026-12-23_2324_incident_check_memory_stop.md`). Both stops came
during assembly of the full config, so the machine's pre-sleep state is
the less likely cause this time: assembly itself probably passes the
memory the machine has.

Action: no blind retry. One diagnostic check under a watchdog
(`analysis/ram_watch.py`: free RAM and the process's working set every
2 s to `logs/s2_check4.ram.csv`; the watchdog stops the check itself
below 4 GB free, before Claude Code's check). Its record decides: if
assembly needs more RAM than the machine has, the full config cannot
run here as designed, and the experiment falls back to a smaller game
set (a design change, logged in the notebook).
