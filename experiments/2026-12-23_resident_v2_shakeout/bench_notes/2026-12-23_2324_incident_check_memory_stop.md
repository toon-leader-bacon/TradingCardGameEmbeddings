# 2026-12-23 23:24 · incident: the first --check was stopped for low memory

What happened: `run_resident_training.py configs/r1_main.yaml --check`
(started 23:03:00) was stopped by Claude Code's background-shell memory
check while the session was idle. Its log ends at 23:03:10, after the
frozen ModernBERT loaded: it was building X (encoding every game's tree
chunks, the feature cache cold), which logs nothing until it finishes.
The stop time is not recorded; the notice arrived by 23:24, when 19.3 GB
of RAM was free. Log: `data/runs/2026-12-23_resident_v2_shakeout/logs/s2_check1.log`.

Classed as: memory stop (1). Cause unknown: the X build over 15 games
(MTG alone 35,130 cards) may hold a large host buffer, or the machine
went into its pre-sleep state (seen before: memory notes 2026-11-26 and
2026-12-22). No RAM was sampled, so the two cannot be told apart.

Action: wait ~20 min, retry once with the RAM sampler running beside
it (`logs/s2_check2.resources.csv`), so a second stop shows whose memory
it was. A second stop halts the check step.
