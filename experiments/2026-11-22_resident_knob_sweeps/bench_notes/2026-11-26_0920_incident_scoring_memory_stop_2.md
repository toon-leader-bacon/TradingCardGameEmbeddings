# Incident: scoring pass stopped for low memory again

**When:** 2026-11-26, 09:14-09:16 · **Class:** stopped for low memory, second stop of the same job (triage table: skip after a second stop) · **Action:** not retried; a split re-run proposed to the human

## What happened

The scoring pass (`configs/eval_styles.yaml`, 19 encoders, TEST only; Log
2026-11-26) was stopped by Claude Code's background-shell memory check about
two minutes in, as in the [first stop](2026-11-25_2144_incident_scoring_memory_stop.md)
on 2026-11-25. No scores were written. Free RAM about a minute later:
15.3 GB of 32 GB. The computer was in use (09:14), so pre-sleep mode is
unlikely this time.

## What the logs show

Both stops came after every model-backed encoder had loaded: the console
captures hold one model-loading report per encoder (11 of 11 in the first
attempt, 18 of 18 in this one) and nothing after, so the stop came at or
just after the start of building the games' canonical X.

`scripts/score_encoders.py`'s `load_encoders` loads each encoder as a full
model (text encoder included, through `load_checkpoint_model`) and keeps
only its head. If the process does not return the dropped models' memory,
its footprint grows with the number of encoders. The 2026-11-22 controls
scoring, which ran the same games without a stop, loaded one model. Not
measured: this is a reading of the code and logs, not a profile.

## Proposed

Run the same config in several smaller processes (3-4 encoders each, the
X-model encoder first in each), with free RAM and the process's working
set sampled. The scorer is re-runnable and its `settings.json` holds no
encoder list, so the parts write into the one evaluation. If memory still
runs short with few encoders, the cause is elsewhere and the scorer needs
engineering (an `architect` or bug-fix session), not another retry.

## Where

- Console capture: `data/runs/2026-11-22_resident_knob_sweeps/scoring/styles_console.log`
- First stop: `data/runs/2026-11-22_resident_knob_sweeps/scoring/styles_part1_console.log`
