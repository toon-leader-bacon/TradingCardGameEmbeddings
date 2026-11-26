# Incident: scoring check stopped for low memory

**When:** 2026-11-25, 21:42-21:44 · **Class:** stopped for low memory (triage table) · **Action:** not retried; waits for the human

## What happened

Before launching batch 4, the scoring pass (Log 2026-11-25, batch 4 design,
part C) was started on the 12 encoders that already exist, as a check of
`configs/eval_styles.yaml`: a copy of it without the batch 4 encoders, run
with `scripts/score_encoders.py` (evaluation `2026-11-22_resident_knob_sweeps_styles`).
Claude Code's background-shell memory check stopped it about two minutes in,
while it was still loading the text model (the last lines of the console
capture are the model-loading report). No scores were written:
`data/evaluations/2026-11-22_resident_knob_sweeps_styles/` holds only
`settings.json` and `run.log`.

Free RAM two minutes after the stop: 15.6 GB (the run threshold is 12 GB).
The controls scoring of 2026-11-22 ran the same script on the same games
without a stop.

## Action

The memory check's notice says not to restart the stopped job without the
human, so the scoring pass is not retried tonight. It is re-runnable: an
(encoder, game, split) already scored is skipped, and `settings.json` holds
no encoder list, so the full `configs/eval_styles.yaml` can run into the same
evaluation later.

Batch 4's training runs are a separate job, approved by the human and gated
by the launcher's own pre-flight (free RAM ≥ 12 GB), so the queue goes
ahead. Part D (the Gwent check) depends on the scoring setup and waits too.

## Where

- Console capture: `data/runs/2026-11-22_resident_knob_sweeps/scoring/styles_part1_console.log`
- Evaluation folder: `data/evaluations/2026-11-22_resident_knob_sweeps_styles/`
