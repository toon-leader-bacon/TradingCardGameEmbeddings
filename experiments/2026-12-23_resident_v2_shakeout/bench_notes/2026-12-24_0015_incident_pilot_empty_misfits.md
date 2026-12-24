# 2026-12-24 00:15 · incident: the pilot stopped at its first window (empty misfit dojo)

**Run:** p0_smoke · **Config:** `configs/p0_smoke.yaml` · **Exit:** 1 · **Duration:** 3 min (00:08:13-00:11:27), assembly only

What happened: assembly finished (VRAM probe at 32,768 slots: worst
14.05 GiB of 15.71 GiB available), then entering the first training
window raised `ValueError: dojo 'misfits.mtg' has no TRAIN example to
train on` (`contrastive_drafting.py:128`, from
`ResidentTrainer._number_window`). Misfit dojos are derived: their
anchors are the cards no other dojo covers. With 7.16M MTG decks
tonight (the full deck snapshot), every TRAIN-tier MTG card is covered,
so the misfit dojo is empty; it is accepted at assembly and refused
only when a window trains it. Log:
`data/runs/2026-12-23_resident_v2_shakeout/logs/p0_smoke.log`. The
profiler's steps.csv and plans.csv were written (headers only), so the
pilot's own question (does the profiler flush on exit) is answered yes.

Classed as: small issue (1 of 5). **W finding:** a valid config whose
derived dojo comes out empty passes `--check` and crashes at the first
window; assembly should refuse it (or drop it with a warning). Not fixed
in code tonight (the code under test stays at 27d0163).

Action: one assembly pass that lists every dojo with an empty TRAIN
split (`analysis/empty_train_dojos.py`, `logs/s3_empty.log`), then drop
them all through `make_configs.py --drop` and retry the pilot once.
