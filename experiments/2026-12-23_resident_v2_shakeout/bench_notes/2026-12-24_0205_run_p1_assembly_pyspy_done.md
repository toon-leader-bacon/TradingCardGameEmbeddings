# 2026-12-24 02:05 · run p1_assembly_pyspy done: where assembly's 3 minutes go

**Run:** p1_assembly_pyspy (`configs/a1_p32k.yaml --check` under `py-spy record --subprocesses --rate 50 --nonblocking --format raw`) · **Exit:** check passed (01:54:55) · **Duration:** ~3 min (01:51-01:55)

Claude Code's memory check stopped the *shell* at ~01:54:46 (5.5 GB
free), but the check and py-spy it had started went on and finished:
"Check passed; nothing trained", then py-spy wrote its file (8,408
samples, 402 errors). Classed as: memory stop (4), with no loss.

## Key numbers (168 s sampled at 50 Hz; `results/assembly_pyspy_stages.txt`)

- **Dojo builds, 81.7 s (49%).** Within them: `DeckTable._block_order` 37.4 s (`deck_table.py:581-586`, a loop over rank kinds that runs over every deck entry each time: MTG has 177M entries); `host_spans.span_positions` 14.4 s; `deck_positives._covered_rows` 11.8 s (the misfit dojos' coverage); `deck_count` 4.3 s; `_tier_ordered_rows` 3.8 s.
- **Run tables (X), 54.1 s (32%).** `SqliteFeatureStore._query_in_batches` 38.1 s: X's frozen features read back from the SQLite disk tier on every run; `_count_rows` 4.1 s; card binder files 4.0 s; card snapshots 6.0 s.
- **Planning parts, 12.2 s (7%); round scoring set-up, 9.6 s (6%)** (`_game_embedding_scorer` 8.9 s, deck sampling); outside assembly (imports, start-up) 8.7 s.
- Teachers (cached), the VRAM probe, the model load: ~1 s each.

## Where the data is

`data/runs/2026-12-23_resident_v2_shakeout/pyspy/p1_assembly_pyspy.txt`; `logs/p1_assembly_pyspy.log`; `analysis/pyspy_stages.py`

## First observations

The deck tables are rebuilt on every run from the deck snapshots (the
TableStore lines say metric tables are stored; deck block orders are
not). With warm caches, two functions make up 45% of assembly:
`_block_order` and the SQLite feature reads. Both look cuttable without
changing what is built: one sort instead of a pass per rank, and an
in-memory or mapped X instead of row queries. That is a reading of the
stacks, not a tested fix.

## Resources and timing

Free RAM fell to 5.5 GB at the end of assembly, as in every run.
