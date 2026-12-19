# TODO (metrics)

## 17lands (from the archived chunk-scan and slice plans, 2026-12-18)

Every family scans typed, numpy-backed chunks and writes the partition
layout (`seventeenlands/README.md`, "Partitions and slices").

- [ ] **draft_data PremierDraft parity.** TMT.TradDraft matches the old row
  implementation exactly; PremierDraft is unchecked. Run KTK.PremierDraft
  against a row reference from a `git archive 25218b8 src scripts` export
  in a scratch dir (`--output-root` for both) and compare the two trees.
  The first attempt ran out of memory next to a full game_data run: run
  it alone, and lower the draft block size if 64 MB chunks are too large.
- [ ] **Narrow the chunk metric classes.** `run_metrics.py`'s
  `ChunkMetricClass.__call__` and `DeckBoxChunkMetricClass.__call__`
  return `Metric[Any]`. Narrow them to the family's chunk type (a Protocol
  per family, or a generic), so a draft chunk metric registered in
  game_data fails type-checking.
- [ ] **Empty-output schema.** Check that every count table writes the
  full schema for a CSV with no rows (`GameCardAverageMetric` does); unify
  any that still write a column-less file.
- [ ] **draft_data outputs are missing on C:.** `data/metrics/seventeenlands/`
  holds only game_data and replay_data (seen 2026-12-18; the full draft
  run was 70 CSVs, 3 h 20 min on 2026-10-09). Rerun
  `--source seventeenlands_draft_data` before any draft dojo trains.

- **`isotropic_summary` segfaulted once (2026-10-08 regen).** It exited
  with rc 139 and no Python traceback on day 2 of the 2013 summary
  archive, about 11 min in. An identical re-run under `python -X
  faulthandler` passed (56 min, memory flat at about 215 MB), so the cause
  is unknown and may be flaky. If it recurs, the faulthandler output will
  show the native frame. Logs: `logs/regen_2026-10-08/25_*` and `25b_*`.

- **MtG set labels**, the "hard" label set for intrinsic evaluation
  (the cross-game rarity tier, `cross_game/`, is the "medium" one; game
  labels, the "easy" one, need no metric). Not started.

- [ ] **FaB deck box keys cards by name.** A name printed in several pitches
  maps to one arbitrary printing, so FaB inclusion rates are per name.
- [ ] **StS2 rest-site choice metric** (BRAINSTORM #26). The other
  per-floor picks (card reward, shop purchase, removal, upgrade) are
  built; see `sts2_runs/README.md`, "Per-floor metrics". Those four have
  dojos and catalog keys but no full scan yet; refresh the StS2 binder
  for newer cards first.
- [ ] **FaB pitch-curve shape** (E1 leftover, low priority). Blocked on a
  cell that maps a deck to a distribution, plus a hero-and-gear sub-deck.
- [ ] **Isotropic resignation metrics** (low priority).
