# Packed slots and the chunk budget (draft, 2026-12-18; steps 1 and 2a built 2026-12-23)

Depends on the chunk forest and the three mod stages (built; host forms in `step_planner.md`) and
`step_planner.md` (the host planner; built after its build steps
1-3). This
plan replaces the padded `[B, W]` layout with one packed list of slots
per step, so cards trade slots against a step-wide budget `P_max`.

## Goal

A step's VRAM is set by `P_max`, the chunk slots every card of the
step shares; it is the one batch-size knob. `B_max`, the card count, is
a capacity sized for the card-side cost (mostly the context stage), not
a training knob. A narrow card leaves its unused slots to a wide one;
there is no per-card width limit. The planner spends the slots in three
passes: whole examples up to a reserve, `ExpandFields` expansions into
the reserve (and any other room the first pass left), then more whole
examples into whatever is left. The GPU
copies, gathers, applies vector edits to slots the host chose, and runs
the model. A probe step at assembly measures the peak VRAM of a full
step.

## Current contracts this builds on (cited)

- `src/encoder_model/chunked/` (README): `ChunkBatch(vectors float32
  [B, C, d], weights float32 [B, C], key_ids int32 [B, C])`, checked from
  metadata; the `ChunkReader` Strategy (`MeanChunkReader`,
  `QueryChunkReader(input_dim, num_queries)`, PMA-K with `log(weight)`
  added to the scores; every reader ignores order, excludes weight-0
  chunks and gives zeros for a card with no weight); `KeyNormalization`
  (per vector, by key id); `CardGroups(group_ids [B], copies [B])`; the
  `ContextStage` on `[B, D]`; `ChunkedCardModel.forward(batch, groups)`
  and `embed(cards)` (the isolated view).
- `src/utils/chunk_mods/` (README): `RateSelectionSpec`, `CountSelectionSpec`,
  `KeyGroupSelection` / `DeckKeyGroupsSpec`, `FixedKeysSpec`;
  `KeyMeanBlend`, `KeyScaledNoise` (the edits whose device forms stay
  as `VectorEdit`s).
- `ModStage` (`SIZE_CHANGING`, `POINTER`, `VECTOR`, built,
  `src/utils/step_planning/README.md`) and `StagedChain` (built,
  `src/utils/chunk_mods/README.md`); `SizeMod`, `PointerMod`,
  `VectorMod`, run-wide chunk ids and the chain table (`step_planner.md`).
- `src/utils/step_planning/README.md` and `src/training/resident/README.md`
  (built from `step_planner.md` and this plan's steps 1 and 2a):
  `StepLimits(max_cards, max_slots)`; `StepPlanner(shapes, chains,
  limits, policy).plan(candidates, seeds, into) -> StepFill`; the packed
  `StepBuffers` and `DeviceStep`; `planning_parts_of(dojos, run_tables,
  limits, policy)`; the one path (every dojo, round scoring and the
  final check planned).

## Built: the packed batch and step buffers (2026-12-23)

Build step 1 is built (READMEs of `src/encoder_model/chunked/`,
`src/utils/step_planning/`, `src/utils/chunk_mods/`):
`ChunkBatch(vectors [P, d], weights [P], key_ids [P], card_offsets
[B + 1])` with `slot_cards` and `segment_offsets` derived by the
constructor (no separate `of`); per-card reductions by
`torch.segment_reduce` over `segment_offsets` (`summed_by_card`,
`reduced_by_segment`). Not `index_add` / `scatter_add`: their atomic
adds differ run to run on the GPU, which broke the threaded-vs-inline
bit-identity test; on the RX 6800 at P = 65,536, d = 768,
`segment_reduce` repeated 20/20 bit for bit, gradients too, at 0.46 ms
against `index_add`'s 1.14 ms. A packed reader (the chunk self-attention
one included) should reduce the same way;
packed readers, `VectorEdit`s on `selected: bool [P]`, `embed` packing
with no padding; `StepBuffers` and `DeviceStep` with `chunk_ids`,
`weights` `[P_max]`, `card_offsets [B_max + 1]`, `vector_selections [V,
P_max]`. Every step has `P = P_max` and `B = B_max`.

## Built: the budget (2026-12-23)

Build step 2a is built (READMEs of `src/utils/step_planning/`,
`src/training/resident/`): `StepLimits(max_cards, max_slots)` with no
`W_max` and no width clamp; `SlotDemand`, `Admission`, the
`SlotBudgetPolicy` Strategy and `ReservedExpansion(reserve)`
(`slot_budget.py`); the planner prices every peeked card (base pointers
and every size mod's decisions), admits, then writes only the admitted
prefix; `StepPlanner.examples_to_peek` (the peek cap, over the run's
narrowest base-depth card rather than per chain), `widest_card`,
`example_slots`; `StepFill` counts `examples_topped_up`, `slots_left`,
`expansions_refused`; assembly's check (`min_examples x
max_rows_per_example` rows against `B_max`, and at the dojo's chains'
widest card against `example_slots`); config `run.slot_budget` (P_max)
and `run.expansion_reserve` (parsed into `run.slot_policy`), replacing
`run.extra_slots`. Round scoring and the final check keep `B_max =
embed_rows` and `P_max = embed_rows x` the widest card, so their rows
bind first.

## Still to build: VRAM probe and slot use in the log window

### Measuring VRAM: the probe step

`P_max` and `B_max` are config values. Starting `P_max` from the
measured forest (`experiments/2026-12-19_chunk_forest_shape`, B = 1,024 × the largest
mean width over games, rounded up to a power of two): 16,384 at base
depth 1 (Digimon, mean 14.3) and 32,768 at full expansion (Pokemon, mean
16.5; the measured need is about 16,900, so the rounding roughly
doubles it). At assembly, after the
StageManager has placed its first window and the fixed bytes are
declared, the trainer runs one probe step at full shapes: every slot
and card real, the run's largest context-stage groups, forward,
backward and optimizer step, on throwaway rows. The model's parameters
and the optimizer's state are snapshotted before the probe and restored
after it, and the probe draws from its own device generator, so the
run's weights and random streams are the same as without it. It records the peak device memory
(`torch.cuda.max_memory_allocated`) and logs it beside the device's
total and the StageManager's resident bytes. The run is refused when
the peak plus the largest window the StageManager may stage passes the
device's memory, so a `P_max` set too high fails at assembly, not in
round 3. The probe's peak is also recorded with the run's hardware
utilization numbers.

### Slot use in the log window

`StepFill`'s counters (slots used, `slots_left`, `examples_topped_up`,
`expansions_refused`) are host values the training thread already
holds. Each log window reports, per dojo, the mean share of `P_max`
used and of `B_max` used, and the window's refused expansions and
topped-up examples, so a tight `P_max` or a badly set reserve shows.

## Build order

1. **2b: probe and slot use.** The probe step at assembly; the
   `StepFill` counters in the log window.

## Open

- The chunk self-attention reader (its own plan) must work on packed
  slots: variable-length attention over `card_offsets`, or a bucketed
  unpack inside the reader; a `[P, P]` block mask is too large at the
  expected `P`. Its cost grows with each card's width squared, so that
  plan may bring back a per-card width cap as its own rule.
- The default `expansion_reserve`, once depth experiments show how much
  expansion helps.
- If profiling shows the host stage 2 too slow, see `step_planner.md`,
  "Open".
