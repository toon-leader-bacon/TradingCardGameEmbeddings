# utils

General-purpose helpers ported from the author's other libraries. Treat
this directory like a vendored external library: its modules import
nothing from the rest of `src/` and know nothing about cards, dojos or
training, so any container may use them. The exceptions are the three
chunk packages below, layered one way: `chunk_inputs/` <-
`step_planning/` <- `chunk_mods/` (a package never imports one to its
right; `tests/utils/test_layering.py`). They import `data_refinement`,
`encoder_model` and `schema`, which must never import them.

- [drop_table.py](drop_table.py): `DropTable[T]`, a weighted random choice
  over outcomes, ported from nocabLib's `NocabRNG/DropTable.cs`. Tables
  are immutable, their weights are validated (finite, >= 0, positive
  total), and the random source is passed to `pull(rng)` so one table can
  be shared. An entry's outcome may be another `DropTable`, which `pull`
  rolls on in turn. `filtered(keep)` returns a new table holding only the
  outcomes `keep` accepts (emptied sub-tables drop out; `None` if nothing
  pullable survives), so relative odds hold over what remains. Used by
  `src/dojos/mods/card_field_mods.py`'s `WeightedFieldMaskMod`. `mapped(convert)` returns a table of the same shape and weights with
  every outcome converted.
- [directory_swap.py](directory_swap.py): `replace_directory(directory,
  write)` has `write` fill a staging directory beside `directory`, then
  swaps it in, so a crash mid-write never leaves a half-written directory
  under the final name (a failed write keeps the old directory). The
  staging directory is the name plus `STAGING_SUFFIX` (`.tmp`). Used by
  the checkpointers and the resident dojos' `TableStore`.
- [chunk_inputs/](chunk_inputs/README.md): the chunked model's inputs (a
  run's X per game on the device, the key tree, key statistics
  fitting). Shared by the resident dojos and the trainer, so it sits
  below both.
- [step_planning/](step_planning/README.md): the step planner's host
  side (`plans/step_planner.md`, being built): the run's forest shape
  tables in run-wide ids, the planner, mod stages and the host-form
  protocols it runs.
- [chunk_mods/](chunk_mods/README.md): the chunk mods (config specs,
  device mods, staged chains, shared suites, the per-game deck mask
  tables), the card assembler that applies them, and the mods' host
  forms for the planner.
