# utils

General-purpose helpers ported from the author's other libraries. Treat
this directory like a vendored external library: its modules import
nothing from the rest of `src/` and know nothing about cards, dojos or
training, so any container may use them. The one exception is the
`chunk_inputs/` package below.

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
  run's X per game on the device, the card assembler, chunk mods, key
  statistics fitting, the per-game deck mask tables). Shared by the
  resident dojos and the trainer, so it sits below both. Unlike the rest
  of `src/utils/`, it imports `data_refinement`, `encoder_model` and
  `schema`; those three must never import it.
- [step_planning/](step_planning/README.md): the step planner's host
  side (`plans/step_planner.md`, being built): the run's forest shape
  tables in run-wide ids. Imports `chunk_inputs` and what it imports.
