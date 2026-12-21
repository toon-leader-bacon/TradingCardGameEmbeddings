"""Tests for the device stage: PlannedAssembler over planned bays, and the
vector edits' device forms (VectorEdit.edited_where)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_mods.card_assembler import CardAssembler
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_edits import (
    DimEdit,
    KeyScaledNoise,
    KeyScaledNoiseSpec,
    SelectedEdit,
)
from src.utils.chunk_mods.chunk_selections import RateSelection
from src.utils.chunk_mods.planned_assembly import PlannedAssembler, _padded_group_ids
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN, StagedChain
from src.utils.chunk_mods.vector_mod_table import VectorModTable
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import StepPlanner
from tests.utils.chunk_mods.tree_run_fakes import TreeRun

_LIMITS = StepLimits.padded(8, 8)


@pytest.fixture
def run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, ChunkerKind.FIELD)


def _planned_bay(
    run: TreeRun, chain: StagedChain, game: GameId = GameId.MTG
) -> tuple[StepBuffers, VectorModTable, int]:
    """game's cards planned under chain: the bay, the table, the cards."""
    chains, table = planned_chains_of((chain,), run.tables)
    planner = StepPlanner(run.shapes, chains, _LIMITS)
    bay = StepBuffers.allocate(_LIMITS, 1, pinned=False, vector_mods=len(table))
    rows = np.arange(run.tables.chunks_of(game).card_count)
    cursor = FixedCardsCursor(game, rows, 0)
    fill = planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(0), bay)
    return bay, table, fill.cards


class TestPlannedAssembler:
    def test_the_canonical_batch_is_the_assembled_one(self, run: TreeRun) -> None:
        bay, table, cards = _planned_bay(run, EMPTY_CHAIN)
        rows = torch.arange(cards)

        planned = PlannedAssembler(run.tables, table).assembled(bay, torch.Generator())
        batch = CardAssembler(run.tables, 0).assemble(
            GameId.MTG, rows, (), torch.Generator()
        )

        width = batch.weights.shape[1]
        assert planned.batch.vectors.shape == (8, 8, batch.vectors.shape[2])
        assert torch.equal(planned.batch.weights[:cards, :width], batch.weights)
        assert torch.equal(planned.batch.vectors[:cards, :width], batch.vectors)
        real = batch.weights > 0
        assert torch.equal(
            planned.batch.key_ids[:cards, :width][real], batch.key_ids[real]
        )
        assert not planned.batch.weights[cards:].any()

    def test_padding_rows_are_their_own_groups(self, run: TreeRun) -> None:
        bay, table, cards = _planned_bay(run, EMPTY_CHAIN)

        groups = (
            PlannedAssembler(run.tables, table).assembled(bay, torch.Generator()).groups
        )

        assert groups.group_ids.tolist() == list(range(8))
        assert groups.copies.tolist() == [1.0] * 8

    def test_each_entry_is_edited_under_its_mask(self, run: TreeRun) -> None:
        dim = SelectedEdit(RateSelection(0.5), DimEdit(0.5, 0.5))
        bay, table, _ = _planned_bay(run, StagedChain(vector_mods=(dim,)))
        plain_bay, plain_table, _ = _planned_bay(run, EMPTY_CHAIN)

        dimmed = PlannedAssembler(run.tables, table).assembled(bay, torch.Generator())
        plain = PlannedAssembler(run.tables, plain_table).assembled(
            plain_bay, torch.Generator()
        )

        mask = bay.vector_selections[0]
        assert mask.any() and (~mask & (bay.weights > 0)).any()
        assert torch.equal(dimmed.batch.weights[mask], plain.batch.weights[mask] / 2)
        assert torch.equal(dimmed.batch.weights[~mask], plain.batch.weights[~mask])

    def test_the_batch_shares_no_storage_with_the_bay(self, run: TreeRun) -> None:
        bay, table, _ = _planned_bay(run, EMPTY_CHAIN)
        planned = PlannedAssembler(run.tables, table).assembled(bay, torch.Generator())
        weights = planned.batch.weights.clone()
        copies = planned.groups.copies.clone()

        bay.weights.fill_(0.5)
        bay.copies.fill_(3.0)

        assert torch.equal(planned.batch.weights, weights)
        assert torch.equal(planned.groups.copies, copies)

    def test_a_bay_of_another_table_is_refused(self, run: TreeRun) -> None:
        bay, _, _ = _planned_bay(run, EMPTY_CHAIN)
        table = VectorModTable((DimEdit(),))

        with pytest.raises(ValueError, match="vector mod entries"):
            PlannedAssembler(run.tables, table).assembled(bay, torch.Generator())

    def test_padded_group_ids_follow_the_real_ones(self) -> None:
        ids = np.array([0, 0, 1, -1, -1], dtype=np.int32)

        assert _padded_group_ids(ids).tolist() == [0, 0, 1, 2, 3]
        assert _padded_group_ids(np.full(2, -1, np.int32)).tolist() == [0, 1]


class TestVectorEdits:
    @pytest.mark.parametrize("kind", ["dim", "noise"])
    def test_the_device_form_is_the_chunk_edit(self, run: TreeRun, kind: str) -> None:
        edit: DimEdit | KeyScaledNoise = (
            DimEdit() if kind == "dim" else KeyScaledNoiseSpec().built(run.context)
        )
        batch = CardAssembler(run.tables, 0).assemble(
            GameId.MTG, torch.arange(3), (), torch.Generator()
        )
        chosen = batch.weights > 0

        where = edit.edited_where(batch, chosen, torch.Generator().manual_seed(1))
        old = edit.edited(
            batch, chosen, GameId.MTG, run.tables, torch.Generator().manual_seed(1)
        )

        assert torch.equal(where.vectors, old.vectors)
        assert torch.equal(where.weights, old.weights)

    def test_a_vector_mod_without_a_device_form_is_refused(self, run: TreeRun) -> None:
        class _HostOnly:
            stage = DimEdit().stage
            draws_randomly = False

            def edited(self, *args: object) -> ChunkBatch:
                raise AssertionError

        mod = SelectedEdit(RateSelection(0.5), _HostOnly())  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="no device vector form"):
            planned_chains_of((StagedChain(vector_mods=(mod,)),), run.tables)
