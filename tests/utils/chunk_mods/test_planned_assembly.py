"""Tests for the device stage: PlannedAssembler over planned bays (the
canonical cards as gathered from X, each entry under its mask), and the
planned canonical cards embedding as the chunked model's live path."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.encoder_model.chunked.chunk_readers import QueryChunkReader
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import NoContext
from src.encoder_model.embedding_head import LinearEmbeddingHead
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_edits import DimEdit
from src.utils.chunk_mods.device_step import DeviceStep
from src.utils.chunk_mods.planned_assembly import (
    PlannedAssembler,
    PlannedBatch,
    _padded_group_ids,
)
from src.utils.chunk_mods.selection_forms import RateSelection
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN, StagedChain
from src.utils.chunk_mods.vector_mods import VectorMod, VectorModTable
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import forest_shapes_of
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.slot_budget import ReservedExpansion
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.encoder_model.fakes import HIDDEN
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GUNDAM_CARDS,
    canonical_batch,
    game_files,
    two_games,
)
from tests.utils.chunk_mods.tree_run_fakes import NESTED_CARDS, TreeRun

_LIMITS = StepLimits(8, 64)


@pytest.fixture
def run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, ChunkerKind.FIELD)


def _planned_bay(
    run: TreeRun, chain: StagedChain, game: GameId = GameId.MTG
) -> tuple[StepBuffers, VectorModTable, int]:
    """game's cards planned under chain: the bay, the table, the cards."""
    chains, table = planned_chains_of((chain,))
    planner = StepPlanner(run.shapes, chains, _LIMITS, ReservedExpansion(0.0))
    bay = StepBuffers.allocate(_LIMITS, 1, pinned=False, vector_mods=len(table))
    rows = np.arange(run.tables.chunks_of(game).card_count)
    cursor = FixedCardsCursor(game, rows, 0)
    fill = planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(0), bay)
    return bay, table, fill.cards


class TestPlannedAssembler:
    def test_the_canonical_batch_is_gathered_from_x(self, run: TreeRun) -> None:
        bay, table, cards = _planned_bay(run, EMPTY_CHAIN)
        rows = torch.arange(cards)

        planned = PlannedAssembler(run.tables, table).assembled(
            DeviceStep.copied_from(bay, CPU), torch.Generator()
        )
        batch = canonical_batch(
            run.tables, run.chunk_snapshots[GameId.MTG], rows, FIELD_DEPTH
        )

        slots = batch.slot_count
        assert planned.batch.vectors.shape == (64, batch.width)
        assert planned.batch.card_count == 8
        assert torch.equal(planned.batch.card_offsets[: cards + 1], batch.card_offsets)
        assert torch.equal(planned.batch.weights[:slots], batch.weights)
        assert torch.equal(planned.batch.vectors[:slots], batch.vectors)
        assert torch.equal(planned.batch.key_ids[:slots], batch.key_ids)
        assert not planned.batch.weights[slots:].any()
        assert (planned.batch.slot_cards[slots:] == 8).all()

    def test_padding_rows_are_their_own_groups(self, run: TreeRun) -> None:
        bay, table, cards = _planned_bay(run, EMPTY_CHAIN)

        groups = (
            PlannedAssembler(run.tables, table)
            .assembled(DeviceStep.copied_from(bay, CPU), torch.Generator())
            .groups
        )

        assert groups.group_ids.tolist() == list(range(8))
        assert groups.copies.tolist() == [1.0] * 8

    def test_each_entry_is_edited_under_its_mask(self, run: TreeRun) -> None:
        dim = VectorMod(RateSelection(0.5), DimEdit(0.5, 0.5))
        bay, table, _ = _planned_bay(run, StagedChain(vector_mods=(dim,)))
        plain_bay, plain_table, _ = _planned_bay(run, EMPTY_CHAIN)

        dimmed = PlannedAssembler(run.tables, table).assembled(
            DeviceStep.copied_from(bay, CPU), torch.Generator()
        )
        plain = PlannedAssembler(run.tables, plain_table).assembled(
            DeviceStep.copied_from(plain_bay, CPU), torch.Generator()
        )

        mask = bay.vector_selections[0]
        assert mask.any() and (~mask & (bay.weights > 0)).any()
        assert torch.equal(dimmed.batch.weights[mask], plain.batch.weights[mask] / 2)
        assert torch.equal(dimmed.batch.weights[~mask], plain.batch.weights[~mask])

    def test_the_batch_shares_no_storage_with_the_bay(self, run: TreeRun) -> None:
        bay, table, _ = _planned_bay(run, EMPTY_CHAIN)
        planned = PlannedAssembler(run.tables, table).assembled(
            DeviceStep.copied_from(bay, CPU), torch.Generator()
        )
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
            PlannedAssembler(run.tables, table).assembled(
                DeviceStep.copied_from(bay, CPU), torch.Generator()
            )

    def test_padded_group_ids_follow_the_real_ones(self) -> None:
        ids = torch.tensor([0, 0, 1, -1, -1], dtype=torch.int32)

        padded = _padded_group_ids(ids)

        assert padded.tolist() == [0, 0, 1, 2, 3]
        assert padded.dtype == torch.int32
        assert _padded_group_ids(torch.full((2,), -1, dtype=torch.int32)).tolist() == [
            0,
            1,
        ]
        assert _padded_group_ids(torch.tensor([2, 0], dtype=torch.int32)).tolist() == [
            2,
            0,
        ]


def _planned_cards(
    tables: ChunkTables,
    files: dict,
    game: GameId,
    rows: list[int],
    depth: FrontierDepth,
) -> PlannedBatch:
    """rows' canonical cards at base depth, planned and assembled: the
    planner's path for a reader."""
    snapshots = {g: f.chunk_snapshot for g, f in files.items()}
    shapes = forest_shapes_of(snapshots, tables, {depth})
    limits = StepLimits(len(rows), len(rows) * shapes.widest_card(depth))
    planner = StepPlanner(
        shapes, (PlannedChain(depth),), limits, ReservedExpansion(0.0)
    )
    bay = StepBuffers.allocate(limits, 1, pinned=False)
    cursor = FixedCardsCursor(game, np.array(rows), 0)
    planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(0), bay)
    return PlannedAssembler(tables, VectorModTable()).assembled(
        DeviceStep.copied_from(bay, CPU), torch.Generator()
    )


def _model(
    kind: ChunkerKind, tables: ChunkTables, depth: FrontierDepth
) -> ChunkedCardModel:
    torch.manual_seed(0)
    return ChunkedCardModel(
        chunker_of(kind),
        frozen_encoder(),
        tables.registry,
        None,
        QueryChunkReader(HIDDEN, 2),
        LinearEmbeddingHead(2 * HIDDEN, 4),
        NoContext(4),
        canonical_depth=depth,
    )


class TestResidentMatchesLive:
    @pytest.mark.parametrize(
        "kind, depth",
        [(kind, FIELD_DEPTH) for kind in ChunkerKind]
        + [(ChunkerKind.TREE, ROOT_DEPTH), (ChunkerKind.WHOLE_CARD, ROOT_DEPTH)],
    )
    def test_planned_cards_embed_as_the_live_path_does(
        self, tmp_path: Path, kind: ChunkerKind, depth: FrontierDepth
    ) -> None:
        files = two_games(tmp_path, kind)
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )
        model = _model(kind, tables, depth)
        game_files = files[GameId.GUNDAM]
        snapshot = game_files.card_snapshot
        rows = [r for r in range(snapshot.card_count) if r != snapshot.unknown_index]
        cards = [game_files.binder.get_by_uuid(snapshot.card_uuids[r]) for r in rows]

        planned = _planned_cards(tables, files, GameId.GUNDAM, rows, depth)

        live = model.embed(cards)  # type: ignore[arg-type]
        embedded = model(planned.batch, planned.groups)[: len(rows)]
        assert torch.allclose(embedded, live, atol=1e-5)

    @pytest.mark.parametrize("depth", [Levels(2), Levels(3), AllLeaves()])
    def test_nested_cards_embed_as_the_live_path_does_at_deeper_depths(
        self, tmp_path: Path, depth: FrontierDepth
    ) -> None:
        # Pika's attacks open item by item, then into each attack's fields
        kind = ChunkerKind.TREE
        files = {
            GameId.GUNDAM: game_files(tmp_path, GameId.GUNDAM, GUNDAM_CARDS, kind),
            GameId.POKEMON: game_files(tmp_path, GameId.POKEMON, NESTED_CARDS, kind),
        }
        tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )
        model = _model(kind, tables, depth)
        game_files_ = files[GameId.POKEMON]
        snapshot = game_files_.card_snapshot
        rows = [r for r in range(snapshot.card_count) if r != snapshot.unknown_index]
        cards = [game_files_.binder.get_by_uuid(snapshot.card_uuids[r]) for r in rows]

        planned = _planned_cards(tables, files, GameId.POKEMON, rows, depth)

        # Deeper than the fields: more slots than at depth 1
        assert int(planned.batch.weights.sum()) > 2 + 3
        live = model.embed(cards)  # type: ignore[arg-type]
        embedded = model(planned.batch, planned.groups)[: len(rows)]
        assert torch.allclose(embedded, live, atol=1e-5)
