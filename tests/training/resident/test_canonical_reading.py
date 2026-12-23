"""Tests for CanonicalCardReader: card rows read through the planner and
embedded equal the canonical rows' embeddings (base depths 1 and 0, a
part-filled last block, repeated rows), and its refusals."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)
from src.encoder_model.chunked.card_groups import CardGroups
from src.schema.game_id import GameId
from src.training.resident.canonical_reading import CanonicalCardReader
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.step_planning.forest_shapes import forest_shapes_of
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.resident_fakes import chunked_model
from tests.utils.chunk_inputs.chunk_input_fakes import canonical_batch, two_games


def _reader(
    root: Path, kind: ChunkerKind, depth: FrontierDepth, embed_rows: int = 2
) -> CanonicalCardReader:
    snapshots = {g: f.chunk_snapshot for g, f in two_games(root, kind).items()}
    tables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
    return CanonicalCardReader(tables, snapshots, depth, embed_rows)


class TestEmbedded:
    @pytest.mark.parametrize(
        "kind, depth",
        [(ChunkerKind.FIELD, FIELD_DEPTH), (ChunkerKind.TREE, ROOT_DEPTH)],
    )
    @pytest.mark.parametrize("game", [GameId.MTG, GameId.GUNDAM])
    def test_rows_embed_as_their_canonical_cards(
        self, tmp_path: Path, kind: ChunkerKind, depth: FrontierDepth, game: GameId
    ) -> None:
        reader = _reader(tmp_path, kind, depth)
        model = chunked_model(reader.tables).eval()
        # Five rows in blocks of 2 (the last part-filled); a repeat within
        # one block and across blocks
        rows = np.array([1, 1, 2, 3, 1], dtype=np.int64)

        with torch.no_grad():
            embedded = reader.embedded(model, game, rows)
            snapshot = two_games(tmp_path, kind)[game].chunk_snapshot
            batch = canonical_batch(
                reader.tables, snapshot, torch.from_numpy(rows), depth
            )
            expected = model(batch, CardGroups.singletons(len(rows), CPU)).float()

        assert embedded.shape == expected.shape
        torch.testing.assert_close(embedded, expected, rtol=1e-5, atol=1e-6)

    def test_each_block_is_one_model_call_of_the_bays_rows(
        self, tmp_path: Path
    ) -> None:
        reader = _reader(tmp_path, ChunkerKind.FIELD, FIELD_DEPTH, embed_rows=2)
        model = chunked_model(reader.tables)
        seen: list[int] = []
        model.register_forward_hook(lambda _m, _a, out: seen.append(out.shape[0]))

        with torch.no_grad():
            reader.embedded(model, GameId.MTG, np.arange(1, 6, dtype=np.int64))

        assert seen == [2, 2, 2]

    def test_the_bay_holds_embed_rows_of_the_widest_card(self, tmp_path: Path) -> None:
        reader = _reader(tmp_path, ChunkerKind.FIELD, FIELD_DEPTH)

        shapes = forest_shapes_of(
            {g: f.chunk_snapshot for g, f in two_games(tmp_path).items()},
            reader.tables,
            (FIELD_DEPTH,),
        )
        widest = int(shapes.card_pointers[FIELD_DEPTH].lengths.max())
        limits = reader.limits
        assert limits.max_slots == limits.max_cards * widest


class TestRefusals:
    def test_no_row_is_refused(self, tmp_path: Path) -> None:
        reader = _reader(tmp_path, ChunkerKind.FIELD, FIELD_DEPTH)

        with pytest.raises(ValueError, match="no mtg row"):
            reader.embedded(
                chunked_model(reader.tables), GameId.MTG, np.zeros(0, np.int64)
            )

    def test_embed_rows_below_one_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="embed_rows"):
            _reader(tmp_path, ChunkerKind.FIELD, FIELD_DEPTH, embed_rows=0)
