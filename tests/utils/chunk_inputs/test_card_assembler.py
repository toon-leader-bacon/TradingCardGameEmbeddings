"""Tests for CardAssembler: the gathered batch, extra slots, mods, and
agreement with the chunked model's live path."""

from pathlib import Path

import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    Levels,
)
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.chunk_readers import QueryChunkReader
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.context_stages import NoContext
from src.encoder_model.embedding_head import LinearEmbeddingHead
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.encoder_model.fakes import HIDDEN
from tests.utils.chunk_inputs.chunk_input_fakes import GameFiles, two_games


def _tables(files: dict[GameId, GameFiles]) -> ChunkTables:
    return ChunkTables.build(
        {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
    )


def _generator() -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(0)


class TestAssemble:
    def test_rows_chunks_with_weights_and_registry_keys(self, tmp_path: Path) -> None:
        files = two_games(tmp_path)
        tables = _tables(files)
        chunks = tables.chunks_of(GameId.GUNDAM)
        rows = torch.arange(chunks.card_count)

        batch = CardAssembler(tables, extra_slots=0).assemble(
            GameId.GUNDAM, rows, (), _generator()
        )

        real = chunks.card_chunks != chunks.pad_row
        assert torch.equal(batch.weights, real.float())
        assert torch.equal(
            batch.vectors, chunks.table[chunks.card_chunks.long()].float()
        )
        assert torch.equal(
            batch.key_ids, chunks.chunk_key_ids[chunks.card_chunks.long()]
        )

    def test_extra_slots_are_empty(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path))
        rows = torch.tensor([1, 2])

        batch = CardAssembler(tables, extra_slots=4).assemble(
            GameId.MTG, rows, (), _generator()
        )

        assert batch.vectors.shape == (2, 3 + 4, HIDDEN)
        assert torch.equal(batch.weights[:, 3:], torch.zeros(2, 4))
        assert torch.equal(batch.vectors[:, 3:], torch.zeros(2, 4, HIDDEN))

    def test_mods_apply_in_order_with_the_game(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path))
        calls: list[tuple[str, GameId]] = []

        class _Halve:
            draws_randomly = False
            added_slots = 0

            def __init__(self, name: str) -> None:
                self.name = name

            def applied_to(self, batch, game, tables, generator):  # type: ignore[no-untyped-def]
                calls.append((self.name, game))
                return ChunkBatch(batch.vectors, batch.weights * 0.5, batch.key_ids)

        batch = CardAssembler(tables, 0).assemble(
            GameId.MTG, torch.tensor([1]), (_Halve("a"), _Halve("b")), _generator()
        )

        assert calls == [("a", GameId.MTG), ("b", GameId.MTG)]
        assert float(batch.weights.max()) == 0.25

    def test_rows_of_another_dtype_are_refused(self, tmp_path: Path) -> None:
        assembler = CardAssembler(_tables(two_games(tmp_path)), 0)
        with pytest.raises(ValueError, match="int64"):
            assembler.assemble(
                GameId.MTG, torch.tensor([1], dtype=torch.int32), (), _generator()
            )

    @pytest.mark.parametrize(
        "rows", [torch.tensor([[1]]), torch.tensor([1], device="meta")]
    )
    def test_rows_of_another_shape_or_device_are_refused(
        self, tmp_path: Path, rows: torch.Tensor
    ) -> None:
        assembler = CardAssembler(_tables(two_games(tmp_path)), 0)
        with pytest.raises(ValueError, match="int64"):
            assembler.assemble(GameId.MTG, rows, (), _generator())

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="needs a second device type"
    )
    def test_a_generator_on_another_device_is_refused(self, tmp_path: Path) -> None:
        assembler = CardAssembler(_tables(two_games(tmp_path)), 0)
        with pytest.raises(ValueError, match="generator"):
            assembler.assemble(
                GameId.MTG, torch.tensor([1]), (), torch.Generator(device="cuda")
            )

    def test_a_mod_chain_leaves_each_input_batch_unchanged(
        self, tmp_path: Path
    ) -> None:
        tables = _tables(two_games(tmp_path))
        seen: list[tuple[ChunkBatch, ChunkBatch]] = []

        class _Recorder:
            draws_randomly = False
            added_slots = 0

            def applied_to(self, batch, game, tables, generator):  # type: ignore[no-untyped-def]
                copy = ChunkBatch(
                    batch.vectors.clone(), batch.weights.clone(), batch.key_ids.clone()
                )
                seen.append((batch, copy))
                return ChunkBatch(
                    batch.vectors + 1.0, batch.weights * 0.5, batch.key_ids
                )

        CardAssembler(tables, 2).assemble(
            GameId.MTG, torch.tensor([1, 2]), (_Recorder(), _Recorder()), _generator()
        )

        for original, copy in seen:
            assert torch.equal(original.vectors, copy.vectors)
            assert torch.equal(original.weights, copy.weights)

    def test_negative_extra_slots_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="extra_slots"):
            CardAssembler(_tables(two_games(tmp_path)), -1)

    def test_extra_slots_is_what_it_was_built_with(self, tmp_path: Path) -> None:
        assert CardAssembler(_tables(two_games(tmp_path)), 3).extra_slots == 3

    def test_a_mod_cannot_make_the_unknown_row_real(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path))
        unknown = tables.chunks_of(GameId.MTG).unknown_row
        real = 1 if unknown != 1 else 2

        class _FillEverySlot:
            draws_randomly = False
            added_slots = 0

            def applied_to(self, batch, game, tables, generator):  # type: ignore[no-untyped-def]
                weights = torch.ones_like(batch.weights)
                return ChunkBatch(batch.vectors, weights, batch.key_ids)

        batch = CardAssembler(tables, 2).assemble(
            GameId.MTG, torch.tensor([unknown, real]), (_FillEverySlot(),), _generator()
        )

        assert torch.equal(batch.weights[0], torch.zeros(batch.weights.shape[1]))
        assert torch.equal(batch.weights[1], torch.ones(batch.weights.shape[1]))


class TestBaseDepth:
    def test_root_depth_gathers_each_cards_root_in_one_slot(
        self, tmp_path: Path
    ) -> None:
        tables = _tables(two_games(tmp_path, ChunkerKind.TREE))
        chunks = tables.chunks_of(GameId.MTG)
        rows = torch.tensor([1, 2])

        batch = CardAssembler(tables, extra_slots=2).assemble(
            GameId.MTG, rows, (), _generator(), depth=ROOT_DEPTH
        )

        roots = chunks.card_roots[rows].long()
        assert batch.vectors.shape == (2, 1 + 2, HIDDEN)
        assert torch.equal(batch.vectors[:, 0], chunks.table[roots].float())
        assert torch.equal(batch.weights, torch.tensor([[1.0, 0, 0], [1.0, 0, 0]]))
        assert torch.equal(
            batch.key_ids[:, 0], torch.full((2,), KeyRegistry.NO_KEY, dtype=torch.int32)
        )

    def test_the_unknown_row_has_no_root(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path, ChunkerKind.TREE))
        chunks = tables.chunks_of(GameId.MTG)

        batch = CardAssembler(tables, 0).assemble(
            GameId.MTG, torch.tensor([chunks.unknown_row]), (), _generator(),
            depth=ROOT_DEPTH,
        )  # fmt: skip

        assert torch.equal(batch.weights, torch.zeros(1, 1))

    def test_field_depth_is_the_default(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path, ChunkerKind.TREE))
        assembler = CardAssembler(tables, 0)
        rows = torch.tensor([1, 2])

        default = assembler.assemble(GameId.MTG, rows, (), _generator())
        fields = assembler.assemble(
            GameId.MTG, rows, (), _generator(), depth=FIELD_DEPTH
        )

        assert torch.equal(default.vectors, fields.vectors)

    def test_root_depth_without_roots_is_refused(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path))

        with pytest.raises(ValueError, match="no root"):
            CardAssembler(tables, 0).assemble(
                GameId.MTG, torch.tensor([1]), (), _generator(), depth=ROOT_DEPTH
            )

    def test_deeper_depths_wait_for_the_step_planner(self, tmp_path: Path) -> None:
        tables = _tables(two_games(tmp_path, ChunkerKind.TREE))

        with pytest.raises(ValueError, match="step planner"):
            CardAssembler(tables, 0).assemble(
                GameId.MTG, torch.tensor([1]), (), _generator(), depth=Levels(2)
            )


class TestResidentMatchesLive:
    @pytest.mark.parametrize("kind", list(ChunkerKind))
    def test_assembled_cards_embed_as_the_live_path_does(
        self, tmp_path: Path, kind: ChunkerKind
    ) -> None:
        files = two_games(tmp_path, kind)
        tables = _tables(files)
        torch.manual_seed(0)
        model = ChunkedCardModel(
            chunker_of(kind),
            frozen_encoder(),
            tables.registry,
            None,
            QueryChunkReader(HIDDEN, 2),
            LinearEmbeddingHead(2 * HIDDEN, 4),
            NoContext(4),
        )
        game_files = files[GameId.GUNDAM]
        snapshot = game_files.card_snapshot
        rows = [r for r in range(snapshot.card_count) if r != snapshot.unknown_index]
        cards = [game_files.binder.get_by_uuid(snapshot.card_uuids[r]) for r in rows]

        batch = CardAssembler(tables, extra_slots=2).assemble(
            GameId.GUNDAM, torch.tensor(rows), (), _generator()
        )

        groups = CardGroups.singletons(len(rows), torch.device("cpu"))
        live = model.embed(cards)  # type: ignore[arg-type]
        assert torch.allclose(model(batch, groups), live, atol=1e-5)

    @pytest.mark.parametrize("kind", [ChunkerKind.TREE, ChunkerKind.WHOLE_CARD])
    def test_root_depth_embeds_as_the_live_path_does(
        self, tmp_path: Path, kind: ChunkerKind
    ) -> None:
        files = two_games(tmp_path, kind)
        tables = _tables(files)
        torch.manual_seed(0)
        model = ChunkedCardModel(
            chunker_of(kind),
            frozen_encoder(),
            tables.registry,
            None,
            QueryChunkReader(HIDDEN, 2),
            LinearEmbeddingHead(2 * HIDDEN, 4),
            NoContext(4),
            canonical_depth=ROOT_DEPTH,
        )
        game_files = files[GameId.MTG]
        snapshot = game_files.card_snapshot
        rows = [r for r in range(snapshot.card_count) if r != snapshot.unknown_index]
        cards = [game_files.binder.get_by_uuid(snapshot.card_uuids[r]) for r in rows]

        batch = CardAssembler(tables, extra_slots=0).assemble(
            GameId.MTG, torch.tensor(rows), (), _generator(), depth=ROOT_DEPTH
        )

        groups = CardGroups.singletons(len(rows), torch.device("cpu"))
        live = model.embed(cards)  # type: ignore[arg-type]
        assert torch.allclose(model(batch, groups), live, atol=1e-5)
