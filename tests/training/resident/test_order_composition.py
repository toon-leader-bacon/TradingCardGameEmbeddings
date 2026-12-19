"""Tests for OrderComposer: assembly per segment, the run-wide chunk
width, groups across segments and orders, and the layout."""

from pathlib import Path

import pytest
import torch

from src.dojos.resident.orders import (
    CardOrder,
    CardSegment,
    Groups,
    Singletons,
    absent_segment,
)
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.schema.game_id import GameId
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.mod_stage import ModStage
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN, staged_chain_of
from src.training.resident.order_composition import (
    DojoOrder,
    OrderComposer,
    OrderSlice,
    embedded_segment,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.resident_fakes import chunked_model
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

EXTRA_SLOTS = 2


@pytest.fixture
def tables(tmp_path: Path) -> ChunkTables:
    files = two_games(tmp_path)
    return ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()}, frozen_encoder(), CPU
    )


def _generator() -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(0)


class _Doubled:
    """A fixed mod: every chunk vector doubled (records its calls)."""

    draws_randomly = False
    added_slots = 0
    stage = ModStage.VECTOR

    def __init__(self) -> None:
        self.games: list[GameId] = []

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        self.games.append(game)
        return ChunkBatch(batch.vectors * 2, batch.weights, batch.key_ids)


def _max_chunks(tables: ChunkTables) -> int:
    return max(int(c.card_chunks.shape[1]) for c in tables.games.values())


class TestComposed:
    def test_layout_width_and_groups(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, EXTRA_SLOTS))
        mtg = CardSegment(
            GameId.MTG, torch.tensor([0, 1, 2, 3, 4]), EMPTY_CHAIN, Groups((2, 3))
        )
        gundam = CardSegment(
            GameId.GUNDAM, torch.tensor([0, 1]), EMPTY_CHAIN, Singletons()
        )
        first = CardOrder((mtg, gundam), examples=2, task=None)
        padding = absent_segment(tables.chunks_of(GameId.MTG), 3)
        second = CardOrder((padding,), examples=0, task=None)

        step = composer.composed(
            [DojoOrder("a", first), DojoOrder("b", second)], _generator()
        )

        width = _max_chunks(tables) + EXTRA_SLOTS
        assert composer.chunk_width == width
        assert step.batch.vectors.shape[:2] == (10, width)
        assert step.layout == (OrderSlice("a", 0, 7), OrderSlice("b", 7, 10))
        assert step.groups.group_ids.tolist() == [0, 0, 1, 1, 1, 2, 3, 4, 5, 6]
        assert torch.equal(step.groups.copies, torch.ones(10))

    def test_segments_match_their_own_assembly(self, tables: ChunkTables) -> None:
        assembler = CardAssembler(tables, EXTRA_SLOTS)
        composer = OrderComposer(assembler)
        rows = torch.tensor([0, 2])
        order = CardOrder(
            (CardSegment(GameId.GUNDAM, rows, EMPTY_CHAIN, Singletons()),), 2, None
        )

        step = composer.composed([DojoOrder("a", order)], _generator())

        alone = assembler.assemble(GameId.GUNDAM, rows, (), _generator())
        slots = alone.vectors.shape[1]
        assert torch.equal(step.batch.vectors[:, :slots], alone.vectors)
        assert torch.equal(step.batch.weights[:, :slots], alone.weights)
        # The widened slots are empty
        assert not step.batch.weights[:, slots:].any()
        assert not step.batch.vectors[:, slots:].any()
        assert (step.batch.key_ids[:, slots:] == KeyRegistry.NO_KEY).all()

    def test_each_segment_runs_its_own_chain(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        mod = _Doubled()
        rows = torch.tensor([1])
        modded = CardSegment(GameId.MTG, rows, staged_chain_of((mod,)), Singletons())
        plain = CardSegment(GameId.MTG, rows, EMPTY_CHAIN, Singletons())
        order = CardOrder((modded, plain), 1, None)

        step = composer.composed([DojoOrder("a", order)], _generator())

        assert mod.games == [GameId.MTG]
        assert torch.equal(step.batch.vectors[0], step.batch.vectors[1] * 2)

    def test_copies_are_kept(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        copies = torch.tensor([3.0, 1.0])
        segment = CardSegment(
            GameId.MTG, torch.tensor([0, 1]), EMPTY_CHAIN, Groups((2,)), copies
        )

        step = composer.composed(
            [DojoOrder("a", CardOrder((segment,), 1, None))], _generator()
        )

        assert torch.equal(step.groups.copies, copies)
        assert step.groups.group_ids.dtype == torch.int32

    def test_needs_an_order(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        with pytest.raises(ValueError, match="at least one order"):
            composer.composed([], _generator())


class TestBatchOf:
    def test_is_composed_without_the_layout(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        segments = (
            CardSegment(
                GameId.MTG, torch.tensor([1, 2, 3]), EMPTY_CHAIN, Groups((2, 1))
            ),
            CardSegment(GameId.GUNDAM, torch.tensor([1, 2]), EMPTY_CHAIN, Singletons()),
        )
        order = CardOrder(segments=segments, examples=1, task=None)

        composed = composer.composed([DojoOrder("d", order)], _generator())
        batch, groups = composer.batch_of(segments, _generator())

        assert torch.equal(batch.vectors, composed.batch.vectors)
        assert torch.equal(batch.key_ids, composed.batch.key_ids)
        assert torch.equal(groups.group_ids, composed.groups.group_ids)

    def test_no_segment_is_refused(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        with pytest.raises(ValueError, match="at least one segment"):
            composer.batch_of([], _generator())


class TestEmbeddedSegment:
    def test_blocks_keep_the_row_order(self, tables: ChunkTables) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        model = chunked_model(tables).eval()
        rows = torch.tensor([5, 1, 3, 2, 4])

        def embedded(order: torch.Tensor, embed_rows: int) -> torch.Tensor:
            segment = CardSegment(GameId.MTG, order, EMPTY_CHAIN, Singletons())
            with torch.no_grad():
                return embedded_segment(
                    model, composer, segment, embed_rows, _generator()
                )

        # Blocks of 2 (a short last block) match one block; reversing reverses
        whole = embedded(rows, 5)
        assert whole.shape[0] == 5 and whole.dtype == torch.float32
        assert torch.allclose(embedded(rows, 2), whole, atol=1e-6)
        assert torch.allclose(embedded(rows.flip(0), 2), whole.flip(0), atol=1e-6)

    @pytest.mark.parametrize(
        ("rows", "grouping", "embed_rows", "match"),
        [
            ([], Singletons(), 2, "has no row"),
            ([1, 2], Groups((2,)), 2, "must be Singletons"),
            ([1, 2], Singletons(), 0, "embed_rows must be"),
        ],
    )
    def test_unembeddable_segments_are_refused(
        self,
        tables: ChunkTables,
        rows: list[int],
        grouping: Singletons | Groups,
        embed_rows: int,
        match: str,
    ) -> None:
        composer = OrderComposer(CardAssembler(tables, 0))
        segment = CardSegment(
            GameId.MTG, torch.tensor(rows, dtype=torch.int64), EMPTY_CHAIN, grouping
        )
        with pytest.raises(ValueError, match=match):
            embedded_segment(
                chunked_model(tables), composer, segment, embed_rows, _generator()
            )
