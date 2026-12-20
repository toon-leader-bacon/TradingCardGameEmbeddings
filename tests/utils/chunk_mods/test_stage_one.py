"""Tests for stage 1 on the host: planned_chains_of, the size mods' host
forms (PlannedBorrow, PlannedAbsentKeyFill), the width clamp and the
refund check."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH, FrontierDepth
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_mods.card_assembler import CardAssembler
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
    ShuffleChunks,
)
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.planned_slot_mods import PlannedBorrow
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.size_mods import ModDecisions, PlannedMod
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.utils.chunk_inputs.chunk_input_fakes import two_games, two_games_context

_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))
_LIMITS = StepLimits.padded(32, 16)
_AP = FixedKeys.of({GameId.GUNDAM: ["ap", "cost"]})


class _Run:
    """Two games' X, their mod context and forest shapes at depth 1."""

    def __init__(self, root: Path) -> None:
        self.context: ChunkModContext = two_games_context(root, _HOLDOUT)
        self.tables = self.context.tables
        snapshots = {g: f.chunk_snapshot for g, f in two_games(root).items()}
        self.shapes: ForestShapes = forest_shapes_of(
            snapshots, self.tables, (FIELD_DEPTH,)
        )

    def planner(self, *mods: PlannedMod, limits: StepLimits = _LIMITS) -> StepPlanner:
        return StepPlanner(self.shapes, (PlannedChain(FIELD_DEPTH, mods),), limits)

    def plan(
        self, planner: StepPlanner, game: GameId, rows: np.ndarray, seed: int = 0
    ) -> StepBuffers:
        bay = StepBuffers.allocate(planner_limits(planner), 1, pinned=False)
        cursor = FixedCardsCursor(game, rows, 0)
        planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(seed), bay)
        return bay


def planner_limits(planner: StepPlanner) -> StepLimits:
    return planner._limits  # noqa: SLF001 - the test's own planner


class TestAbsentKeyFill:
    def test_planned_cards_are_the_assembled_cards(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = AbsentKeysSpec(_AP).built(run.context)
        planner = run.planner(fill.planned(run.tables))
        rows = np.arange(run.tables.chunks_of(GameId.GUNDAM).card_count)

        bay = run.plan(planner, GameId.GUNDAM, rows)
        batch = CardAssembler(run.tables, fill.added_slots).assemble(
            GameId.GUNDAM, torch.from_numpy(rows), (fill,), torch.Generator()
        )

        n, width = batch.weights.shape
        ids = bay.chunk_ids[:n].long()
        real = batch.weights > 0
        assert torch.equal(bay.weights[:n, :width], batch.weights)
        assert torch.equal(
            run.tables.run_table[ids][:, :width].float()[real], batch.vectors[real]
        )
        assert torch.equal(
            run.tables.run_chunk_key_ids[ids][:, :width][real], batch.key_ids[real]
        )
        assert not bay.weights[:n, width:].any()

    def test_an_earlier_mods_added_key_counts_as_present(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = AbsentKeysSpec(_AP).built(run.context).planned(run.tables)
        masked = fill.keys[GameId.GUNDAM].masked_ids
        cards = HostCardChunks(GameId.GUNDAM, CsrIds.empty(1), np.zeros(1, dtype=bool))
        earlier = ModDecisions.adding(CsrIds.of_lengths(np.array([1]), masked[:1]))

        decisions = fill.decided(
            cards, (earlier,), run.shapes, np.random.default_rng(0)
        )

        assert decisions.added.ids.tolist() == masked[1:].tolist()

    def test_a_game_without_keys_is_left(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = AbsentKeysSpec(_AP).built(run.context).planned(run.tables)
        rows = np.arange(run.tables.chunks_of(GameId.MTG).card_count)

        plain = run.plan(run.planner(), GameId.MTG, rows)
        filled = run.plan(run.planner(fill), GameId.MTG, rows)

        assert torch.equal(plain.chunk_ids, filled.chunk_ids)


class TestBorrow:
    def _lent(self, run: _Run, bay: StepBuffers, base: StepBuffers) -> torch.Tensor:
        """The ids each card gained: its row past its base pointers."""
        counts = (base.weights > 0).sum(dim=1)
        columns = torch.arange(bay.weights.shape[1])
        gained = (columns >= counts[:, None]) & (bay.weights > 0)
        return bay.chunk_ids[gained].long()

    def test_counts_and_lenders_follow_the_spec(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(1, 3, BorrowSource.ANY_GAME).built(run.context)
        rows = np.arange(run.tables.chunks_of(GameId.GUNDAM).card_count)
        unknown = run.tables.chunks_of(GameId.GUNDAM).unknown_row

        base = run.plan(run.planner(), GameId.GUNDAM, rows)
        bay = run.plan(run.planner(borrow.planned(run.tables)), GameId.GUNDAM, rows)

        gained = (bay.weights > 0).sum(dim=1) - (base.weights > 0).sum(dim=1)
        assert ((gained >= 0) & (gained <= 3)).all()
        assert gained[unknown] == 0 and bay.absent[unknown]
        lending = run.context.lending_rows[GameId.MTG].numpy()
        mtg_cards = run.shapes.cards_of(GameId.MTG, lending)
        lendable = run.shapes.pointers_at(FIELD_DEPTH, mtg_cards).ids
        assert np.isin(self._lent(run, bay, base).numpy(), lendable).all()

    def test_the_lent_count_matches_the_device_form(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(0, 4).built(run.context)
        cards = run.tables.chunks_of(GameId.MTG).card_count
        rows = np.tile(np.arange(cards), 200)  # the Unknown row lends nothing
        limits = StepLimits.padded(len(rows), 16)

        bay = run.plan(
            run.planner(borrow.planned(run.tables), limits=limits), GameId.MTG, rows
        )
        base = run.plan(run.planner(limits=limits), GameId.MTG, rows)
        batch = CardAssembler(run.tables, 4).assemble(
            GameId.MTG,
            torch.from_numpy(rows),
            (borrow,),
            torch.Generator().manual_seed(0),
        )
        canonical = CardAssembler(run.tables, 4).assemble(
            GameId.MTG, torch.from_numpy(rows), (), torch.Generator()
        )

        host = ((bay.weights > 0).sum() - (base.weights > 0).sum()) / len(rows)
        device = ((batch.weights > 0).sum() - (canonical.weights > 0).sum()) / len(rows)
        assert abs(float(host) - float(device)) < 0.1

    def test_same_game_from_a_game_that_lends_nothing_is_refused(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(1, 2).built(run.context).planned(run.tables)

        with pytest.raises(ValueError, match="lends no chunks"):
            run.plan(run.planner(borrow), GameId.GUNDAM, np.array([1]))

    def test_the_same_seeds_plan_the_same_step(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        planner = run.planner(BorrowSpec(1, 3).built(run.context).planned(run.tables))
        rows = np.arange(1, 12)

        first = run.plan(planner, GameId.MTG, rows, seed=1)
        again = run.plan(planner, GameId.MTG, rows, seed=1)
        other = run.plan(planner, GameId.MTG, rows, seed=2)

        assert torch.equal(first.chunk_ids, again.chunk_ids)
        assert not torch.equal(first.chunk_ids, other.chunk_ids)


@dataclass(frozen=True)
class _Expanding:
    """A fake expanding mod: card i expands by widths[i] (writing that
    many copies of its first id where spared); honest=False writes one
    id too many."""

    widths: tuple[int, ...]
    honest: bool = True

    @property
    def depths_read(self) -> frozenset[FrontierDepth]:
        return frozenset()

    def max_added(self, game: GameId) -> int:
        return 0

    def decided(
        self,
        cards: HostCardChunks,
        earlier: tuple[ModDecisions, ...],
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> ModDecisions:
        return ModDecisions(
            CsrIds.empty(cards.card_count),
            np.array(self.widths, dtype=np.int64),
            CsrIds.empty(cards.card_count),
        )

    def written(
        self,
        cards: HostCardChunks,
        decisions: ModDecisions,
        expanded: np.ndarray,
        shapes: ForestShapes,
    ) -> HostCardChunks:
        counts = decisions.expansion * expanded + (0 if self.honest else 1)
        firsts = cards.pointers.ids[cards.pointers.offsets[:-1]]
        return cards.with_added(CsrIds.of_lengths(counts, np.repeat(firsts, counts)))


class TestClampAndRefund:
    def test_a_card_past_w_max_keeps_no_expansion(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        planner = run.planner(_Expanding((100, 1)))
        bay = StepBuffers.allocate(_LIMITS, 1, pinned=False)
        base = run.plan(run.planner(), GameId.MTG, np.array([1, 2]))

        fill = planner.plan(
            FixedCardsCursor(GameId.MTG, np.array([1, 2]), 0).peek(2),
            np.random.SeedSequence(0),
            bay,
        )

        widths = (bay.weights[:2] > 0).sum(dim=1) - (base.weights[:2] > 0).sum(dim=1)
        assert fill.cards_clamped == 1
        assert widths.tolist() == [0, 1]

    def test_a_mod_writing_another_size_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        with pytest.raises(ValueError, match="it decided"):
            run.plan(
                run.planner(_Expanding((1,), honest=False)), GameId.MTG, np.array([1])
            )


class TestAssembly:
    def test_a_chain_adding_past_w_max_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(1, 16).built(run.context).planned(run.tables)

        with pytest.raises(ValueError, match="mods add up to 16"):
            run.planner(borrow)

    def test_planned_chains_of_builds_host_forms(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec().built(run.context)

        (chain,) = planned_chains_of((StagedChain(size_mods=(borrow,)),), run.tables)

        assert len(chain.size_mods) == 1 and chain.base_depth == FIELD_DEPTH

    def test_planned_chains_of_refuses_later_stages_until_2d(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)

        with pytest.raises(ValueError, match="slice 2d"):
            planned_chains_of(
                (StagedChain(pointer_mods=(ShuffleChunks(),)),), run.tables
            )


class TestLenders:
    def test_any_game_lends_from_every_lending_game_in_order(self) -> None:
        spec = BorrowSpec(source=BorrowSource.ANY_GAME)

        lenders = spec.lenders_of(GameId.GUNDAM, [GameId.MTG, GameId.GUNDAM])

        assert set(lenders) == {GameId.MTG, GameId.GUNDAM}
        assert lenders == tuple(sorted(lenders, key=lambda g: g.value))

    def test_same_game_needs_the_game_to_lend(self) -> None:
        assert BorrowSpec().lenders_of(GameId.MTG, [GameId.MTG]) == (GameId.MTG,)
        assert BorrowSpec().lenders_of(GameId.GUNDAM, [GameId.MTG]) == ()

    @pytest.mark.parametrize(
        "low, lenders, match",
        [
            (3, {GameId.MTG: (GameId.MTG,)}, "not a range"),
            (1, {GameId.MTG: ()}, "empty lender list"),
            (1, {GameId.MTG: (GameId.GUNDAM,)}, "have no rows"),
        ],
    )
    def test_planned_borrow_refuses_an_impossible_form(
        self, low: int, lenders: dict[GameId, tuple[GameId, ...]], match: str
    ) -> None:
        rows = {GameId.MTG: np.arange(3)}

        with pytest.raises(ValueError, match=match):
            PlannedBorrow(low, 2, lenders, rows)
