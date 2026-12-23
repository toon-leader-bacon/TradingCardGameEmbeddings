"""Tests for stage 1 on the host: planned_chains_of, the size mods' host
forms (BorrowChunks, AbsentKeyFill) against their exact rules and
distributions, the slot budget's refusals and the refund check."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH, FrontierDepth
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
)
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.pointer_mod_forms import run_wide_masked_ids
from src.utils.chunk_mods.slot_mod_forms import AbsentKeyFill, BorrowChunks
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.size_mods import ModDecisions, SizeMod
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.slot_budget import ReservedExpansion
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.utils.chunk_inputs.chunk_input_fakes import two_games, two_games_context
from tests.utils.step_planning.bay_views import padded_ids, padded_weights

_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))
_LIMITS = StepLimits(32, 512)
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

    def planner(self, *mods: SizeMod, limits: StepLimits = _LIMITS) -> StepPlanner:
        return StepPlanner(
            self.shapes,
            (PlannedChain(FIELD_DEPTH, mods),),
            limits,
            ReservedExpansion(0.0),
        )

    def plan(
        self, planner: StepPlanner, game: GameId, rows: np.ndarray, seed: int = 0
    ) -> StepBuffers:
        bay = StepBuffers.allocate(planner_limits(planner), 1, pinned=False)
        cursor = FixedCardsCursor(game, rows, 0)
        planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(seed), bay)
        return bay


def _size_form(spec: BorrowSpec | AbsentKeysSpec, context: ChunkModContext) -> SizeMod:
    """spec's one stage-1 form."""
    (result,) = spec.staged(context).size_mods
    return result


def planner_limits(planner: StepPlanner) -> StepLimits:
    return planner._limits  # noqa: SLF001 - the test's own planner


class TestAbsentKeyFill:
    def test_each_missing_key_follows_the_cards_own_chunks_masked(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        rows = np.arange(run.tables.chunks_of(GameId.GUNDAM).card_count)
        keys = _AP.key_ids(run.tables, GameId.GUNDAM).tolist()
        masked = run_wide_masked_ids(run.tables)[GameId.GUNDAM]

        base = run.plan(run.planner(), GameId.GUNDAM, rows)
        bay = run.plan(
            run.planner(_size_form(AbsentKeysSpec(_AP), run.context)),
            GameId.GUNDAM,
            rows,
        )

        # Each present card: its own ids first, then each fixed key it
        # lacks as the key's masked chunk, in key order, all at weight 1
        for row in range(len(rows)):
            own = padded_ids(base)[row][padded_weights(base)[row] > 0].tolist()
            if bay.absent[row]:
                assert not (padded_weights(bay)[row] > 0).any()
                continue
            held = set(run.tables.run_chunk_key_ids[own].tolist())
            added = [int(masked[k]) for k in keys if k not in held]
            real = padded_weights(bay)[row] > 0
            assert padded_ids(bay)[row][real].tolist() == own + added
            assert torch.equal(
                padded_weights(bay)[row][real], torch.ones(int(real.sum()))
            )

    def test_an_earlier_mods_added_key_counts_as_present(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = _size_form(AbsentKeysSpec(_AP), run.context)
        assert isinstance(fill, AbsentKeyFill)
        masked = fill.keys[GameId.GUNDAM].masked_ids
        cards = HostCardChunks.unit_weighted(
            GameId.GUNDAM, CsrIds.empty(1), np.zeros(1, dtype=bool)
        )
        earlier = ModDecisions.adding(CsrIds.of_lengths(np.array([1]), masked[:1]))

        decisions = fill.decided(
            cards, (earlier,), run.shapes, np.random.default_rng(0)
        )

        assert decisions.added.ids.tolist() == masked[1:].tolist()

    def test_a_game_without_keys_is_left(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = _size_form(AbsentKeysSpec(_AP), run.context)
        rows = np.arange(run.tables.chunks_of(GameId.MTG).card_count)

        plain = run.plan(run.planner(), GameId.MTG, rows)
        filled = run.plan(run.planner(fill), GameId.MTG, rows)

        assert torch.equal(padded_ids(plain), padded_ids(filled))


class TestBorrow:
    def _lent(self, run: _Run, bay: StepBuffers, base: StepBuffers) -> torch.Tensor:
        """The ids each card gained: its row past its base pointers."""
        counts = (padded_weights(base) > 0).sum(dim=1)
        columns = torch.arange(padded_weights(bay).shape[1])
        gained = (columns >= counts[:, None]) & (padded_weights(bay) > 0)
        return padded_ids(bay)[gained].long()

    def test_counts_and_lenders_follow_the_spec(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = _size_form(BorrowSpec(1, 3, BorrowSource.ANY_GAME), run.context)
        rows = np.arange(run.tables.chunks_of(GameId.GUNDAM).card_count)
        unknown = run.tables.chunks_of(GameId.GUNDAM).unknown_row

        base = run.plan(run.planner(), GameId.GUNDAM, rows)
        bay = run.plan(run.planner(borrow), GameId.GUNDAM, rows)

        gained = (padded_weights(bay) > 0).sum(dim=1) - (padded_weights(base) > 0).sum(
            dim=1
        )
        assert ((gained >= 0) & (gained <= 3)).all()
        assert gained[unknown] == 0 and bay.absent[unknown]
        lending = run.context.lending_rows[GameId.MTG]
        mtg_cards = run.shapes.cards_of(GameId.MTG, lending)
        lendable = run.shapes.pointers_at(FIELD_DEPTH, mtg_cards).ids
        assert np.isin(self._lent(run, bay, base).numpy(), lendable).all()

    def test_the_lent_count_is_uniform_over_the_range(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = _size_form(BorrowSpec(0, 4), run.context)
        cards = run.tables.chunks_of(GameId.MTG).card_count
        rows = np.tile(np.arange(cards), 200)  # the Unknown row borrows nothing
        limits = StepLimits(len(rows), len(rows) * 16)

        bay = run.plan(run.planner(borrow, limits=limits), GameId.MTG, rows)
        base = run.plan(run.planner(limits=limits), GameId.MTG, rows)

        # Every lending card has a chunk, so each count in [0, 4] lends fully
        present = ~bay.absent[: len(rows)].numpy()
        gained = (
            (padded_weights(bay) > 0).sum(dim=1) - (padded_weights(base) > 0).sum(dim=1)
        ).numpy()
        shares = np.bincount(gained[: len(rows)][present], minlength=5) / present.sum()
        assert np.allclose(shares, 0.2, atol=0.03)

    def test_same_game_from_a_game_that_lends_nothing_is_refused(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        borrow = _size_form(BorrowSpec(1, 2), run.context)

        with pytest.raises(ValueError, match="lends no chunks"):
            run.plan(run.planner(borrow), GameId.GUNDAM, np.array([1]))

    def test_the_same_seeds_plan_the_same_step(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        planner = run.planner(_size_form(BorrowSpec(1, 3), run.context))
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
    draws_randomly: bool = False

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


class TestBudgetAndRefund:
    @pytest.mark.parametrize("width, expanded", [(100, False), (1, True)])
    def test_an_expansion_past_the_slots_left_is_refused(
        self, tmp_path: Path, width: int, expanded: bool
    ) -> None:
        run = _Run(tmp_path)
        rows = np.array([1])
        base = run.plan(run.planner(), GameId.MTG, rows)
        slots = int((padded_weights(base)[0] > 0).sum())
        # Room for the card and one slot more
        limits = StepLimits(_LIMITS.max_cards, slots + 1)
        planner = run.planner(_Expanding((width,)), limits=limits)
        bay = StepBuffers.allocate(limits, 1, pinned=False)

        fill = planner.plan(
            FixedCardsCursor(GameId.MTG, rows, 0).peek(1),
            np.random.SeedSequence(0),
            bay,
        )

        gained = int((padded_weights(bay)[0] > 0).sum()) - slots
        assert gained == (width if expanded else 0)
        assert fill.expansions_refused == (0 if expanded else 1)
        assert fill.slots_left == (0 if expanded else 1)

    def test_the_top_up_takes_what_the_expansion_leaves(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        rows = np.array([1, 2, 3, 4])
        cards = run.shapes.cards_of(GameId.MTG, rows)
        widths = run.shapes.pointers_at(FIELD_DEPTH, cards).lengths
        # Every card 3 slots; P_max 9, reserve half: pass 1 keeps card 0
        # (examples into 4), it expands by 1, the top-up takes card 1 into 5
        assert widths.tolist() == [3, 3, 3, 3]
        limits = StepLimits(_LIMITS.max_cards, 9)
        chain = PlannedChain(FIELD_DEPTH, (_Expanding((1, 0, 0, 0)),))
        planner = StepPlanner(run.shapes, (chain,), limits, ReservedExpansion(0.5))
        bay = StepBuffers.allocate(limits, 1, pinned=False)

        fill = planner.plan(
            FixedCardsCursor(GameId.MTG, rows, 0).peek(4),
            np.random.SeedSequence(0),
            bay,
        )

        assert (fill.examples_kept, fill.examples_topped_up) == (2, 1)
        assert bay.card_offsets[:3].tolist() == [0, 4, 7]
        assert (fill.expansions_refused, fill.slots_left) == (0, 2)

    def test_a_mod_writing_another_size_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        with pytest.raises(ValueError, match="it decided"):
            run.plan(
                run.planner(_Expanding((1,), honest=False)), GameId.MTG, np.array([1])
            )


class TestAssembly:
    def test_the_widest_card_counts_the_mods_additions(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = _size_form(BorrowSpec(1, 16), run.context)

        widest = run.planner(borrow).widest_card(0)

        assert widest == run.shapes.widest_card(FIELD_DEPTH) + 16

    def test_planned_chains_of_builds_host_forms(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = _size_form(BorrowSpec(), run.context)

        (chain,), _ = planned_chains_of((StagedChain(size_mods=(borrow,)),))

        assert len(chain.size_mods) == 1 and chain.base_depth == FIELD_DEPTH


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
            BorrowChunks(low, 2, lenders, rows)
