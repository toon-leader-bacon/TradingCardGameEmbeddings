"""Tests for planned_chains_of: each stage's host forms, the vector mod
table's numbering, and the planner writing stages 2 and 3 into a bay."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH
from src.schema.game_id import GameId
from src.utils.chunk_mods.chain_planning import planned_chains_of
from src.utils.chunk_mods.chunk_edits import (
    DimEdit,
    DropEdit,
    KeyScaledNoiseSpec,
    SelectedEditSpec,
)
from src.utils.chunk_mods.chunk_selections import CountSelection, RateSelection
from src.utils.chunk_mods.chunk_slot_mods import BorrowSpec, ShuffleChunks
from src.utils.chunk_mods.planned_pointer_mods import PlannedDrop, PlannedShuffle
from src.utils.chunk_mods.planned_selections import (
    PlannedCountSelection,
    PlannedRateSelection,
)
from src.utils.chunk_mods.planned_slot_mods import PlannedBorrow
from src.utils.chunk_mods.staged_chain import StagedChain, built_staged_chain
from src.utils.chunk_mods.vector_mods import VectorMod
from src.utils.step_planning.forest_shapes import ForestShapes
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.utils.chunk_mods.tree_run_fakes import TREE_LIMITS, TreeRun

_DIM = VectorMod(PlannedRateSelection(0.5), DimEdit())


@pytest.fixture
def run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, ChunkerKind.FIELD)


class TestHostForms:
    def test_each_stage_gets_its_host_forms(self, run: TreeRun) -> None:
        specs = (
            BorrowSpec(),
            ShuffleChunks(),
            SelectedEditSpec(RateSelection(0.1), DropEdit()),
            SelectedEditSpec(CountSelection(1, 1), DimEdit()),
        )
        chain = built_staged_chain(specs, run.context, "test")

        (planned,), table = planned_chains_of((chain,))

        assert isinstance(planned.size_mods[0], PlannedBorrow)
        assert isinstance(planned.pointer_mods[0], PlannedShuffle)
        assert isinstance(planned.pointer_mods[1], PlannedDrop)
        assert planned.vector_selections == ((PlannedCountSelection(1, 1), 0),)
        assert table.edits == (DimEdit(),)

    def test_the_chain_keeps_its_base_depth(self, run: TreeRun) -> None:
        (planned,), _ = planned_chains_of((StagedChain().at_depth(FIELD_DEPTH),))

        assert planned == PlannedChain(FIELD_DEPTH)


class TestVectorModTable:
    def test_equal_edits_across_chains_share_an_entry(self, run: TreeRun) -> None:
        chains = (
            StagedChain(vector_mods=(_DIM,)),
            StagedChain(
                vector_mods=(VectorMod(PlannedCountSelection(1, 1), DimEdit()),)
            ),
        )

        planned, table = planned_chains_of(chains)

        assert len(table) == 1
        assert [c.vector_selections[0][1] for c in planned] == [0, 0]

    def test_an_edit_listed_twice_in_a_chain_takes_a_second_entry(
        self, run: TreeRun
    ) -> None:
        chains = (
            StagedChain(vector_mods=(_DIM, _DIM)),
            StagedChain(vector_mods=(_DIM,)),
        )

        planned, table = planned_chains_of(chains)

        assert len(table) == 2
        assert [e for _, e in planned[0].vector_selections] == [0, 1]
        assert [e for _, e in planned[1].vector_selections] == [0]

    def test_statistics_edits_built_twice_from_one_spec_share_an_entry(
        self, run: TreeRun
    ) -> None:
        # Each dojo builds its augmentation chain anew: equal specs, one entry
        spec = SelectedEditSpec(RateSelection(0.5), KeyScaledNoiseSpec(0.2))
        chains = tuple(spec.staged(run.context) for _ in range(2))

        _, table = planned_chains_of(chains)

        assert len(table) == 1

    def test_different_edits_take_entries_in_first_appearance_order(
        self, run: TreeRun
    ) -> None:
        noise = SelectedEditSpec(RateSelection(0.5), KeyScaledNoiseSpec())
        noise_chain = noise.staged(run.context)
        chains = (noise_chain, StagedChain(vector_mods=(_DIM,)))

        _, table = planned_chains_of(chains)

        assert table.edits == (noise_chain.vector_mods[0].edit, DimEdit())


class _DropFirstSlot:
    """A broken stage-2 form: drops each card's first slot."""

    draws_randomly = False

    def applied_to(
        self,
        cards: HostCardChunks,
        shapes: ForestShapes,
        generator: np.random.Generator,
    ) -> HostCardChunks:
        first = np.zeros(len(cards.pointers.ids), dtype=bool)
        first[cards.pointers.offsets[:-1][cards.pointers.lengths > 0]] = True
        return cards.kept(~first)


class TestPlannerStages:
    def test_stage_two_weights_and_stage_three_masks_reach_the_bay(
        self, run: TreeRun
    ) -> None:
        (drop,) = (
            SelectedEditSpec(RateSelection(1.0), DropEdit())
            .staged(run.context)
            .pointer_mods
        )
        keep_all = PlannedRateSelection(1.0)
        chains = (
            PlannedChain(FIELD_DEPTH, vector_selections=((keep_all, 1),)),
            PlannedChain(
                FIELD_DEPTH, pointer_mods=(drop,), vector_selections=((keep_all, 0),)
            ),
        )

        kept, _ = run.planned(GameId.MTG, chains, 0, vector_mods=2)
        dropped, _ = run.planned(GameId.MTG, chains, 1, vector_mods=2)

        real = kept.weights > 0
        assert real.any()
        assert (kept.vector_selections[1] == real).all()
        assert not kept.vector_selections[0].any()
        assert not dropped.weights.any()
        assert not dropped.vector_selections.any()  # weight-0 slots are not real

    def test_a_stage_two_form_changing_slots_is_refused(self, run: TreeRun) -> None:
        chain = PlannedChain(FIELD_DEPTH, pointer_mods=(_DropFirstSlot(),))

        with pytest.raises(ValueError, match="it was given"):
            run.planned(GameId.MTG, (chain,))

    def test_buffers_with_too_few_entries_are_refused(self, run: TreeRun) -> None:
        chain = PlannedChain(
            FIELD_DEPTH, vector_selections=((PlannedRateSelection(1.0), 2),)
        )

        with pytest.raises(ValueError, match="3 vector mod entries"):
            run.planned(GameId.MTG, (chain,), vector_mods=2)

    @pytest.mark.parametrize("entries", [(-1,), (0, 0)])
    def test_a_chain_naming_an_entry_badly_is_refused(
        self, run: TreeRun, entries: tuple[int, ...]
    ) -> None:
        selections = tuple((PlannedRateSelection(1.0), e) for e in entries)
        chain = PlannedChain(FIELD_DEPTH, vector_selections=selections)

        with pytest.raises(ValueError, match="vector mod entry"):
            StepPlanner(run.shapes, (chain,), TREE_LIMITS)

    def test_stages_draw_from_their_own_generators(self, run: TreeRun) -> None:
        # Adding a stage-2 draw leaves the stage-3 draw as it was
        half = PlannedRateSelection(0.5)
        plain = PlannedChain(FIELD_DEPTH, vector_selections=((half, 0),))
        shuffled = PlannedChain(
            FIELD_DEPTH,
            pointer_mods=(PlannedShuffle(),),
            vector_selections=((half, 0),),
        )
        limits = StepLimits.padded(16, 16)

        a, _ = run.planned(GameId.MTG, (plain,), limits=limits, vector_mods=1)
        b, _ = run.planned(GameId.MTG, (shuffled,), limits=limits, vector_mods=1)

        # One draw per slot position, whatever stage 2 reordered
        assert torch.equal(a.vector_selections, b.vector_selections)
