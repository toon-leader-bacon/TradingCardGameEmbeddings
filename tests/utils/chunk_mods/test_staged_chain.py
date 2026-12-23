"""Tests for the stages: StagedChain and then, built_staged_chain (stage
order kept, refused out of order), OneChunkByChanceSpec, the built-in game
suites, and the reorders stage-by-stage composition brings, planned
through the step planner."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH, ROOT_DEPTH
from src.schema.game_id import GameId
from src.utils.chunk_mods import chunk_selections
from src.utils.chunk_mods.chunk_edits import DimEdit, MaskEdit, SelectedEditSpec
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_selections import (
    CountSelectionSpec,
    DeckKeyGroupsSpec,
    FixedKeysSpec,
    OneChunkByChanceSpec,
    RateSelectionSpec,
)
from src.utils.chunk_mods.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
    ShuffleChunksSpec,
)
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.pointer_mod_forms import (
    ShuffleChunks,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.selection_forms import OneChunkByChance
from src.utils.chunk_mods.slot_mod_forms import BorrowChunks
from src.utils.chunk_mods.shared_suites import (
    EXTRA_MASK_CHANCE,
    NO_SHARED_SUITES,
    builtin_game_suite_specs,
)
from src.utils.chunk_mods.staged_chain import (
    EMPTY_CHAIN,
    StagedChain,
    built_staged_chain,
)
from src.utils.step_planning.mod_stage import ModStage
from src.utils.step_planning.step_buffers import StepBuffers
from tests.utils.chunk_inputs.chunk_input_fakes import (
    FakePointerMod,
    FakeSizeMod,
    fake_vector_mod,
)
from tests.utils.chunk_mods.tree_run_fakes import TreeRun
from tests.utils.step_planning.bay_views import (
    padded_ids,
    padded_selections,
    padded_weights,
)

_RARITY = frozenset({"rarity"})

_SIZE = FakeSizeMod("size", added=2)
_POINTER = FakePointerMod("pointer", draws_randomly=True)
_VECTOR = fake_vector_mod("vector")


@dataclass(frozen=True)
class _BuildsNothing:
    """A spec whose chain is empty."""

    def staged(self, context: ChunkModContext) -> StagedChain:
        return EMPTY_CHAIN


@dataclass(frozen=True)
class _BuildsTwo:
    """A spec building a pointer and a vector mod at once."""

    def staged(self, context: ChunkModContext) -> StagedChain:
        return StagedChain(pointer_mods=(_POINTER,), vector_mods=(_VECTOR,))


@dataclass(frozen=True)
class _Refuses:
    """A spec that cannot be built."""

    def staged(self, context: ChunkModContext) -> StagedChain:
        raise ValueError("no such key")


@pytest.fixture
def run(tmp_path: Path) -> TreeRun:
    """The two plain games as fields; Gundam held out."""
    return TreeRun(tmp_path, ChunkerKind.FIELD)


def _real_slots_of(run: TreeRun, bay: StepBuffers, key: str) -> np.ndarray:
    """Which of the bay's real slots hold an MTG chunk of key."""
    keys = run.tables.run_chunk_key_ids[padded_ids(bay).long()].numpy()
    return (keys == run.key_id(GameId.MTG, key)) & (padded_weights(bay).numpy() > 0)


def _masked_id(run: TreeRun, key: str) -> int:
    """MTG's masked chunk of key, as a run-wide id."""
    return int(run_wide_masked_ids(run.tables)[GameId.MTG][run.key_id(GameId.MTG, key)])


class TestStagedChain:
    def test_the_stages_and_randomness(self) -> None:
        chain = StagedChain((_SIZE,), (_POINTER,), (_VECTOR,))

        assert chain.first_stage is ModStage.SIZE_CHANGING
        assert chain.last_stage is ModStage.VECTOR
        assert chain.draws_randomly

    def test_the_empty_chain(self) -> None:
        assert EMPTY_CHAIN.first_stage is None
        assert EMPTY_CHAIN.last_stage is None
        assert not EMPTY_CHAIN.draws_randomly

    def test_a_skipped_stage_is_not_held(self) -> None:
        chain = StagedChain(size_mods=(_SIZE,), vector_mods=(_VECTOR,))

        assert chain.first_stage is ModStage.SIZE_CHANGING
        assert chain.last_stage is ModStage.VECTOR
        assert StagedChain(pointer_mods=(_POINTER,)).last_stage is ModStage.POINTER

    def test_then_composes_stage_by_stage(self) -> None:
        first = StagedChain(pointer_mods=(_POINTER,), vector_mods=(_VECTOR,))
        second = StagedChain(size_mods=(_SIZE,), vector_mods=(_VECTOR,))

        composed = first.then(second)

        assert composed == StagedChain((_SIZE,), (_POINTER,), (_VECTOR, _VECTOR))
        assert first.then(EMPTY_CHAIN) == first
        assert EMPTY_CHAIN.then(first) == first

    def test_the_default_base_depth_is_the_fields(self) -> None:
        assert EMPTY_CHAIN.base_depth == FIELD_DEPTH

    def test_at_depth_keeps_the_mods(self) -> None:
        chain = StagedChain(pointer_mods=(_POINTER,)).at_depth(ROOT_DEPTH)

        assert chain.base_depth == ROOT_DEPTH
        assert chain.pointer_mods == (_POINTER,)
        assert chain.then(EMPTY_CHAIN.at_depth(ROOT_DEPTH)).base_depth == ROOT_DEPTH

    def test_then_refuses_two_base_depths(self) -> None:
        with pytest.raises(ValueError, match="base depth"):
            EMPTY_CHAIN.at_depth(ROOT_DEPTH).then(EMPTY_CHAIN)


class TestBuiltStagedChain:
    def test_an_ordered_chain_keeps_its_order(self, run: TreeRun) -> None:
        specs = (BorrowSpec(1, 1), ShuffleChunksSpec(), ShuffleChunksSpec())

        chain = built_staged_chain(specs, run.context, "test")

        assert isinstance(chain.size_mods[0], BorrowChunks)
        assert chain.pointer_mods == (ShuffleChunks(), ShuffleChunks())
        assert chain.vector_mods == ()

    def test_no_specs_is_the_empty_chain(self, run: TreeRun) -> None:
        assert built_staged_chain((), run.context, "test") == EMPTY_CHAIN

    def test_an_out_of_order_chain_is_refused_not_reordered(self, run: TreeRun) -> None:
        specs = (ShuffleChunksSpec(), BorrowSpec(1, 1))

        with pytest.raises(
            ValueError,
            match=r"test: chunk mod 1 \(BorrowSpec, stage SIZE_CHANGING\) follows a "
            "POINTER mod",
        ):
            built_staged_chain(specs, run.context, "test")

    def test_a_failing_spec_is_named_by_index(self, run: TreeRun) -> None:
        with pytest.raises(ValueError, match="dojo 'd': chunk mod 1: no such key"):
            built_staged_chain(
                (ShuffleChunksSpec(), _Refuses()), run.context, "dojo 'd'"
            )

    def test_a_spec_building_nothing_is_skipped(self, run: TreeRun) -> None:
        specs = (ShuffleChunksSpec(), _BuildsNothing(), BorrowSpec(1, 1))

        # The empty spec neither passes nor blocks the order check
        assert built_staged_chain(specs[:2], run.context, "test").pointer_mods == (
            ShuffleChunks(),
        )
        with pytest.raises(ValueError, match="chunk mod 2"):
            built_staged_chain(specs, run.context, "test")

    def test_a_spec_may_build_several_stages(self, run: TreeRun) -> None:
        chain = built_staged_chain(
            (ShuffleChunksSpec(), _BuildsTwo()), run.context, "test"
        )

        assert chain.pointer_mods == (ShuffleChunks(), _POINTER)
        assert chain.vector_mods == (_VECTOR,)
        with pytest.raises(ValueError, match="stage POINTER.* follows a VECTOR"):
            built_staged_chain((_BuildsTwo(), ShuffleChunksSpec()), run.context, "test")


class TestOneChunkByChance:
    @pytest.mark.parametrize("chance", [-0.1, 1.5])
    def test_a_chance_outside_0_1_is_refused(self, chance: float) -> None:
        with pytest.raises(ValueError, match="chance"):
            OneChunkByChanceSpec(chance)

    def test_it_builds_its_host_form(self, run: TreeRun) -> None:
        built = OneChunkByChanceSpec(0.25).built(run.context)

        assert built == OneChunkByChance(0.25)
        assert built.draws_randomly
        assert not OneChunkByChanceSpec(0.0).built(run.context).draws_randomly


class TestBuiltinGameSuites:
    def test_a_deck_masked_game_masks_its_groups_then_one_more(self) -> None:
        assert builtin_game_suite_specs(GameId.MTG) == (
            SelectedEditSpec(DeckKeyGroupsSpec(frozenset({GameId.MTG})), MaskEdit()),
            SelectedEditSpec(OneChunkByChanceSpec(EXTRA_MASK_CHANCE), MaskEdit()),
        )

    def test_a_game_without_deck_masks_has_none(self) -> None:
        assert builtin_game_suite_specs(GameId.UNION_ARENA) == ()

    @pytest.mark.parametrize("game", [GameId.MTG, GameId.GUNDAM])
    def test_every_suite_edit_is_a_mask(self, game: GameId) -> None:
        # Masks only: the suite never borrows, so a held-out game may run it
        for spec in builtin_game_suite_specs(game):
            assert isinstance(spec, SelectedEditSpec)
            assert isinstance(spec.edit, MaskEdit)

    def test_a_working_suite_masks_its_games_deck_groups(
        self, run: TreeRun, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The fixture lacks the real tables' keys: a table over its own
        monkeypatch.setattr(
            chunk_selections, "deck_key_groups_for", lambda game: {_RARITY: 1.0}
        )

        chain = built_staged_chain(
            builtin_game_suite_specs(GameId.MTG), run.context, "test"
        )
        bay = run.planned_staged(GameId.MTG, chain)

        assert len(chain.pointer_mods) == 2
        assert chain.size_mods == chain.vector_mods == ()
        is_rarity = _real_slots_of(run, bay, "rarity")
        assert is_rarity.any()
        assert (padded_ids(bay).numpy()[is_rarity] == _masked_id(run, "rarity")).all()

    def test_a_suite_checks_its_own_game_alone(
        self, run: TreeRun, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # mtg's table names its own key, gundam's names none of gundam's
        tables = {GameId.MTG: {_RARITY: 1.0}, GameId.GUNDAM: {_RARITY: 1.0}}
        monkeypatch.setattr(chunk_selections, "deck_key_groups_for", tables.__getitem__)

        built_staged_chain(builtin_game_suite_specs(GameId.MTG), run.context, "test")
        with pytest.raises(ValueError, match="gundam's key group"):
            built_staged_chain(
                builtin_game_suite_specs(GameId.GUNDAM), run.context, "test"
            )

    def test_no_shared_suites_has_none(self) -> None:
        suites = NO_SHARED_SUITES

        assert suites.every_card == EMPTY_CHAIN
        assert suites.game_suite(GameId.MTG) == EMPTY_CHAIN


class TestCompositionReorders:
    """Where a task mod's stage is above a later source's mod, stage
    order runs the later source's mod first."""

    def test_a_vector_task_runs_after_a_pointer_augmentation(
        self, run: TreeRun
    ) -> None:
        # Self-pair variants that dim, plus a game suite's masks: the
        # masks plan first, the dims edit after them
        variants = built_staged_chain(
            (SelectedEditSpec(RateSelectionSpec(0.5), DimEdit()),), run.context, "test"
        )
        suite = built_staged_chain(
            (SelectedEditSpec(RateSelectionSpec(0.5), MaskEdit()),), run.context, "test"
        )

        chain = variants.then(suite)

        assert chain.pointer_mods == suite.pointer_mods
        assert chain.vector_mods == variants.vector_mods

    def test_a_borrowed_chunk_of_a_masked_key_is_masked(self, run: TreeRun) -> None:
        keys = FixedKeys.of({GameId.MTG: ["rarity"]})
        task = built_staged_chain(
            (AbsentKeysSpec(keys), SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())),
            run.context,
            "test",
        )
        borrowing = built_staged_chain(
            (BorrowSpec(2, 2, BorrowSource.SAME_GAME),), run.context, "test"
        )

        bay = run.planned_staged(GameId.MTG, task.then(borrowing))

        # Every card shows rarity once, masked: a borrowed rarity chunk
        # falls under the subtree mask with the card's own
        cards = ~bay.absent.numpy()
        is_rarity = _real_slots_of(run, bay, "rarity")
        assert (is_rarity.sum(axis=1)[cards] == 1).all()
        assert (padded_ids(bay).numpy()[is_rarity] == _masked_id(run, "rarity")).all()

    def test_a_count_selected_edit_sees_the_borrowed_chunks(self, run: TreeRun) -> None:
        dim_every_chunk = built_staged_chain(
            (SelectedEditSpec(CountSelectionSpec(9, 9), DimEdit(0.5, 0.5)),),
            run.context,
            "test",
        )
        borrowing = built_staged_chain(
            (BorrowSpec(2, 2, BorrowSource.SAME_GAME),), run.context, "test"
        )

        bay = run.planned_staged(GameId.MTG, dim_every_chunk.then(borrowing))

        # Borrowing ran first, so the dim's selection holds the borrowed slots
        real = padded_weights(bay).numpy() > 0
        selected = padded_selections(bay)[0].numpy()
        assert (real.sum(axis=1) > 3).any()
        assert np.array_equal(selected, real)
