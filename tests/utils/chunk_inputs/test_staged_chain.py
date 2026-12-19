"""Tests for the stages: StagedChain, staged_chain_of and then,
OneChunkByChance, the built-in game suites, the golden test (a chain
already in stage order composes to the old flat chain, batch for batch)
and the reorders stage order brings."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from src.dojos.resident.chain_sources import ChainSources, composed_chain_of
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.utils.chunk_inputs import chunk_selections
from src.utils.chunk_inputs.card_assembler import CardAssembler, ChunkMod
from src.utils.chunk_inputs.chunk_edits import (
    DimEdit,
    MaskEdit,
    SelectedEditSpec,
)
from src.utils.chunk_inputs.chunk_mod_building import ChunkModContext, chain_of
from src.utils.chunk_inputs.chunk_selections import (
    CountSelection,
    DeckKeyGroupsSpec,
    FixedKeysSpec,
    OneChunkByChance,
    RateSelection,
)
from src.utils.chunk_inputs.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
    ShuffleChunks,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.fixed_keys import FixedKeys
from src.utils.chunk_inputs.mod_stage import ModStage
from src.utils.chunk_inputs.shared_suites import (
    EXTRA_MASK_CHANCE,
    SharedSuites,
    builtin_game_suite_specs,
)
from src.utils.chunk_inputs.staged_chain import (
    EMPTY_CHAIN,
    StagedChain,
    built_staged_chain,
    staged_chain_of,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

_RARITY = frozenset({"rarity"})

# Gundam held out; MTG's twelve cards split over the three tiers
_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))


@dataclass(frozen=True)
class _Mod:
    """A fake mod of a stage (never applied)."""

    stage: ModStage
    added_slots: int = 0
    draws_randomly: bool = False
    label: str = ""

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        raise AssertionError("never applied")


_SIZE = _Mod(ModStage.SIZE_CHANGING, added_slots=2, label="size")
_POINTER = _Mod(ModStage.POINTER, draws_randomly=True, label="pointer")
_VECTOR = _Mod(ModStage.VECTOR, label="vector")


class _Run:
    """Two games' X and a mod context."""

    def __init__(self, root: Path) -> None:
        files = two_games(root)
        self.tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in files.items()}, frozen_encoder(), CPU
        )
        snapshots = {g: f.card_snapshot for g, f in files.items()}
        self.context = ChunkModContext.of(self.tables, snapshots, _HOLDOUT, None)

    def assembled(
        self, mods: tuple[ChunkMod, ...], extra_slots: int, seed: int = 0
    ) -> ChunkBatch:
        """MTG's every card, assembled through mods."""
        rows = torch.arange(self.tables.chunks_of(GameId.MTG).card_count)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return CardAssembler(self.tables, extra_slots).assemble(
            GameId.MTG, rows, mods, generator
        )

    def key_id(self, key: str) -> int:
        return self.tables.registry.id_of(GameId.MTG, key)

    def masked_vector(self, key: str) -> torch.Tensor:
        chunks = self.tables.chunks_of(GameId.MTG)
        return chunks.table[int(chunks.masked_chunk_ids[self.key_id(key)])].float()


def _equal(a: ChunkBatch, b: ChunkBatch) -> bool:
    return (
        torch.equal(a.vectors, b.vectors)
        and torch.equal(a.weights, b.weights)
        and torch.equal(a.key_ids, b.key_ids)
    )


class TestStagedChain:
    def test_flat_runs_the_stages_in_order(self) -> None:
        chain = StagedChain((_SIZE,), (_POINTER,), (_VECTOR,))

        assert chain.flat == (_SIZE, _POINTER, _VECTOR)
        assert chain.added_slots == 2
        assert chain.draws_randomly

    def test_the_empty_chain(self) -> None:
        assert EMPTY_CHAIN.flat == ()
        assert EMPTY_CHAIN.added_slots == 0
        assert not EMPTY_CHAIN.draws_randomly

    def test_a_mod_in_another_stages_field_is_refused(self) -> None:
        with pytest.raises(ValueError, match="pointer_mods holds _Mod, a VECTOR"):
            StagedChain(pointer_mods=(_VECTOR,))

    def test_then_composes_stage_by_stage(self) -> None:
        first = StagedChain(pointer_mods=(_POINTER,), vector_mods=(_VECTOR,))
        second = StagedChain(size_mods=(_SIZE,), vector_mods=(_VECTOR,))

        assert first.then(second).flat == (_SIZE, _POINTER, _VECTOR, _VECTOR)
        assert first.then(EMPTY_CHAIN) == first
        assert EMPTY_CHAIN.then(first) == first


class TestStagedChainOf:
    def test_an_ordered_chain_keeps_its_order(self) -> None:
        mods = (_SIZE, _SIZE, _POINTER, _VECTOR, _VECTOR)
        assert staged_chain_of(mods).flat == mods

    def test_stages_may_be_skipped(self) -> None:
        assert staged_chain_of((_SIZE, _VECTOR)).flat == (_SIZE, _VECTOR)
        assert staged_chain_of(()) == EMPTY_CHAIN

    def test_an_out_of_order_chain_is_refused_not_reordered(self) -> None:
        with pytest.raises(
            ValueError, match=r"mod 2 .*SIZE_CHANGING.* follows a VECTOR"
        ):
            staged_chain_of((_POINTER, _VECTOR, _SIZE))

    def test_built_staged_chain_builds_then_stages(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context

        chain = built_staged_chain((BorrowSpec(1, 1), ShuffleChunks()), context)

        assert [mod.stage for mod in chain.flat] == [
            ModStage.SIZE_CHANGING,
            ModStage.POINTER,
        ]
        with pytest.raises(ValueError, match="stage order"):
            built_staged_chain((ShuffleChunks(), BorrowSpec(1, 1)), context)


class TestOneChunkByChance:
    @pytest.mark.parametrize("chance", [-0.1, 1.5])
    def test_a_chance_outside_0_1_is_refused(self, chance: float) -> None:
        with pytest.raises(ValueError, match="chance"):
            OneChunkByChance(chance)

    def test_chance_1_chooses_one_real_chunk_per_card(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).assembled((), extra_slots=2)
        generator = torch.Generator(device="cpu").manual_seed(0)

        chosen = OneChunkByChance(1.0).chosen(batch, GameId.MTG, generator)

        real = batch.weights > 0
        assert not (chosen & ~real).any()
        assert torch.equal(chosen.sum(dim=1), real.any(dim=1).long())

    def test_chance_0_chooses_nothing_and_draws_nothing(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).assembled((), extra_slots=0)
        generator = torch.Generator(device="cpu").manual_seed(0)

        chosen = OneChunkByChance(0.0).chosen(batch, GameId.MTG, generator)

        assert not chosen.any()
        assert not OneChunkByChance(0.0).draws_randomly
        assert OneChunkByChance(0.1).draws_randomly

    def test_the_chance_is_per_card(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        rows = torch.zeros(4000, dtype=torch.int64)
        batch = CardAssembler(run.tables, 0).assemble(
            GameId.MTG, rows, (), torch.Generator(device="cpu").manual_seed(0)
        )
        generator = torch.Generator(device="cpu").manual_seed(1)

        chosen = OneChunkByChance(0.25).chosen(batch, GameId.MTG, generator)

        hit_rate = chosen.any(dim=1).float().mean().item()
        assert hit_rate == pytest.approx(0.25, abs=0.03)


class TestBuiltinGameSuites:
    def test_a_deck_masked_game_masks_its_groups_then_one_more(self) -> None:
        assert builtin_game_suite_specs(GameId.MTG) == (
            SelectedEditSpec(DeckKeyGroupsSpec(frozenset({GameId.MTG})), MaskEdit()),
            SelectedEditSpec(OneChunkByChance(EXTRA_MASK_CHANCE), MaskEdit()),
        )

    def test_a_game_without_deck_masks_has_none(self) -> None:
        assert builtin_game_suite_specs(GameId.UNION_ARENA) == ()

    @pytest.mark.parametrize("game", [GameId.MTG, GameId.GUNDAM])
    def test_every_suite_edit_is_a_mask(self, game: GameId) -> None:
        # Masks only: the suite never borrows, so a held-out game may run it
        for spec in builtin_game_suite_specs(game):
            assert isinstance(spec, SelectedEditSpec)
            assert isinstance(spec.edit, MaskEdit)
            assert spec.edit.stage is ModStage.POINTER

    def test_a_working_suite_masks_its_games_deck_groups(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The fixture lacks the real tables' keys: a table over its own
        monkeypatch.setattr(
            chunk_selections, "deck_key_groups_for", lambda game: {_RARITY: 1.0}
        )
        run = _Run(tmp_path)

        chain = built_staged_chain(builtin_game_suite_specs(GameId.MTG), run.context)
        batch = run.assembled(chain.flat, 0)

        assert len(chain.pointer_mods) == 2
        assert chain.size_mods == chain.vector_mods == ()
        is_rarity = (batch.key_ids.long() == run.key_id("rarity")) & (batch.weights > 0)
        masked = run.masked_vector("rarity").expand(int(is_rarity.sum()), -1)
        assert is_rarity.any()
        assert torch.equal(batch.vectors[is_rarity], masked)

    def test_a_suite_checks_its_own_game_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # mtg's table names its own key, gundam's names none of gundam's
        tables = {GameId.MTG: {_RARITY: 1.0}, GameId.GUNDAM: {_RARITY: 1.0}}
        monkeypatch.setattr(chunk_selections, "deck_key_groups_for", tables.__getitem__)
        run = _Run(tmp_path)

        built_staged_chain(builtin_game_suite_specs(GameId.MTG), run.context)
        with pytest.raises(ValueError, match="gundam's key group"):
            built_staged_chain(builtin_game_suite_specs(GameId.GUNDAM), run.context)

    def test_none_has_no_suites(self) -> None:
        suites = SharedSuites.none()

        assert suites.every_card == EMPTY_CHAIN
        assert suites.game_suite(GameId.MTG) == EMPTY_CHAIN


class TestGoldenComposition:
    """Where every task stage is at or below every augmentation stage, the
    composed chain is the old flat chain (task, then augmentation), batch
    for batch."""

    @pytest.mark.parametrize("seed", [0, 1, 7])
    @pytest.mark.parametrize(
        "pair", ["fill_mask_then_dim", "empty_then_any", "borrow_then_mask"]
    )
    def test_ordered_chains_give_the_old_batches(
        self, tmp_path: Path, seed: int, pair: str
    ) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity"]})
        mask = SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())
        dims = (
            SelectedEditSpec(RateSelection(0.3), DimEdit(0.25, 0.75)),
            SelectedEditSpec(CountSelection(1, 2), DimEdit()),
        )
        task_specs, augmentation_specs = {
            # A metric dojo's fill and mask, then a vector augmentation
            "fill_mask_then_dim": ((AbsentKeysSpec(keys), mask), dims),
            # A deck dojo (no task mods), then a chain of every stage
            "empty_then_any": ((), (BorrowSpec(1, 1), ShuffleChunks()) + dims),
            # Stage-1 variants, then masks and dims
            "borrow_then_mask": ((BorrowSpec(1, 1),), (mask,) + dims),
        }[pair]
        task_mods = chain_of(task_specs, run.context)
        augmentation_mods = chain_of(augmentation_specs, run.context)
        sources = ChainSources(
            staged_chain_of(task_mods), staged_chain_of(augmentation_mods)
        )

        composed = composed_chain_of(sources, Split.TRAIN)
        extra = composed.added_slots
        old = run.assembled(task_mods + augmentation_mods, extra, seed)
        new = run.assembled(composed.flat, extra, seed)

        assert composed.flat == task_mods + augmentation_mods
        assert _equal(old, new)

    def test_scoring_splits_run_the_task_alone(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        task = built_staged_chain((ShuffleChunks(),), run.context)
        augmentation = built_staged_chain((BorrowSpec(1, 1),), run.context)
        sources = ChainSources(task, augmentation, augmentation, augmentation)

        for split in (Split.VALIDATION, Split.TEST):
            assert composed_chain_of(sources, split) == task


class TestBehaviourChanges:
    """Where a task mod's stage is above a later source's mod, stage
    order runs the later source's mod first: the reorders below."""

    def test_a_vector_task_runs_after_a_pointer_augmentation(
        self, tmp_path: Path
    ) -> None:
        # Self-pair variants that dim, plus a game suite's masks: once
        # (dim, mask), now (mask, dim), so the draws come in another order
        run = _Run(tmp_path)
        variants = built_staged_chain(
            (SelectedEditSpec(RateSelection(0.5), DimEdit()),), run.context
        )
        suite = built_staged_chain(
            (SelectedEditSpec(RateSelection(0.5), MaskEdit()),), run.context
        )

        chain = composed_chain_of(ChainSources(variants, game=suite), Split.TRAIN)

        assert chain.flat == suite.flat + variants.flat

    def test_masked_fields_fill_then_mask_matches_mask_then_fill(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity", "cost"]})
        mask = SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())
        old = chain_of((mask, AbsentKeysSpec(keys)), run.context)
        new = chain_of((AbsentKeysSpec(keys), mask), run.context)
        extra = old[1].added_slots

        assert _equal(run.assembled(old, extra), run.assembled(new, extra))
        assert staged_chain_of(new).flat == new

    def test_a_borrowed_chunk_of_a_masked_key_is_masked(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity"]})
        task = built_staged_chain(
            (AbsentKeysSpec(keys), SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())),
            run.context,
        )
        borrowing = built_staged_chain(
            (BorrowSpec(2, 2, BorrowSource.SAME_GAME),), run.context
        )
        chain = composed_chain_of(ChainSources(task, borrowing), Split.TRAIN)

        batch = run.assembled(chain.flat, chain.added_slots)

        is_rarity = (batch.key_ids.long() == run.key_id("rarity")) & (batch.weights > 0)
        # Some card borrowed a rarity chunk, and every rarity chunk is masked
        assert (is_rarity.sum(dim=1) > 1).any()
        masked = run.masked_vector("rarity").expand(int(is_rarity.sum()), -1)
        assert torch.equal(batch.vectors[is_rarity], masked)

    def test_a_count_selected_edit_sees_the_borrowed_chunks(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        dim_every_chunk = built_staged_chain(
            (SelectedEditSpec(CountSelection(9, 9), DimEdit(0.5, 0.5)),), run.context
        )
        borrowing = built_staged_chain(
            (BorrowSpec(2, 2, BorrowSource.SAME_GAME),), run.context
        )
        chain = composed_chain_of(ChainSources(dim_every_chunk, borrowing), Split.TRAIN)

        batch = run.assembled(chain.flat, chain.added_slots)

        # Borrowing ran first, so the edit dimmed the borrowed chunks too
        assert [mod.stage for mod in chain.flat] == [
            ModStage.SIZE_CHANGING,
            ModStage.VECTOR,
        ]
        real = batch.weights > 0
        assert real[:, -2:].any()
        assert torch.equal(
            batch.weights[real], torch.full_like(batch.weights[real], 0.5)
        )
