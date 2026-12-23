"""Tests for the chunk mod specs: ChunkModContext, the selection specs
and the key groups they build, the edit specs (the pointer edits' forms,
the vector edits' device edits), the slot mod specs' refusals and
randomness, and FixedKeys. The host forms' behaviour is in
test_stage_one.py and test_stage_two.py."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import FIELD_DEPTH
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.key_statistics_fit import fit_key_statistics
from src.utils.chunk_inputs.key_tree import KeyTree
from src.utils.chunk_mods.chunk_edits import (
    DimEdit,
    DropEdit,
    KeyMeanBlend,
    KeyMeanBlendSpec,
    KeyScaledNoise,
    KeyScaledNoiseSpec,
    MaskEdit,
    SelectedEditSpec,
)
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_selections import (
    CountSelectionSpec,
    DeckKeyGroupsSpec,
    FixedKeysSpec,
    RateSelectionSpec,
    key_group_selection_of,
)
from src.utils.chunk_mods.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
    ShuffleChunksSpec,
)
from src.utils.chunk_mods.deck_masks import deck_key_groups_for
from src.utils.chunk_mods.fixed_keys import FixedKeys, top_level_keys
from src.utils.chunk_mods.pointer_mod_forms import DropChunks, MaskChunks
from src.utils.chunk_mods.selection_forms import (
    CountSelection,
    RateSelection,
)
from src.utils.chunk_mods.slot_mod_forms import BorrowChunks
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.chunk_mods.vector_mods import VectorMod
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_mods.tree_run_fakes import TreeRun
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GameFiles,
    canonical_batch,
    two_games,
)

# Gundam held out; MTG's twelve cards split over the three tiers
_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))
_EVERY = RateSelection(1.0)


class _Run:
    """Two games' X and a context with fitted statistics."""

    def __init__(self, root: Path, kind: ChunkerKind = ChunkerKind.FIELD) -> None:
        self.files: dict[GameId, GameFiles] = two_games(root, kind)
        self.tables = ChunkTables.build(
            {g: f.chunk_snapshot for g, f in self.files.items()}, frozen_encoder(), CPU
        )
        self.card_snapshots = {g: f.card_snapshot for g, f in self.files.items()}
        self.statistics = fit_key_statistics(
            self.tables, self.card_snapshots, _HOLDOUT, 1e-3
        )
        self.context = ChunkModContext.of(
            self.tables, self.card_snapshots, _HOLDOUT, self.statistics
        )

    def bare(self) -> ChunkModContext:
        """The context without statistics."""
        return ChunkModContext.of(self.tables, self.card_snapshots, _HOLDOUT, None)

    def batch(self, game: GameId = GameId.MTG) -> ChunkBatch:
        rows = torch.arange(self.tables.chunks_of(game).card_count)
        snapshot = self.files[game].chunk_snapshot
        return canonical_batch(self.tables, snapshot, rows, FIELD_DEPTH)

    def key_id(self, key: str, game: GameId = GameId.MTG) -> int:
        return self.tables.registry.id_of(game, key)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _vector_mod(chain: StagedChain) -> VectorMod:
    """chain's one vector mod."""
    assert chain.size_mods == chain.pointer_mods == () and len(chain.vector_mods) == 1
    return chain.vector_mods[0]


class TestContext:
    def test_lending_rows_are_train_tier_host_rows_of_training_games(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)

        snapshot = run.card_snapshots[GameId.MTG]
        train = snapshot.tier_mask(_HOLDOUT, frozenset({CardTier.TRAIN}))
        rows = run.context.lending_rows[GameId.MTG]
        assert set(run.context.lending_rows) == {GameId.MTG}
        assert isinstance(rows, np.ndarray) and rows.dtype == np.int64
        assert rows.tolist() == [row for row, is_train in enumerate(train) if is_train]

    def test_statistics_of_another_holdout_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        other = HoldoutSpec(4, (8, 1, 1), frozenset({GameId.GUNDAM}))

        with pytest.raises(ValueError, match="another holdout"):
            ChunkModContext.of(run.tables, run.card_snapshots, other, run.statistics)

    def test_no_statistics_is_allowed(self, tmp_path: Path) -> None:
        assert _Run(tmp_path).bare().statistics is None


class TestSelectionSpecs:
    def test_rate_and_count_build_their_host_forms(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context

        assert RateSelectionSpec(0.5).built(context) == RateSelection(0.5)
        assert CountSelectionSpec(1, 2).built(context) == CountSelection(1, 2)

    def test_a_rate_outside_0_1_is_refused(self) -> None:
        with pytest.raises(ValueError, match="rate"):
            RateSelectionSpec(1.5)

    def test_low_above_high_is_refused(self) -> None:
        with pytest.raises(ValueError, match="low <= high"):
            CountSelectionSpec(3, 2)

    @pytest.mark.parametrize(
        "selection, expected",
        [
            (RateSelectionSpec(0.0), False),
            (RateSelectionSpec(1.0), False),
            (RateSelectionSpec(0.5), True),
            (CountSelectionSpec(0, 0), False),
            (CountSelectionSpec(1, 1), True),
        ],
    )
    def test_randomness(
        self,
        tmp_path: Path,
        selection: RateSelectionSpec | CountSelectionSpec,
        expected: bool,
    ) -> None:
        assert selection.built(_Run(tmp_path).context).draws_randomly is expected


class TestKeyGroups:
    def test_groups_are_ordered_by_name_with_cumulative_chances(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        groups = {frozenset({"rarity"}): 0.75, frozenset({"cost"}): 0.25}

        selection = key_group_selection_of(
            run.tables.registry, run.tables.key_tree, {GameId.MTG: groups}
        )

        mtg = selection.groups[GameId.MTG]
        # cost sorts before rarity
        assert mtg.cumulative.tolist() == [0.25, 1.0]
        assert mtg.targets[0, run.key_id("cost")] == run.key_id("cost")
        assert mtg.targets[1, run.key_id("rarity")] == run.key_id("rarity")
        assert mtg.targets[0, run.key_id("rarity")] == KeyRegistry.NO_KEY

    def test_the_empty_group_chooses_nothing_and_no_groups_no_game(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)

        selection = key_group_selection_of(
            run.tables.registry,
            run.tables.key_tree,
            {GameId.MTG: {frozenset(): 1.0}, GameId.GUNDAM: {}},
        )

        assert set(selection.groups) == {GameId.MTG}
        assert (selection.groups[GameId.MTG].targets == KeyRegistry.NO_KEY).all()

    def test_a_group_naming_some_keys_keeps_those(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        selection = key_group_selection_of(
            run.tables.registry,
            run.tables.key_tree,
            {GameId.MTG: {frozenset({"name", "gone"}): 1.0}},
        )

        targets = selection.groups[GameId.MTG].targets[0]
        assert np.flatnonzero(targets).tolist() == [run.key_id("name")]

    def test_a_group_naming_no_key_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        with pytest.raises(ValueError, match="names no key"):
            key_group_selection_of(
                run.tables.registry,
                run.tables.key_tree,
                {GameId.MTG: {frozenset({"gone"}): 1.0}},
            )

    def test_chances_not_summing_to_1_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        with pytest.raises(ValueError, match="sum to 1"):
            key_group_selection_of(
                run.tables.registry,
                run.tables.key_tree,
                {GameId.MTG: {frozenset({"name"}): 0.5}},
            )

    def test_deck_groups_for_a_whole_card_run_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, ChunkerKind.WHOLE_CARD)
        with pytest.raises(ValueError, match="names no key"):
            DeckKeyGroupsSpec().built(run.context)

    def test_key_groups_are_random_only_with_a_choice(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        registry, tree = run.tables.registry, run.tables.key_tree
        certain = key_group_selection_of(
            registry, tree, {GameId.MTG: {frozenset({"cost"}): 1.0}}
        )
        choice = key_group_selection_of(
            registry, tree, {GameId.MTG: {frozenset({"cost"}): 0.5, frozenset(): 0.5}}
        )

        assert not certain.draws_randomly
        assert choice.draws_randomly


class TestDeckKeyGroups:
    def test_the_deck_tables_build_over_a_registry_of_their_keys(self) -> None:
        names = [(GameId.MTG, key) for key in ("colors", "legalities", "name", "set")]
        names += [(GameId.GUNDAM, key) for key in ("color", "name", "traits")]
        registry = KeyRegistry(names)
        # Every key top-level
        tree = KeyTree(np.zeros(len(registry), dtype=np.int32))

        selection = key_group_selection_of(
            registry,
            tree,
            {
                GameId.MTG: deck_key_groups_for(GameId.MTG),
                GameId.GUNDAM: deck_key_groups_for(GameId.GUNDAM),
            },
        )

        assert set(selection.groups) == {GameId.MTG, GameId.GUNDAM}
        assert selection.groups[GameId.MTG].targets.shape == (5, len(registry))


class TestPointerEdits:
    def test_drop_is_a_drop_over_its_selection(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context

        chain = DropEdit().staged_over(_EVERY, context)

        assert chain.vector_mods == chain.size_mods == ()
        (mod,) = chain.pointer_mods
        assert isinstance(mod, DropChunks) and mod.selection == _EVERY

    def test_mask_under_a_slot_selection_is_a_slot_mask(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context

        (mod,) = MaskEdit().staged_over(_EVERY, context).pointer_mods

        assert isinstance(mod, MaskChunks) and mod.selection == _EVERY

    @pytest.mark.parametrize(
        "selection, expected",
        [
            (RateSelectionSpec(1.0), False),
            (RateSelectionSpec(0.5), True),
            (CountSelectionSpec(0, 0), False),
        ],
    )
    def test_a_pointer_edit_is_random_as_its_selection(
        self,
        tmp_path: Path,
        selection: RateSelectionSpec | CountSelectionSpec,
        expected: bool,
    ) -> None:
        context = _Run(tmp_path).context
        for edit in (DropEdit(), MaskEdit()):
            chain = SelectedEditSpec(selection, edit).staged(context)
            assert chain.draws_randomly is expected


class TestVectorEdits:
    def test_dim_scales_selected_weights_within_bounds(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).batch()
        selected = batch.weights > 0

        dimmed = DimEdit(0.25, 0.75).edited_where(batch, selected, _generator())

        kept = dimmed.weights[selected]
        assert bool(((kept >= 0.25) & (kept <= 0.75)).all())
        assert torch.equal(dimmed.weights[~selected], batch.weights[~selected])
        assert torch.equal(batch.weights, selected.float())  # input untouched

    @pytest.mark.parametrize("low, high", [(0.0, 0.5), (0.5, 1.0), (0.6, 0.4)])
    def test_dim_bounds_outside_0_1_are_refused(self, low: float, high: float) -> None:
        with pytest.raises(ValueError, match="dim needs"):
            DimEdit(low, high)

    def test_dim_is_its_own_vector_edit(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context
        dim = DimEdit()

        mod = _vector_mod(SelectedEditSpec(RateSelectionSpec(0.5), dim).staged(context))

        assert mod.edit is dim
        assert mod.selection == RateSelection(0.5)

    def test_blend_at_1_is_the_key_mean(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        blend = _vector_mod(KeyMeanBlendSpec(1.0, 1.0).staged_over(_EVERY, run.context))

        blended = blend.edit.edited_where(batch, batch.weights > 0, _generator())

        rarity = batch.key_ids.long() == run.key_id("rarity")
        expected = run.statistics.means[(GameId.MTG, "rarity")]
        assert torch.allclose(blended.vectors[rarity], expected.expand(12, -1))

    def test_blend_centres_are_the_normalizations(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        edit = _vector_mod(KeyMeanBlendSpec().staged_over(_EVERY, run.context)).edit

        normalization = KeyNormalization.from_statistics(
            run.statistics, run.tables.registry, UnseenKeyPolicy.GLOBAL_FALLBACK
        )
        assert isinstance(edit, KeyMeanBlend)
        assert torch.equal(edit.centres, normalization.centres)

    def test_blend_without_statistics_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="blend needs"):
            KeyMeanBlendSpec().staged_over(_EVERY, _Run(tmp_path).bare())

    def test_noise_moves_only_selected_slots_by_the_key_scale(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        selected = batch.key_ids.long() == run.key_id("name")
        edit = _vector_mod(
            KeyScaledNoiseSpec(0.5).staged_over(_EVERY, run.context)
        ).edit

        noisy = edit.edited_where(batch, selected, _generator())

        assert torch.equal(noisy.vectors[~selected], batch.vectors[~selected])
        moved = (noisy.vectors[selected] - batch.vectors[selected]).abs()
        assert bool((moved > 0).any())
        scale = run.statistics.scales.per_key[(GameId.MTG, "name")]  # type: ignore[union-attr]
        assert isinstance(edit, KeyScaledNoise)
        assert torch.equal(edit.scales[run.key_id("name")], scale)

    def test_noise_without_statistics_is_absolute(self, tmp_path: Path) -> None:
        bare = _Run(tmp_path).bare()

        edit = _vector_mod(KeyScaledNoiseSpec().staged_over(_EVERY, bare)).edit

        assert isinstance(edit, KeyScaledNoise)
        assert torch.equal(edit.scales, torch.ones_like(edit.scales))

    def test_a_non_positive_noise_std_is_refused(self) -> None:
        with pytest.raises(ValueError, match="std"):
            KeyScaledNoiseSpec(0.0)

    def test_equal_specs_build_equal_edits(self, tmp_path: Path) -> None:
        context = _Run(tmp_path).context
        first = _vector_mod(KeyMeanBlendSpec().staged_over(_EVERY, context)).edit
        second = _vector_mod(KeyMeanBlendSpec().staged_over(_EVERY, context)).edit

        assert first == second and hash(first) == hash(second)
        assert (
            first
            != _vector_mod(KeyMeanBlendSpec(0.5, 0.5).staged_over(_EVERY, context)).edit
        )

    def test_an_edit_is_reproducible_per_seed(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).batch()
        selected = batch.weights > 0

        first = DimEdit().edited_where(batch, selected, _generator(3))
        second = DimEdit().edited_where(batch, selected, _generator(3))

        assert torch.equal(first.weights, second.weights)

    @pytest.mark.parametrize(
        "selection, edit, expected",
        [
            (RateSelectionSpec(0.0), DimEdit(), True),
            (RateSelectionSpec(1.0), DimEdit(0.5, 0.5), False),
            (RateSelectionSpec(1.0), KeyMeanBlendSpec(1.0, 1.0), False),
            (RateSelectionSpec(1.0), KeyMeanBlendSpec(0.0, 1.0), True),
            (RateSelectionSpec(1.0), KeyScaledNoiseSpec(0.1), True),
        ],
    )
    def test_a_vector_mod_is_random_if_either_part_is(
        self,
        tmp_path: Path,
        selection: RateSelectionSpec,
        edit: DimEdit | KeyMeanBlendSpec | KeyScaledNoiseSpec,
        expected: bool,
    ) -> None:
        context = _Run(tmp_path).context
        chain = SelectedEditSpec(selection, edit).staged(context)
        assert chain.draws_randomly is expected


class TestSlotModSpecs:
    def test_shuffle_draws_randomly(self, tmp_path: Path) -> None:
        assert ShuffleChunksSpec().staged(_Run(tmp_path).context).draws_randomly

    def test_borrow_builds_its_host_form(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        (borrow,) = BorrowSpec(1, 3).staged(run.context).size_mods

        assert isinstance(borrow, BorrowChunks)
        assert (borrow.low, borrow.high) == (1, 3)
        assert borrow.max_added(GameId.MTG) == 3
        assert borrow.draws_randomly
        # Gundam is held out, so only MTG lends, to itself alone
        assert dict(borrow.lenders) == {GameId.MTG: (GameId.MTG,)}

    def test_any_game_borrowing_lends_to_every_game(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        (borrow,) = (
            BorrowSpec(1, 1, BorrowSource.ANY_GAME).staged(run.context).size_mods
        )

        assert isinstance(borrow, BorrowChunks)
        assert dict(borrow.lenders) == {
            GameId.MTG: (GameId.MTG,),
            GameId.GUNDAM: (GameId.MTG,),
        }

    def test_borrow_without_a_lending_game_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        context = ChunkModContext(run.tables, None, {})

        with pytest.raises(ValueError, match="borrow needs a game with TRAIN-tier"):
            BorrowSpec().staged(context)

    @pytest.mark.parametrize("low, high", [(2, 1), (0, 0), (-1, 1)])
    def test_bad_counts_are_refused(self, low: int, high: int) -> None:
        with pytest.raises(ValueError, match="borrow needs"):
            BorrowSpec(low, high)

    def test_absent_key_fill_is_fixed_and_counts_its_keys(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        (fill,) = AbsentKeysSpec(_AP).staged(run.context).size_mods

        assert not fill.draws_randomly
        assert fill.max_added(GameId.GUNDAM) == 1
        assert fill.max_added(GameId.MTG) == 0


_AP = FixedKeys.of({GameId.GUNDAM: ["ap"]})


class TestFixedKeys:
    def test_run_games_are_the_named_games_the_run_holds_in_order(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of(
            {GameId.POKEMON: ["hp"], GameId.MTG: ["rarity"], GameId.GUNDAM: ["ap"]}
        )

        assert keys.run_games(run.tables) == (GameId.GUNDAM, GameId.MTG)

    def test_keys_are_sorted_hashable_and_strict(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity", "cost"], GameId.GUNDAM: ["ap"]})

        assert hash(keys) == hash(
            FixedKeys.of({GameId.GUNDAM: {"ap"}, GameId.MTG: {"cost", "rarity"}})
        )
        ids = keys.key_ids(run.tables, GameId.MTG)
        assert isinstance(ids, np.ndarray)
        assert ids.tolist() == sorted([run.key_id("cost"), run.key_id("rarity")])
        with pytest.raises(ValueError, match=r"no maskable key \['colour'\]"):
            FixedKeys.of({GameId.MTG: ["cost", "colour"]}).key_ids(
                run.tables, GameId.MTG
            )

    @pytest.mark.parametrize(
        "kind, masked",
        [(ChunkerKind.TREE, "attacks[*].cost"), (ChunkerKind.FIELD, "attacks")],
    )
    def test_a_nested_path_masks_the_deepest_key_the_run_holds(
        self, tmp_path: Path, kind: ChunkerKind, masked: str
    ) -> None:
        run = TreeRun(tmp_path, kind, nested=True)
        keys = FixedKeys.of_paths({GameId.POKEMON: [("attacks", 0, "cost"), ("hp",)]})

        ids = keys.key_ids(run.tables, GameId.POKEMON)

        expected = [run.key_id(GameId.POKEMON, key) for key in (masked, "hp")]
        assert ids.tolist() == sorted(expected)

    def test_two_paths_on_one_key_give_it_once(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path, ChunkerKind.FIELD, nested=True)
        keys = FixedKeys.of_paths(
            {GameId.POKEMON: [("attacks", 0, "cost"), ("attacks", 1, "name")]}
        )

        ids = keys.key_ids(run.tables, GameId.POKEMON)

        assert ids.tolist() == [run.key_id(GameId.POKEMON, "attacks")]

    def test_a_renamed_nested_step_falls_back_to_its_ancestor(
        self, tmp_path: Path
    ) -> None:
        run = TreeRun(tmp_path)
        keys = FixedKeys.of_paths({GameId.POKEMON: [("attacks", 0, "costs")]})

        ids = keys.key_ids(run.tables, GameId.POKEMON)

        assert ids.tolist() == [run.key_id(GameId.POKEMON, "attacks[*]")]

    def test_a_field_under_another_is_dropped(self) -> None:
        keys = FixedKeys.of_paths(
            {GameId.POKEMON: [("attacks", 0, "cost"), ("attacks",), ("hp",)]}
        )

        assert keys.lineages_of(GameId.POKEMON) == {("attacks",), ("hp",)}

    def test_a_lineage_with_no_maskable_key_is_named(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        keys = FixedKeys.of_paths({GameId.POKEMON: [("moves", 0, "cost")]})

        with pytest.raises(
            ValueError, match=r"no maskable key \['moves\[\*\]\.cost'\]"
        ):
            keys.key_ids(run.tables, GameId.POKEMON)

    def test_a_malformed_lineage_is_refused(self) -> None:
        with pytest.raises(ValueError, match="not a key lineage"):
            FixedKeys(((GameId.MTG, frozenset({()})),))
        with pytest.raises(ValueError, match="not a key lineage"):
            FixedKeys(((GameId.MTG, frozenset({"rarity"})),))  # type: ignore[arg-type]

    def test_empty_keys_are_refused(self) -> None:
        with pytest.raises(ValueError, match="no game"):
            FixedKeys.of({})
        with pytest.raises(ValueError, match="mtg are empty"):
            FixedKeys.of({GameId.MTG: []})

    def test_top_level_keys_refuse_an_index_first(self) -> None:
        assert top_level_keys([("attacks", 0, "cost"), ("name",)]) == {
            "attacks",
            "name",
        }
        with pytest.raises(ValueError, match="key name"):
            top_level_keys([(0, "cost")])

    def test_a_whole_card_run_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, ChunkerKind.WHOLE_CARD)
        with pytest.raises(ValueError, match="no maskable key"):
            FixedKeysSpec(_AP).built(run.context)
        with pytest.raises(ValueError, match="no maskable key"):
            AbsentKeysSpec(_AP).staged(run.context)

    def test_fixed_keys_are_one_certain_group_of_their_keys(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)

        selection = FixedKeysSpec(_AP).built(run.context)

        ap = run.key_id("ap", GameId.GUNDAM)
        gundam = selection.groups[GameId.GUNDAM]
        assert set(selection.groups) == {GameId.GUNDAM}
        assert gundam.cumulative.tolist() == [1.0]
        assert np.flatnonzero(gundam.targets[0]).tolist() == [ap]
        assert not selection.draws_randomly
