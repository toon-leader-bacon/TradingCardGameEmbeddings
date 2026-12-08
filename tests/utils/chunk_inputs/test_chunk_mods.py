"""Tests for the chunk mods: ChunkModContext and chain_of, the
selections, the edits and the slot mods (shuffle, borrow)."""

from pathlib import Path

import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.utils.chunk_inputs.deck_masks import deck_key_groups_for
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_registry import KeyRegistry
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec
from src.utils.chunk_inputs.card_assembler import CardAssembler
from src.utils.chunk_inputs.chunk_edits import (
    DimEdit,
    DropEdit,
    KeyMeanBlendSpec,
    KeyScaledNoiseSpec,
    MaskEdit,
    SelectedEdit,
    SelectedEditSpec,
)
from src.utils.chunk_inputs.chunk_mod_building import ChunkModContext, chain_of
from src.utils.chunk_inputs.chunk_selections import (
    CountSelection,
    DeckKeyGroupsSpec,
    FixedKeysSpec,
    KeyGroupSelection,
    RateSelection,
)
from src.utils.chunk_inputs.chunk_slot_mods import (
    AbsentKeysSpec,
    BorrowSource,
    BorrowSpec,
    ShuffleChunks,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.fixed_keys import FixedKeys, top_level_keys
from src.utils.chunk_inputs.key_statistics_fit import fit_key_statistics
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import GameFiles, two_games

# Gundam held out; MTG's twelve cards split over the three tiers
_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))


class _Run:
    """Two games' X, a context with fitted statistics, and an assembler."""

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

    def batch(self, game: GameId = GameId.MTG, extra_slots: int = 0) -> ChunkBatch:
        rows = torch.arange(self.tables.chunks_of(game).card_count)
        return CardAssembler(self.tables, extra_slots).assemble(
            game, rows, (), _generator()
        )

    def key_id(self, key: str, game: GameId = GameId.MTG) -> int:
        return self.tables.registry.id_of(game, key)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _all(batch: ChunkBatch) -> torch.Tensor:
    return batch.weights > 0


class TestContext:
    def test_lending_rows_are_train_tier_rows_of_training_games(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)

        snapshot = run.card_snapshots[GameId.MTG]
        train = snapshot.tier_mask(_HOLDOUT, frozenset({CardTier.TRAIN}))
        assert set(run.context.lending_rows) == {GameId.MTG}
        assert run.context.lending_rows[GameId.MTG].tolist() == [
            row for row, is_train in enumerate(train) if is_train
        ]

    def test_statistics_of_another_holdout_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        other = HoldoutSpec(4, (8, 1, 1), frozenset({GameId.GUNDAM}))

        with pytest.raises(ValueError, match="another holdout"):
            ChunkModContext.of(run.tables, run.card_snapshots, other, run.statistics)

    def test_no_statistics_is_allowed(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        context = ChunkModContext.of(run.tables, run.card_snapshots, _HOLDOUT, None)

        assert context.statistics is None


class TestChainOf:
    def test_builds_each_spec_in_order(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        specs = (SelectedEditSpec(RateSelection(0.5), DropEdit()), ShuffleChunks())

        mods = chain_of(specs, run.context)

        assert isinstance(mods[0], SelectedEdit)
        assert mods[1] is specs[1]
        assert chain_of((), run.context) == ()

    def test_a_failing_spec_is_named_by_index(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        bare = ChunkModContext.of(run.tables, run.card_snapshots, _HOLDOUT, None)
        specs = (
            ShuffleChunks(),
            SelectedEditSpec(RateSelection(1), KeyMeanBlendSpec()),
        )

        with pytest.raises(ValueError, match="chunk mod 1: blend needs"):
            chain_of(specs, bare)


class TestRateSelection:
    @pytest.mark.parametrize("rate", [0.0, 1.0])
    def test_bounds_choose_none_or_every_real_chunk(
        self, tmp_path: Path, rate: float
    ) -> None:
        batch = _Run(tmp_path).batch(GameId.GUNDAM, extra_slots=2)

        chosen = RateSelection(rate).chosen(batch, GameId.GUNDAM, _generator())

        expected = _all(batch) if rate else torch.zeros_like(_all(batch))
        assert torch.equal(chosen, expected)

    def test_a_rate_outside_0_1_is_refused(self) -> None:
        with pytest.raises(ValueError, match="rate"):
            RateSelection(1.5)


class TestCountSelection:
    def test_each_card_gets_its_count_of_real_chunks(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).batch(GameId.GUNDAM, extra_slots=2)

        chosen = CountSelection(2, 2).chosen(batch, GameId.GUNDAM, _generator())

        real = _all(batch)
        assert not (chosen & ~real).any()
        # Two per card, or all of a card's real chunks when it has fewer
        assert torch.equal(chosen.sum(dim=1), real.sum(dim=1).clamp_max(2))

    def test_draws_vary_with_the_generator(self, tmp_path: Path) -> None:
        batch = _Run(tmp_path).batch()
        draws = {
            tuple(
                CountSelection(1, 1)
                .chosen(batch, GameId.MTG, _generator(seed))
                .flatten()
                .tolist()
            )
            for seed in range(5)
        }
        assert len(draws) > 1

    def test_low_above_high_is_refused(self) -> None:
        with pytest.raises(ValueError, match="low <= high"):
            CountSelection(3, 2)


class TestKeyGroupSelection:
    def test_a_certain_group_chooses_its_keys(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        selection = KeyGroupSelection.of(
            run.tables.registry, {GameId.MTG: {frozenset({"rarity", "cost"}): 1.0}}, CPU
        )

        chosen = selection.chosen(batch, GameId.MTG, _generator())

        keys = batch.key_ids.long()
        in_group = (keys == run.key_id("rarity")) | (keys == run.key_id("cost"))
        assert torch.equal(chosen, in_group & _all(batch))

    def test_the_empty_group_and_unknown_games_choose_nothing(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        selection = KeyGroupSelection.of(
            run.tables.registry, {GameId.MTG: {frozenset(): 1.0}}, CPU
        )

        assert not selection.chosen(batch, GameId.MTG, _generator()).any()
        gundam = run.batch(GameId.GUNDAM)
        assert not selection.chosen(gundam, GameId.GUNDAM, _generator()).any()

    def test_groups_are_drawn_by_their_chances(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        rows = torch.zeros(4000, dtype=torch.int64)  # card 0 has every key
        batch = CardAssembler(run.tables, 0).assemble(
            GameId.MTG, rows, (), _generator()
        )
        selection = KeyGroupSelection.of(
            run.tables.registry,
            {GameId.MTG: {frozenset({"name"}): 0.25, frozenset(): 0.75}},
            CPU,
        )

        chosen = selection.chosen(batch, GameId.MTG, _generator())

        share = chosen.any(dim=1).float().mean().item()
        assert share == pytest.approx(0.25, abs=0.03)

    def test_a_group_naming_some_keys_keeps_those(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        selection = KeyGroupSelection.of(
            run.tables.registry, {GameId.MTG: {frozenset({"name", "gone"}): 1.0}}, CPU
        )

        chosen = selection.chosen(run.batch(), GameId.MTG, _generator())

        assert chosen.sum().item() == 12  # every card's name

    def test_a_group_naming_no_key_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        with pytest.raises(ValueError, match="names no key"):
            KeyGroupSelection.of(
                run.tables.registry, {GameId.MTG: {frozenset({"gone"}): 1.0}}, CPU
            )

    def test_chances_not_summing_to_1_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        with pytest.raises(ValueError, match="sum to 1"):
            KeyGroupSelection.of(
                run.tables.registry, {GameId.MTG: {frozenset({"name"}): 0.5}}, CPU
            )

    def test_deck_groups_for_a_whole_card_run_are_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, ChunkerKind.WHOLE_CARD)
        with pytest.raises(ValueError, match="names no key"):
            DeckKeyGroupsSpec().built(run.context)


class TestDeckKeyGroups:
    def test_the_deck_tables_build_over_a_registry_of_their_keys(self) -> None:
        names = [(GameId.MTG, key) for key in ("colors", "legalities", "name", "set")]
        names += [(GameId.GUNDAM, key) for key in ("color", "name", "traits")]
        registry = KeyRegistry(names)

        selection = KeyGroupSelection.of(
            registry,
            {
                GameId.MTG: deck_key_groups_for(GameId.MTG),
                GameId.GUNDAM: deck_key_groups_for(GameId.GUNDAM),
            },
            CPU,
        )

        assert set(selection.groups) == {GameId.MTG, GameId.GUNDAM}
        assert selection.groups[GameId.MTG].members.shape == (5, len(registry))


class TestEdits:
    def test_drop_zeroes_only_chosen_weights(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        chosen = batch.key_ids.long() == run.key_id("name")

        dropped = DropEdit().edited(batch, chosen, GameId.MTG, run.tables, _generator())

        assert torch.equal(dropped.weights, batch.weights.masked_fill(chosen, 0.0))
        assert dropped.vectors is batch.vectors

    def test_dim_scales_chosen_weights_within_bounds(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        chosen = _all(batch)

        dimmed = DimEdit(0.25, 0.75).edited(
            batch, chosen, GameId.MTG, run.tables, _generator()
        )

        kept = dimmed.weights[chosen]
        assert bool(((kept >= 0.25) & (kept <= 0.75)).all())
        assert torch.equal(batch.weights, chosen.float())  # input untouched

    @pytest.mark.parametrize("low, high", [(0.0, 0.5), (0.5, 1.0), (0.6, 0.4)])
    def test_dim_bounds_outside_0_1_are_refused(self, low: float, high: float) -> None:
        with pytest.raises(ValueError, match="dim needs"):
            DimEdit(low, high)

    def test_mask_swaps_in_the_keys_masked_chunk(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        chunks = run.tables.chunks_of(GameId.MTG)
        cost = run.key_id("cost")
        chosen = batch.key_ids.long() == cost

        masked = MaskEdit().edited(batch, chosen, GameId.MTG, run.tables, _generator())

        mask_vector = chunks.table[int(chunks.masked_chunk_ids[cost])].float()
        assert torch.equal(masked.vectors[chosen], mask_vector.expand(12, -1))
        assert torch.equal(masked.vectors[~chosen], batch.vectors[~chosen])
        assert torch.equal(masked.key_ids, batch.key_ids)

    def test_mask_leaves_keys_the_game_cannot_mask(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, ChunkerKind.WHOLE_CARD)
        batch = run.batch()

        masked = MaskEdit().edited(
            batch, _all(batch), GameId.MTG, run.tables, _generator()
        )

        assert torch.equal(masked.vectors, batch.vectors)

    def test_blend_at_1_is_the_key_mean(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        chosen = _all(batch)
        blend = KeyMeanBlendSpec(1.0, 1.0).built(run.context)

        blended = blend.edited(batch, chosen, GameId.MTG, run.tables, _generator())

        rarity = batch.key_ids.long() == run.key_id("rarity")
        expected = run.statistics.means[(GameId.MTG, "rarity")]
        assert torch.allclose(blended.vectors[rarity], expected.expand(12, -1))

    def test_blend_centres_are_the_normalizations(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)

        blend = KeyMeanBlendSpec().built(run.context)

        normalization = KeyNormalization.from_statistics(
            run.statistics, run.tables.registry, UnseenKeyPolicy.GLOBAL_FALLBACK
        )
        assert torch.equal(blend.centres, normalization.centres)

    def test_blend_without_statistics_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        bare = ChunkModContext.of(run.tables, run.card_snapshots, _HOLDOUT, None)
        with pytest.raises(ValueError, match="blend needs"):
            KeyMeanBlendSpec().built(bare)

    def test_noise_moves_only_chosen_chunks_by_the_key_scale(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        chosen = batch.key_ids.long() == run.key_id("name")
        noise = KeyScaledNoiseSpec(0.5).built(run.context)

        noisy = noise.edited(batch, chosen, GameId.MTG, run.tables, _generator())

        assert torch.equal(noisy.vectors[~chosen], batch.vectors[~chosen])
        moved = (noisy.vectors[chosen] - batch.vectors[chosen]).abs()
        assert bool((moved > 0).any())
        scale = run.statistics.scales.per_key[(GameId.MTG, "name")]  # type: ignore[union-attr]
        assert torch.equal(noise.scales[run.key_id("name")], scale)

    def test_noise_without_statistics_is_absolute(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        bare = ChunkModContext.of(run.tables, run.card_snapshots, _HOLDOUT, None)

        noise = KeyScaledNoiseSpec().built(bare)

        assert torch.equal(noise.scales, torch.ones_like(noise.scales))

    def test_a_non_positive_noise_std_is_refused(self) -> None:
        with pytest.raises(ValueError, match="std"):
            KeyScaledNoiseSpec(0.0)

    def test_selected_edit_is_reproducible_per_seed(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch()
        mod = SelectedEditSpec(RateSelection(0.5), DimEdit()).built(run.context)

        first = mod.applied_to(batch, GameId.MTG, run.tables, _generator(3))
        second = mod.applied_to(batch, GameId.MTG, run.tables, _generator(3))

        assert torch.equal(first.weights, second.weights)


class TestShuffle:
    def test_each_card_keeps_its_chunks_in_another_order(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch(extra_slots=2)

        shuffled = ShuffleChunks().applied_to(
            batch, GameId.MTG, run.tables, _generator()
        )

        for card in range(batch.card_count):
            before = sorted(batch.vectors[card].sum(dim=1).tolist())
            after = sorted(shuffled.vectors[card].sum(dim=1).tolist())
            assert before == after
        assert torch.equal(shuffled.weights.sum(1), batch.weights.sum(1))
        assert not torch.equal(shuffled.weights, batch.weights)


class TestBorrow:
    def test_fills_free_slots_with_lent_chunks(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = _full_cards(run, extra_slots=2)
        mod = BorrowSpec(2, 2).built(run.context)

        borrowed = mod.applied_to(batch, GameId.MTG, run.tables, _generator())

        # The full cards have 3 chunks; both extra slots now hold one
        assert torch.equal(borrowed.weights, torch.ones(12, 5))
        assert torch.equal(borrowed.vectors[:, :3], batch.vectors[:, :3])
        lent = _lent_vectors(run, GameId.MTG)
        for vector in borrowed.vectors[:, 3:].reshape(-1, borrowed.width):
            assert any(torch.equal(vector, row) for row in lent)

    def test_lends_only_train_tier_chunks(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        rows = torch.zeros(500, dtype=torch.int64)
        batch = CardAssembler(run.tables, 1).assemble(
            GameId.MTG, rows, (), _generator()
        )
        mod = BorrowSpec(1, 1, BorrowSource.ANY_GAME).built(run.context)

        borrowed = mod.applied_to(batch, GameId.MTG, run.tables, _generator())

        # Gundam is held out, so every chunk comes from MTG's TRAIN tier
        lent = _lent_vectors(run, GameId.MTG)
        names = {tuple(v.tolist()) for v in lent}
        assert {tuple(v.tolist()) for v in borrowed.vectors[:, 3]} <= names

    def test_no_free_slot_changes_nothing(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = _full_cards(run, extra_slots=0)

        borrowed = (
            BorrowSpec()
            .built(run.context)
            .applied_to(batch, GameId.MTG, run.tables, _generator())
        )

        assert torch.equal(borrowed.vectors, batch.vectors)
        assert torch.equal(borrowed.weights, batch.weights)

    def test_a_held_out_game_lends_nothing(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        mod = BorrowSpec().built(run.context)

        with pytest.raises(ValueError, match="gundam lends no chunks"):
            mod.applied_to(
                run.batch(GameId.GUNDAM, 2), GameId.GUNDAM, run.tables, _generator()
            )

    def test_a_card_with_no_chunk_lends_nothing(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        chunks = run.tables.chunks_of(GameId.GUNDAM)
        empty = (chunks.card_chunks == chunks.pad_row).all(dim=1)
        empty_card = torch.nonzero(empty).flatten()
        assert empty_card.numel() >= 1
        context = ChunkModContext(run.tables, None, {GameId.GUNDAM: empty_card})
        batch = run.batch(GameId.GUNDAM, extra_slots=2)

        borrowed = (
            BorrowSpec(2, 2)
            .built(context)
            .applied_to(batch, GameId.GUNDAM, run.tables, _generator())
        )

        assert torch.equal(borrowed.weights, batch.weights)

    @pytest.mark.parametrize("low, high", [(2, 1), (0, 0), (-1, 1)])
    def test_bad_counts_are_refused(self, low: int, high: int) -> None:
        with pytest.raises(ValueError, match="borrow needs"):
            BorrowSpec(low, high)


def _full_cards(run: _Run, extra_slots: int) -> ChunkBatch:
    """The batch of MTG's twelve cards with every field (its snapshot
    also holds an empty row)."""
    chunks = run.tables.chunks_of(GameId.MTG)
    full = (chunks.card_chunks != chunks.pad_row).all(dim=1)
    rows = torch.nonzero(full).flatten()
    assert rows.numel() == 12
    return CardAssembler(run.tables, extra_slots).assemble(
        GameId.MTG, rows, (), _generator()
    )


def _lent_vectors(run: _Run, game: GameId) -> torch.Tensor:
    """Every chunk vector of game's lending cards."""
    chunks = run.tables.chunks_of(game)
    rows = run.context.lending_rows[game]
    ids = chunks.card_chunks[rows].reshape(-1).long()
    ids = ids[ids != chunks.pad_row]
    return chunks.table[ids].float()


class TestDrawsRandomlyAndAddedSlots:
    @pytest.mark.parametrize(
        "selection, edit, expected",
        [
            (RateSelection(1.0), DropEdit(), False),
            (RateSelection(1.0), MaskEdit(), False),
            (RateSelection(0.0), DimEdit(), True),
            (RateSelection(1.0), DimEdit(0.5, 0.5), False),
            (RateSelection(0.5), DropEdit(), True),
            (CountSelection(0, 0), MaskEdit(), False),
            (CountSelection(1, 1), MaskEdit(), True),
        ],
    )
    def test_a_selected_edit_is_random_if_either_part_is(
        self, selection: RateSelection | CountSelection, edit: object, expected: bool
    ) -> None:
        mod = SelectedEdit(selection, edit)  # type: ignore[arg-type]
        assert mod.draws_randomly is expected
        assert mod.added_slots == 0

    def test_key_groups_are_random_only_with_a_choice(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        registry = run.tables.registry
        certain = KeyGroupSelection.of(
            registry, {GameId.MTG: {frozenset({"cost"}): 1.0}}, CPU
        )
        choice = KeyGroupSelection.of(
            registry,
            {GameId.MTG: {frozenset({"cost"}): 0.5, frozenset(): 0.5}},
            CPU,
        )
        assert not certain.draws_randomly
        assert choice.draws_randomly

    def test_blend_and_noise(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        assert not KeyMeanBlendSpec(1.0, 1.0).built(run.context).draws_randomly
        assert KeyMeanBlendSpec(0.0, 1.0).built(run.context).draws_randomly
        assert KeyScaledNoiseSpec(0.1).built(run.context).draws_randomly

    def test_slot_mods(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(1, 3).built(run.context)
        assert ShuffleChunks().draws_randomly
        assert ShuffleChunks().added_slots == 0
        assert borrow.draws_randomly
        assert borrow.added_slots == 3


_AP = FixedKeys.of({GameId.GUNDAM: ["ap"]})


class TestFixedKeys:
    def test_keys_are_sorted_hashable_and_strict(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity", "cost"], GameId.GUNDAM: ["ap"]})

        assert hash(keys) == hash(
            FixedKeys.of({GameId.GUNDAM: {"ap"}, GameId.MTG: {"cost", "rarity"}})
        )
        assert keys.key_ids(run.tables, GameId.MTG).tolist() == sorted(
            [run.key_id("cost"), run.key_id("rarity")]
        )
        with pytest.raises(ValueError, match=r"no maskable key \['colour'\]"):
            FixedKeys.of({GameId.MTG: ["cost", "colour"]}).key_ids(
                run.tables, GameId.MTG
            )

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
            AbsentKeysSpec(_AP).built(run.context)

    def test_fixed_keys_choose_their_real_chunks(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        batch = run.batch(GameId.GUNDAM)

        chosen = (
            FixedKeysSpec(_AP)
            .built(run.context)
            .chosen(batch, GameId.GUNDAM, _generator())
        )

        # One Gundam card has ap ({"name": "Zaku", "cost": 2, "ap": 3})
        ap = run.key_id("ap", GameId.GUNDAM)
        assert torch.equal(chosen, (batch.key_ids.long() == ap) & (batch.weights > 0))
        assert int(chosen.sum()) == 1
        assert not FixedKeysSpec(_AP).built(run.context).draws_randomly


class TestAbsentKeyFill:
    def test_every_card_shows_each_key_masked_once(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        chain = chain_of(
            (SelectedEditSpec(FixedKeysSpec(_AP), MaskEdit()), AbsentKeysSpec(_AP)),
            run.context,
        )
        batch = run.batch(GameId.GUNDAM, extra_slots=chain[1].added_slots)
        chunks = run.tables.chunks_of(GameId.GUNDAM)
        ap = run.key_id("ap", GameId.GUNDAM)
        mask_vector = chunks.table[int(chunks.masked_chunk_ids[ap])].float()

        for mod in chain:
            batch = mod.applied_to(batch, GameId.GUNDAM, run.tables, _generator())

        is_ap = (batch.key_ids.long() == ap) & (batch.weights > 0)
        cards = batch.card_count
        assert is_ap.sum(dim=1).tolist() == [1] * cards
        assert torch.equal(batch.vectors[is_ap], mask_vector.expand(cards, -1))
        assert torch.equal(batch.weights[is_ap], torch.ones(cards))

    def test_a_card_without_free_slots_is_left(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = AbsentKeysSpec(_AP).built(run.context)
        batch = run.batch(GameId.GUNDAM)
        ap = run.key_id("ap", GameId.GUNDAM)
        lacking = (
            ~((batch.key_ids.long() == ap) & (batch.weights > 0)).any(1)
        ).nonzero()
        crowded_row, open_row = int(lacking[0]), int(lacking[1])
        weights = batch.weights.clone()
        weights[crowded_row] = 1.0
        crowded = ChunkBatch(batch.vectors, weights, batch.key_ids)

        filled = fill.applied_to(crowded, GameId.GUNDAM, run.tables, _generator())

        assert torch.equal(filled.vectors[crowded_row], crowded.vectors[crowded_row])
        assert torch.equal(filled.key_ids[crowded_row], crowded.key_ids[crowded_row])
        assert int((filled.key_ids[open_row] == ap).sum()) == 1

    def test_missing_keys_pack_into_the_first_free_slots(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.GUNDAM: ["ap", "cost"]})
        fill = AbsentKeysSpec(keys).built(run.context)
        batch = run.batch(GameId.GUNDAM, extra_slots=0)
        ap, cost = run.key_id("ap", GameId.GUNDAM), run.key_id("cost", GameId.GUNDAM)
        assert ap < cost

        # The full card (Zaku) with its cost chunk dropped: it has ap (the
        # first key), lacks cost (the second) and has one free slot
        real = batch.weights > 0
        row = int(torch.nonzero(((batch.key_ids.long() == ap) & real).any(1))[0])
        weights = batch.weights.clone()
        weights[row][batch.key_ids[row].long() == cost] = 0.0
        dropped = ChunkBatch(batch.vectors, weights, batch.key_ids)

        filled = fill.applied_to(dropped, GameId.GUNDAM, run.tables, _generator())

        shown = filled.key_ids[row][filled.weights[row] > 0].tolist()
        assert shown.count(cost) == 1 and shown.count(ap) == 1

    def test_other_games_are_untouched_and_slots_counted(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        fill = AbsentKeysSpec(_AP).built(run.context)
        batch = run.batch(GameId.MTG, extra_slots=1)

        assert fill.applied_to(batch, GameId.MTG, run.tables, _generator()) is batch
        assert fill.added_slots == 1 and not fill.draws_randomly
