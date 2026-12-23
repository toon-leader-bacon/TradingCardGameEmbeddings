"""Tests for ExpandFields (spec and host form), the chain helpers and
the host selections it chooses with."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.utils.chunk_mods.chunk_mod_building import ChunkModContext

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_slot_mods import AbsentKeysSpec, BorrowSpec
from src.utils.chunk_mods.chunk_selections import (
    CountSelectionSpec,
    FixedKeysSpec,
    RateSelectionSpec,
)
from src.utils.chunk_mods.expand_fields import (
    ExpandFieldsSpec,
    ExpandFields,
    expansions_in,
    with_skipped_keys,
)
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.step_planning.size_mods import SizeMod
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.selection_forms import (
    CountSelection,
    RateSelection,
)
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain
from tests.utils.chunk_inputs.chunk_input_fakes import FakeSizeMod
from tests.utils.chunk_mods.tree_run_fakes import TREE_LIMITS, TreeRun, base_cards
from tests.utils.step_planning.bay_views import padded_ids, padded_weights


def _size_form(spec: AbsentKeysSpec | BorrowSpec, context: ChunkModContext) -> SizeMod:
    """spec's one stage-1 form."""
    (result,) = spec.staged(context).size_mods
    return result


class TestAcceptance:
    """Expanding every field of a base-depth-1 card is the card read at
    the deeper base depth, slot for slot."""

    @pytest.mark.parametrize(
        "expansion, base", [(AllLeaves(), AllLeaves()), (Levels(1), Levels(2))]
    )
    def test_expanding_every_field_is_the_deeper_base_depth(
        self, tmp_path: Path, expansion: FrontierDepth, base: FrontierDepth
    ) -> None:
        run = TreeRun(tmp_path)
        chains = (
            PlannedChain(FIELD_DEPTH, (run.expand(expansion),)),
            PlannedChain(base),
        )

        for game in (GameId.GUNDAM, GameId.POKEMON):
            expanded, clamped = run.planned(game, chains, chain_index=0)
            deeper, _ = run.planned(game, chains, chain_index=1)

            assert clamped == 0
            assert torch.equal(padded_ids(expanded), padded_ids(deeper))
            assert torch.equal(padded_weights(expanded), padded_weights(deeper))

    def test_a_field_run_has_nothing_to_open(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path, ChunkerKind.FIELD)
        chains = (PlannedChain(FIELD_DEPTH, (run.expand(),)), PlannedChain(FIELD_DEPTH))

        expanded, _ = run.planned(GameId.MTG, chains, chain_index=0)
        plain, _ = run.planned(GameId.MTG, chains, chain_index=1)

        assert torch.equal(padded_ids(expanded), padded_ids(plain))


class TestSkipping:
    def test_a_skipped_key_is_never_opened(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        attacks = run.key_id(GameId.POKEMON, "attacks")
        chain = PlannedChain(FIELD_DEPTH, (run.expand(skipped=frozenset({attacks})),))

        bay, _ = run.planned(GameId.POKEMON, (chain,))

        pika = run.keys_in(bay, run.row_with(GameId.POKEMON, "attacks"))
        plain = run.keys_in(bay, run.row_with(GameId.POKEMON, "faces"))
        assert attacks in pika
        assert run.key_id(GameId.POKEMON, "faces.back.art") in plain

    def test_the_walk_stops_at_a_skipped_descendant(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        item = run.key_id(GameId.POKEMON, "attacks[*]")
        chain = PlannedChain(FIELD_DEPTH, (run.expand(skipped=frozenset({item})),))

        bay, _ = run.planned(GameId.POKEMON, (chain,))

        # attacks opens to its two items, which stay whole
        pika = run.keys_in(bay, run.row_with(GameId.POKEMON, "attacks"))
        assert pika.count(item) == 2
        assert run.key_id(GameId.POKEMON, "attacks[*].name") not in pika

    def test_planned_widens_the_skipped_keys_to_subtrees(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        faces = run.key_id(GameId.POKEMON, "faces")

        skipped = run.expand(skipped=frozenset({faces})).skipped

        below = ("faces", "faces.back", "faces.back.art", "faces.front")
        expected = {run.key_id(GameId.POKEMON, key) for key in below}
        assert set(np.flatnonzero(skipped).tolist()) == expected


class TestDecisions:
    def test_count_opens_that_many_openable_pointers(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        expand = run.expand(Levels(1), CountSelection(1, 1))
        cards = base_cards(run, GameId.POKEMON)

        decisions = expand.decided(cards, (), run.shapes, np.random.default_rng(0))

        # Pika opens attacks (two items: +1), Plain faces (front, back:
        # +1); the empty card and the Unknown row nothing
        pika = run.row_with(GameId.POKEMON, "attacks")
        plain = run.row_with(GameId.POKEMON, "faces")
        expected = np.zeros(cards.card_count, dtype=np.int64)
        expected[[pika, plain]] = 1
        assert decisions.opened.lengths.tolist() == expected.tolist()
        assert decisions.expansion.tolist() == expected.tolist()
        assert not decisions.added.lengths.any()
        owners = decisions.opened.owners()
        slots = cards.pointers.offsets[owners] + decisions.opened.ids
        keys = run.shapes.chunk_key_ids[cards.pointers.ids[slots]].tolist()
        assert sorted(keys) == sorted(
            [run.key_id(GameId.POKEMON, "attacks"), run.key_id(GameId.POKEMON, "faces")]
        )

    def test_expansions_past_the_slot_budget_are_refused(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        chains = (
            PlannedChain(FIELD_DEPTH, (run.expand(),)),
            PlannedChain(FIELD_DEPTH),
            PlannedChain(AllLeaves()),
        )
        plain, _ = run.planned(GameId.POKEMON, chains, 1)
        leaves, _ = run.planned(GameId.POKEMON, chains, 2)
        widths = (padded_weights(plain) > 0).sum(dim=1)
        expandable = int(((padded_weights(leaves) > 0).sum(dim=1) != widths).sum())
        # Room for every card at its base depth and nothing more
        limits = StepLimits(TREE_LIMITS.max_cards, int(widths.sum()))

        refused, count = run.planned(GameId.POKEMON, chains, 0, limits)

        assert expandable >= 2 and count == expandable
        assert torch.equal(padded_ids(refused), padded_ids(plain))


class TestWithAnAddingMod:
    """Stage-1 mods only append, so the positions an expansion opens hold
    whichever order it runs in; added ids are never opened."""

    @pytest.mark.parametrize("expand_first", [False, True])
    def test_filled_ids_follow_the_expanded_own_pointers(
        self, tmp_path: Path, expand_first: bool
    ) -> None:
        run = TreeRun(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["hp"]})
        fill = _size_form(AbsentKeysSpec(keys), run.context)
        mods = (run.expand(), fill) if expand_first else (fill, run.expand())
        chains = (PlannedChain(FIELD_DEPTH, mods), PlannedChain(AllLeaves()))

        composed, clamped = run.planned(GameId.POKEMON, chains, 0)
        leaves, _ = run.planned(GameId.POKEMON, chains, 1)

        # Plain lacks hp: its leaves, then hp's masked chunk, unopened
        plain = run.row_with(GameId.POKEMON, "faces")
        own = int((padded_weights(leaves)[plain] > 0).sum())
        masked = int(fill.keys[GameId.POKEMON].masked_ids[0])  # type: ignore[attr-defined]
        assert clamped == 0
        assert torch.equal(
            padded_ids(composed)[plain, :own], padded_ids(leaves)[plain, :own]
        )
        assert int(padded_ids(composed)[plain, own]) == masked
        assert int((padded_weights(composed)[plain] > 0).sum()) == own + 1

        # Pika has hp: its leaves alone
        pika = run.row_with(GameId.POKEMON, "attacks")
        assert torch.equal(padded_ids(composed)[pika], padded_ids(leaves)[pika])

    def test_a_borrowed_chunk_is_never_opened(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        borrow = _size_form(BorrowSpec(1, 1), run.context)
        chains = (
            PlannedChain(FIELD_DEPTH, (borrow, run.expand())),
            PlannedChain(AllLeaves()),
        )

        composed, _ = run.planned(GameId.POKEMON, chains, 0)
        leaves, _ = run.planned(GameId.POKEMON, chains, 1)

        # Each Pokemon card: its own leaves, then one lent top-level chunk
        for row in (
            run.row_with(GameId.POKEMON, "attacks"),
            run.row_with(GameId.POKEMON, "faces"),
        ):
            own = int((padded_weights(leaves)[row] > 0).sum())
            assert torch.equal(
                padded_ids(composed)[row, :own], padded_ids(leaves)[row, :own]
            )
            assert int((padded_weights(composed)[row] > 0).sum()) == own + 1
            lent_key = run.keys_in(composed, row)[own]
            assert run.tables.key_tree.parents[lent_key] == 0  # depth 1: unopened


class TestMod:
    def test_depth_zero_is_refused(self) -> None:
        with pytest.raises(ValueError, match="depth -1"):
            ExpandFieldsSpec(RateSelectionSpec(1.0), Levels(0))

    def test_the_spec_builds_its_form_skipping_nothing(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)

        (mod,) = (
            ExpandFieldsSpec(RateSelectionSpec(0.5), Levels(2))
            .staged(run.context)
            .size_mods
        )

        assert isinstance(mod, ExpandFields)
        assert mod.selection == RateSelection(0.5)
        assert mod.depth == Levels(2)
        assert not mod.skipped.any()

    def test_skipping_returns_a_new_form_with_both_sets(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        mod = run.expand(skipped=frozenset({1}))
        more = run.tables.key_tree.subtree_mask({2})

        skipping = mod.skipping(more)

        assert (skipping.skipped == (mod.skipped | more)).all()
        assert mod.skipped.tolist() == run.tables.key_tree.subtree_mask({1}).tolist()

    def test_it_draws_as_its_selection(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)

        assert run.expand(selection=RateSelection(0.5)).draws_randomly
        assert not run.expand().draws_randomly


class TestChainHelpers:
    def test_expansions_in_finds_the_expansions_alone(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        expand = run.expand()
        chain = StagedChain(size_mods=(FakeSizeMod("other"), expand))

        assert expansions_in(chain) == (expand,)
        assert expansions_in(StagedChain()) == ()

    def test_with_skipped_keys_widens_them_to_their_subtrees(
        self, tmp_path: Path
    ) -> None:
        run = TreeRun(tmp_path)
        other = FakeSizeMod("other")
        attacks = run.key_id(GameId.POKEMON, "attacks")
        chain = StagedChain(size_mods=(other, run.expand()))

        skipped = with_skipped_keys(chain, frozenset({attacks}), run.tables.key_tree)

        assert skipped.size_mods[0] is other
        (expand,) = expansions_in(skipped)
        expected = run.tables.key_tree.subtree_mask({attacks})
        assert expand.skipped.tolist() == expected.tolist()
        assert expected.sum() > 1  # attacks and what is below it


class TestSelections:
    def base_cards(self, lengths: list[int]) -> HostCardChunks:
        sizes = np.array(lengths)
        pointers = CsrIds.of_lengths(sizes, np.zeros(int(sizes.sum())))
        return HostCardChunks.unit_weighted(GameId.MTG, pointers, sizes == 0)

    def test_rate_chooses_its_fraction(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        cards = self.base_cards([10] * 1000)

        chosen = (
            RateSelectionSpec(0.3)
            .built(run.context)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        assert abs(chosen.mean() - 0.3) < 0.01

    def test_count_chooses_up_to_each_cards_count(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        cards = self.base_cards([1, 3, 5, 0] * 500)

        chosen = (
            CountSelectionSpec(2, 3)
            .built(run.context)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        per_card = np.bincount(cards.pointers.owners()[chosen], minlength=2000)
        by_kind = per_card.reshape(500, 4)
        assert (by_kind[:, 0] == 1).all() and (by_kind[:, 3] == 0).all()
        assert set(by_kind[:, 1].tolist()) == {2, 3}
        assert abs(by_kind[:, 2].mean() - 2.5) < 0.1

    def test_fixed_keys_choose_exactly_their_keys(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["attacks"], GameId.MTG: ["cost"]})
        cards = base_cards(run, GameId.POKEMON)
        selection = FixedKeysSpec(keys).expansion_selection(run.tables)

        chosen = selection.chosen(cards, run.shapes, np.random.default_rng(0))

        keys_chosen = run.shapes.chunk_key_ids[cards.pointers.ids[chosen]]
        assert keys_chosen.tolist() == [run.key_id(GameId.POKEMON, "attacks")]
        assert not selection.draws_randomly

    def test_a_game_without_fixed_keys_has_nothing_chosen(self, tmp_path: Path) -> None:
        run = TreeRun(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["attacks"]})
        cards = base_cards(run, GameId.GUNDAM)

        chosen = (
            FixedKeysSpec(keys)
            .expansion_selection(run.tables)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        assert not chosen.any()
