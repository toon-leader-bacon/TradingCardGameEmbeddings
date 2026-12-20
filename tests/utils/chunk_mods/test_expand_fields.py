"""Tests for ExpandFields (spec, mod, host form) and the host selections
it chooses with."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_slot_mods import AbsentKeysSpec, BorrowSpec
from src.utils.chunk_mods.chunk_selections import (
    CountSelection,
    FixedKeysSpec,
    RateSelection,
)
from src.utils.chunk_mods.expand_fields import ExpandFields, PlannedExpandFields
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.planned_selections import (
    PlannedCountSelection,
    PlannedRateSelection,
)
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.example_cursors import FixedCardsCursor
from src.utils.step_planning.forest_shapes import ForestShapes, forest_shapes_of
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits
from src.utils.step_planning.step_planner import PlannedChain, StepPlanner
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.utils.chunk_inputs.chunk_input_fakes import (
    GUNDAM_CARDS,
    game_files,
    two_games,
)

# Pika: name, attacks (Zap: name, cost; Tail: name), hp. Plain: name,
# faces (front, back: art). The empty card is the Unknown row's twin.
_NESTED_CARDS = [
    {
        "name": "Pika",
        "attacks": [{"name": "Zap", "cost": ["L", "C"]}, {"name": "Tail"}],
        "hp": 60,
    },
    {"name": "Plain", "faces": {"front": "f", "back": {"art": "a"}}},
    {},
]
_DEPTHS: tuple[FrontierDepth, ...] = (FIELD_DEPTH, Levels(2), AllLeaves())
_LIMITS = StepLimits.padded(16, 16)
_EVERY = PlannedRateSelection(1.0)


class _Run:
    """A tree run of Gundam and the nested Pokemon cards (or a field run
    of the two plain games), its tables and shapes."""

    def __init__(self, root: Path, kind: ChunkerKind = ChunkerKind.TREE) -> None:
        if kind is ChunkerKind.TREE:
            files = {
                GameId.GUNDAM: game_files(root, GameId.GUNDAM, GUNDAM_CARDS, kind),
                GameId.POKEMON: game_files(root, GameId.POKEMON, _NESTED_CARDS, kind),
            }
        else:
            files = two_games(root, kind)
        snapshots = {g: f.chunk_snapshot for g, f in files.items()}
        depths = _DEPTHS if kind is ChunkerKind.TREE else (FIELD_DEPTH,)
        self.tables: ChunkTables = ChunkTables.build(snapshots, frozen_encoder(), CPU)
        self.shapes: ForestShapes = forest_shapes_of(snapshots, self.tables, depths)
        self.context = ChunkModContext.of(
            self.tables,
            {g: f.card_snapshot for g, f in files.items()},
            HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM})),
            None,
        )

    def key_id(self, game: GameId, key: str) -> int:
        return self.tables.registry.id_of(game, key)

    def expand(
        self,
        depth: FrontierDepth = AllLeaves(),
        selection: HostSelection = _EVERY,
        skipped: frozenset[int] = frozenset(),
    ) -> PlannedExpandFields:
        return ExpandFields(selection, depth, skipped).planned(self.tables)

    def planned(
        self,
        game: GameId,
        chains: tuple[PlannedChain, ...],
        chain_index: int = 0,
        limits: StepLimits = _LIMITS,
        seed: int = 0,
    ) -> tuple[StepBuffers, int]:
        """game's cards planned under chains[chain_index]: the bay and its
        cards clamped."""
        planner = StepPlanner(self.shapes, chains, limits)
        bay = StepBuffers.allocate(limits, 1, pinned=False)
        rows = np.arange(self.tables.chunks_of(game).card_count)
        cursor = FixedCardsCursor(game, rows, chain_index)
        fill = planner.plan(cursor.peek(len(rows)), np.random.SeedSequence(seed), bay)
        return bay, fill.cards_clamped

    def row_with(self, game: GameId, key: str) -> int:
        """The card row whose base-depth-1 pointers hold key."""
        cards = _cards(self, game)
        keys = self.shapes.chunk_key_ids[cards.pointers.ids]
        slot = int(np.flatnonzero(keys == self.key_id(game, key))[0])
        return int(cards.pointers.owners()[slot])

    def keys_in(self, bay: StepBuffers, row: int) -> list[int]:
        """Card row's real slots' key ids, in slot order."""
        ids = bay.chunk_ids[row][bay.weights[row] > 0].long()
        return self.tables.run_chunk_key_ids[ids].tolist()


def _cards(run: _Run, game: GameId) -> HostCardChunks:
    rows = np.arange(run.tables.chunks_of(game).card_count)
    pointers = run.shapes.pointers_at(FIELD_DEPTH, run.shapes.cards_of(game, rows))
    return HostCardChunks(game, pointers, pointers.lengths == 0)


class TestAcceptance:
    """Expanding every field of a base-depth-1 card is the card read at
    the deeper base depth, slot for slot."""

    @pytest.mark.parametrize(
        "expansion, base", [(AllLeaves(), AllLeaves()), (Levels(1), Levels(2))]
    )
    def test_expanding_every_field_is_the_deeper_base_depth(
        self, tmp_path: Path, expansion: FrontierDepth, base: FrontierDepth
    ) -> None:
        run = _Run(tmp_path)
        chains = (
            PlannedChain(FIELD_DEPTH, (run.expand(expansion),)),
            PlannedChain(base),
        )

        for game in (GameId.GUNDAM, GameId.POKEMON):
            expanded, clamped = run.planned(game, chains, chain_index=0)
            deeper, _ = run.planned(game, chains, chain_index=1)

            assert clamped == 0
            assert torch.equal(expanded.chunk_ids, deeper.chunk_ids)
            assert torch.equal(expanded.weights, deeper.weights)

    def test_a_field_run_has_nothing_to_open(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, ChunkerKind.FIELD)
        chains = (PlannedChain(FIELD_DEPTH, (run.expand(),)), PlannedChain(FIELD_DEPTH))

        expanded, _ = run.planned(GameId.MTG, chains, chain_index=0)
        plain, _ = run.planned(GameId.MTG, chains, chain_index=1)

        assert torch.equal(expanded.chunk_ids, plain.chunk_ids)


class TestSkipping:
    def test_a_skipped_key_is_never_opened(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        attacks = run.key_id(GameId.POKEMON, "attacks")
        chain = PlannedChain(FIELD_DEPTH, (run.expand(skipped=frozenset({attacks})),))

        bay, _ = run.planned(GameId.POKEMON, (chain,))

        pika = run.keys_in(bay, run.row_with(GameId.POKEMON, "attacks"))
        plain = run.keys_in(bay, run.row_with(GameId.POKEMON, "faces"))
        assert attacks in pika
        assert run.key_id(GameId.POKEMON, "faces.back.art") in plain

    def test_the_walk_stops_at_a_skipped_descendant(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        item = run.key_id(GameId.POKEMON, "attacks[*]")
        chain = PlannedChain(FIELD_DEPTH, (run.expand(skipped=frozenset({item})),))

        bay, _ = run.planned(GameId.POKEMON, (chain,))

        # attacks opens to its two items, which stay whole
        pika = run.keys_in(bay, run.row_with(GameId.POKEMON, "attacks"))
        assert pika.count(item) == 2
        assert run.key_id(GameId.POKEMON, "attacks[*].name") not in pika

    def test_planned_widens_the_skipped_keys_to_subtrees(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        faces = run.key_id(GameId.POKEMON, "faces")

        skipped = run.expand(skipped=frozenset({faces})).skipped

        below = ("faces", "faces.back", "faces.back.art", "faces.front")
        expected = {run.key_id(GameId.POKEMON, key) for key in below}
        assert set(np.flatnonzero(skipped).tolist()) == expected


class TestDecisions:
    def test_count_opens_that_many_openable_pointers(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        expand = run.expand(Levels(1), PlannedCountSelection(1, 1))
        cards = _cards(run, GameId.POKEMON)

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

    def test_a_card_past_w_max_keeps_its_pointers(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        limits = StepLimits.padded(16, 4)
        chains = (PlannedChain(FIELD_DEPTH, (run.expand(),)), PlannedChain(FIELD_DEPTH))

        expanded, clamped = run.planned(GameId.POKEMON, chains, 0, limits)
        plain, _ = run.planned(GameId.POKEMON, chains, 1, limits)

        # Pika's leaves (name, Zap's name and cost, Tail's name, hp) pass
        # 4; Plain's (name, front, art) fit
        pika = run.row_with(GameId.POKEMON, "attacks")
        faces = run.row_with(GameId.POKEMON, "faces")
        assert clamped == 1
        assert torch.equal(expanded.chunk_ids[pika], plain.chunk_ids[pika])
        assert not torch.equal(expanded.chunk_ids[faces], plain.chunk_ids[faces])


class TestWithAnAddingMod:
    """Stage-1 mods only append, so the positions an expansion opens hold
    whichever order it runs in; added ids are never opened."""

    @pytest.mark.parametrize("expand_first", [False, True])
    def test_filled_ids_follow_the_expanded_own_pointers(
        self, tmp_path: Path, expand_first: bool
    ) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["hp"]})
        fill = AbsentKeysSpec(keys).built(run.context).planned(run.tables)
        mods = (run.expand(), fill) if expand_first else (fill, run.expand())
        chains = (PlannedChain(FIELD_DEPTH, mods), PlannedChain(AllLeaves()))

        composed, clamped = run.planned(GameId.POKEMON, chains, 0)
        leaves, _ = run.planned(GameId.POKEMON, chains, 1)

        # Plain lacks hp: its leaves, then hp's masked chunk, unopened
        plain = run.row_with(GameId.POKEMON, "faces")
        own = int((leaves.weights[plain] > 0).sum())
        masked = int(fill.keys[GameId.POKEMON].masked_ids[0])
        assert clamped == 0
        assert torch.equal(
            composed.chunk_ids[plain, :own], leaves.chunk_ids[plain, :own]
        )
        assert int(composed.chunk_ids[plain, own]) == masked
        assert int((composed.weights[plain] > 0).sum()) == own + 1

        # Pika has hp: its leaves alone
        pika = run.row_with(GameId.POKEMON, "attacks")
        assert torch.equal(composed.chunk_ids[pika], leaves.chunk_ids[pika])

    def test_a_borrowed_chunk_is_never_opened(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        borrow = BorrowSpec(1, 1).built(run.context).planned(run.tables)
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
            own = int((leaves.weights[row] > 0).sum())
            assert torch.equal(
                composed.chunk_ids[row, :own], leaves.chunk_ids[row, :own]
            )
            assert int((composed.weights[row] > 0).sum()) == own + 1
            lent_key = run.keys_in(composed, row)[own]
            assert run.tables.key_tree.parents[lent_key] == 0  # depth 1: unopened


class TestMod:
    def test_depth_zero_is_refused(self) -> None:
        with pytest.raises(ValueError, match="depth -1"):
            ExpandFields(_EVERY, Levels(0), frozenset())

    def test_the_device_path_refuses_it(self, tmp_path: Path) -> None:
        mod = ExpandFields(_EVERY, AllLeaves(), frozenset())

        with pytest.raises(ValueError, match="only through the step planner"):
            mod.applied_to(None, GameId.MTG, None, torch.Generator())  # type: ignore[arg-type]

    def test_skipping_returns_a_new_mod_with_both_sets(self) -> None:
        mod = ExpandFields(_EVERY, AllLeaves(), frozenset({1}))

        skipping = mod.skipping(frozenset({2}))

        assert skipping.skipped == frozenset({1, 2}) and mod.skipped == frozenset({1})

    def test_it_draws_as_its_selection(self) -> None:
        assert ExpandFields(
            PlannedRateSelection(0.5), FIELD_DEPTH, frozenset()
        ).draws_randomly
        assert not ExpandFields(_EVERY, FIELD_DEPTH, frozenset()).draws_randomly


class TestSelections:
    def _cards(self, lengths: list[int]) -> HostCardChunks:
        sizes = np.array(lengths)
        pointers = CsrIds.of_lengths(sizes, np.zeros(int(sizes.sum())))
        return HostCardChunks(GameId.MTG, pointers, sizes == 0)

    def test_rate_chooses_its_fraction(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        cards = self._cards([10] * 1000)

        chosen = (
            RateSelection(0.3)
            .planned(run.tables)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        assert abs(chosen.mean() - 0.3) < 0.01

    def test_count_chooses_up_to_each_cards_count(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        cards = self._cards([1, 3, 5, 0] * 500)

        chosen = (
            CountSelection(2, 3)
            .planned(run.tables)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        per_card = np.bincount(cards.pointers.owners()[chosen], minlength=2000)
        by_kind = per_card.reshape(500, 4)
        assert (by_kind[:, 0] == 1).all() and (by_kind[:, 3] == 0).all()
        assert set(by_kind[:, 1].tolist()) == {2, 3}
        assert abs(by_kind[:, 2].mean() - 2.5) < 0.1

    def test_fixed_keys_choose_exactly_their_keys(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["attacks"], GameId.MTG: ["cost"]})
        cards = _cards(run, GameId.POKEMON)
        selection = FixedKeysSpec(keys).planned(run.tables)

        chosen = selection.chosen(cards, run.shapes, np.random.default_rng(0))

        keys_chosen = run.shapes.chunk_key_ids[cards.pointers.ids[chosen]]
        assert keys_chosen.tolist() == [run.key_id(GameId.POKEMON, "attacks")]
        assert not selection.draws_randomly

    def test_a_game_without_fixed_keys_has_nothing_chosen(self, tmp_path: Path) -> None:
        run = _Run(tmp_path)
        keys = FixedKeys.of({GameId.POKEMON: ["attacks"]})
        cards = _cards(run, GameId.GUNDAM)

        chosen = (
            FixedKeysSpec(keys)
            .planned(run.tables)
            .chosen(cards, run.shapes, np.random.default_rng(0))
        )

        assert not chosen.any()
