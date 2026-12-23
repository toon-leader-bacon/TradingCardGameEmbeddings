"""Tests for stage 2 and the stage-3 selections on the host: the host
selections and pointer mods against their exact distributions, subtree
masking in a tree run, and the fixed-key mask in a field run."""

from math import comb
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
from src.utils.chunk_mods.chunk_edits import DropEdit, MaskEdit, SelectedEditSpec
from src.utils.chunk_mods.chunk_selections import (
    CountSelectionSpec,
    FixedKeysSpec,
    OneChunkByChanceSpec,
    RateSelectionSpec,
    SelectionSpec,
    key_group_selection_of,
)
from src.utils.chunk_mods.chunk_slot_mods import ShuffleChunksSpec
from src.utils.chunk_mods.expand_fields import expansions_in, with_skipped_keys
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.pointer_mod_forms import (
    NO_MASKED_CHUNK,
    MaskChunks,
    ShuffleChunks,
    SubtreeMask,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.selection_forms import (
    HostKeyGroups,
    KeyGroupSelection,
    RateSelection,
    host_key_groups_of,
)
from src.utils.chunk_mods.staged_chain import ChunkModSpec, StagedChain
from src.utils.chunk_mods.form_protocols import ChunkPointerMod
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.pointer_mods import HostPointerMod
from src.utils.step_planning.step_planner import PlannedChain
from tests.utils.chunk_mods.tree_run_fakes import TreeRun
from tests.utils.step_planning.bay_views import padded_ids, padded_weights

# Synthetic cards for the distribution tests: lengths 1..5, every fourth
# slot already at weight 0
_CARDS = 4000
_LENGTHS = np.tile(np.array([1, 2, 3, 4, 5]), _CARDS // 5)
_TOLERANCE = 0.02


def _cards(run: TreeRun, game: GameId) -> HostCardChunks:
    """Synthetic host cards: ids drawn from game's chunks, weight 0 on
    every fourth slot."""
    generator = np.random.default_rng(1)
    start = run.tables.chunk_starts[game]
    count = run.tables.chunks_of(game).pad_row  # its chunk count
    pointers = CsrIds.of_lengths(
        _LENGTHS, start + generator.integers(0, count, int(_LENGTHS.sum()))
    )
    weights = np.where(np.arange(len(pointers.ids)) % 4 == 3, 0.0, 1.0)
    return HostCardChunks(
        game, pointers, weights.astype(np.float32), np.zeros(_CARDS, dtype=bool)
    )


def _per_card(cards: HostCardChunks, slots: np.ndarray) -> np.ndarray:
    """Each card's count of the True slots."""
    return np.bincount(cards.pointers.owners()[slots], minlength=cards.card_count)


def _histogram(counts: np.ndarray) -> np.ndarray:
    return np.bincount(counts, minlength=6)[:6] / len(counts)


def _expected_histogram(real: np.ndarray, chances: "_CountChances") -> np.ndarray:
    """The mean over cards of each count's chance, given each card's real
    slot count."""
    result = np.zeros(6)
    for card_real in real:
        result += [chances(int(card_real), chosen) for chosen in range(6)]
    return result / len(real)


class _CountChances:
    """A selection's chance of choosing `chosen` of a card's `real` slots."""

    def __init__(self, selection: SelectionSpec) -> None:
        self.selection = selection

    def __call__(self, real: int, chosen: int) -> float:
        selection = self.selection
        if isinstance(selection, RateSelectionSpec):
            rate = selection.rate
            if chosen > real:
                return 0.0
            return comb(real, chosen) * rate**chosen * (1 - rate) ** (real - chosen)
        if isinstance(selection, CountSelectionSpec):
            counts = range(selection.low, selection.high + 1)
            hits = sum(1 for count in counts if min(count, real) == chosen)
            return hits / len(counts)
        assert isinstance(selection, OneChunkByChanceSpec)
        if real == 0:
            return float(chosen == 0)
        return {0: 1 - selection.chance, 1: selection.chance}.get(chosen, 0.0)


def _pointer_form(spec: ChunkModSpec, run: TreeRun) -> HostPointerMod:
    """spec's one stage-2 form."""
    (result,) = spec.staged(run.context).pointer_mods
    return result


@pytest.fixture
def field_run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, ChunkerKind.FIELD)


@pytest.fixture
def tree_run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path)


class TestSelectionDistributions:
    """Each host selection's per-card count histogram is its exact
    distribution, and it chooses only real slots."""

    @pytest.mark.parametrize(
        "selection",
        [RateSelectionSpec(0.3), CountSelectionSpec(1, 2), OneChunkByChanceSpec(0.4)],
        ids=["rate", "count", "one_by_chance"],
    )
    def test_counts_follow_the_selection(
        self, field_run: TreeRun, selection: SelectionSpec
    ) -> None:
        cards = _cards(field_run, GameId.MTG)

        chosen = selection.built(field_run.context).chosen(
            cards, field_run.shapes, np.random.default_rng(0)
        )

        assert not chosen[~cards.real].any()
        np.testing.assert_allclose(
            _histogram(_per_card(cards, chosen)),
            _expected_histogram(_per_card(cards, cards.real), _CountChances(selection)),
            atol=_TOLERANCE,
        )

    def test_key_groups_choose_each_key_by_its_groups_chances(
        self, field_run: TreeRun
    ) -> None:
        groups = {
            GameId.GUNDAM: {frozenset({"cost"}): 0.25, frozenset({"ap", "name"}): 0.75}
        }
        selection = key_group_selection_of(
            field_run.tables.registry, field_run.tables.key_tree, groups
        )
        cards = _cards(field_run, GameId.GUNDAM)

        chosen = selection.chosen(cards, field_run.shapes, np.random.default_rng(0))

        keys = field_run.shapes.chunk_key_ids[cards.pointers.ids]
        assert not chosen[~cards.real].any()
        for key, chance in (("ap", 0.75), ("cost", 0.25), ("name", 0.75)):
            real_of_key = cards.real & (keys == field_run.key_id(GameId.GUNDAM, key))
            assert chosen[real_of_key].mean() == pytest.approx(chance, abs=_TOLERANCE)

    def test_a_game_without_groups_chooses_nothing(self, field_run: TreeRun) -> None:
        selection = KeyGroupSelection({})
        cards = _cards(field_run, GameId.MTG)

        chosen = selection.chosen(cards, field_run.shapes, np.random.default_rng(0))

        assert not chosen.any()


class TestPointerModDistributions:
    def test_drop_zeroes_its_selections_slots(self, field_run: TreeRun) -> None:
        cards = _cards(field_run, GameId.MTG)
        mod = _pointer_form(
            SelectedEditSpec(RateSelectionSpec(0.5), DropEdit()), field_run
        )

        dropped = mod.applied_to(cards, field_run.shapes, np.random.default_rng(0))

        assert (dropped.pointers.ids == cards.pointers.ids).all()
        assert not dropped.real[~cards.real].any()
        kept = dropped.real[cards.real].mean()
        assert kept == pytest.approx(0.5, abs=_TOLERANCE)

    def test_shuffle_permutes_each_card_uniformly(self, field_run: TreeRun) -> None:
        cards = _cards(field_run, GameId.MTG)
        shuffle = _pointer_form(ShuffleChunksSpec(), field_run)

        shuffled = shuffle.applied_to(cards, field_run.shapes, np.random.default_rng(0))

        # Each card keeps its (id, weight) pairs
        owners = cards.pointers.owners()
        before = np.lexsort((cards.weights, cards.pointers.ids, owners))
        after = np.lexsort((shuffled.weights, shuffled.pointers.ids, owners))
        assert (cards.pointers.ids[before] == shuffled.pointers.ids[after]).all()
        assert (cards.weights[before] == shuffled.weights[after]).all()

        # A five-slot card's first slot is each of its slots with chance 1/5
        fives = np.flatnonzero(_LENGTHS == 5)
        ids = cards.pointers.ids.reshape(-1)
        starts = cards.pointers.offsets[fives]
        slots = ids[starts[:, None] + np.arange(5)]
        same_as_first = (slots == slots[:, :1]).sum(axis=1) / 5
        stays = shuffled.pointers.ids[starts] == ids[starts]
        assert stays.mean() == pytest.approx(same_as_first.mean(), abs=0.03)

    def test_shuffle_is_its_own_form(self, field_run: TreeRun) -> None:
        assert _pointer_form(ShuffleChunksSpec(), field_run) == ShuffleChunks()


class TestMask:
    def test_mask_under_a_slot_selection_is_a_slot_mask(
        self, field_run: TreeRun
    ) -> None:
        mod = _pointer_form(
            SelectedEditSpec(RateSelectionSpec(1.0), MaskEdit()), field_run
        )

        assert isinstance(mod, MaskChunks)

    def test_another_games_chunk_stays_unmasked(self, field_run: TreeRun) -> None:
        masked = run_wide_masked_ids(field_run.tables)
        mod = MaskChunks(RateSelection(1.0), masked)
        start = field_run.tables.chunk_starts[GameId.GUNDAM]
        cards = HostCardChunks.unit_weighted(
            GameId.MTG,
            CsrIds.of_lengths(np.array([1]), np.array([start])),
            np.zeros(1, dtype=bool),
        )

        edited = mod.applied_to(cards, field_run.shapes, np.random.default_rng(0))

        assert edited.pointers.ids.tolist() == [start]

    def test_no_key_has_no_masked_chunk(self, field_run: TreeRun) -> None:
        for masked in run_wide_masked_ids(field_run.tables).values():
            assert masked[0] == NO_MASKED_CHUNK

    def test_a_fixed_key_mask_swaps_each_keys_chunk_for_its_masked_one(
        self, field_run: TreeRun
    ) -> None:
        keys = FixedKeys.of({GameId.GUNDAM: ["ap", "cost"]})
        mask = SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())
        assert isinstance(_pointer_form(mask, field_run), SubtreeMask)
        masked = run_wide_masked_ids(field_run.tables)[GameId.GUNDAM]
        key_ids = field_run.tables.run_chunk_key_ids

        base = field_run.planned_staged(GameId.GUNDAM, StagedChain())
        bay = field_run.planned_staged(GameId.GUNDAM, mask.staged(field_run.context))

        # At base depth 1 each key is one chunk: the mask swaps it in place
        targets = {field_run.key_id(GameId.GUNDAM, key) for key in ("ap", "cost")}
        expected = padded_ids(base).clone()
        for row, slot in zip(*torch.nonzero(padded_weights(base) > 0, as_tuple=True)):
            key = int(key_ids[int(padded_ids(base)[row, slot])])
            if key in targets:
                expected[row, slot] = int(masked[key])
        assert torch.equal(padded_ids(bay), expected)
        assert torch.equal(padded_weights(bay), padded_weights(base))


class TestSubtreeMask:
    """Pika: name, attacks (Zap: name, cost; Tail: name), hp."""

    def _masked(
        self, run: TreeRun, keys: list[str], depth: FrontierDepth
    ) -> tuple[list[int], list[int]]:
        """Pika's real slots' keys and ids under the keys' mask at depth."""
        spec = FixedKeysSpec(FixedKeys.of({GameId.POKEMON: keys}))
        mod = _pointer_form(SelectedEditSpec(spec, MaskEdit()), run)
        bay, _ = run.planned(
            GameId.POKEMON, (PlannedChain(depth, pointer_mods=(mod,)),)
        )
        row = run.row_with(GameId.POKEMON, "attacks")
        ids = padded_ids(bay)[row][padded_weights(bay)[row] > 0].long()
        return run.keys_in(bay, row), ids.tolist()

    def _masked_id(self, run: TreeRun, key: str) -> int:
        masked = run_wide_masked_ids(run.tables)[GameId.POKEMON]
        return int(masked[run.key_id(GameId.POKEMON, key)])

    @pytest.mark.parametrize("depth", [FIELD_DEPTH, Levels(2), AllLeaves()])
    def test_a_masked_field_reads_alike_at_every_depth(
        self, tree_run: TreeRun, depth: FrontierDepth
    ) -> None:
        keys, ids = self._masked(tree_run, ["attacks"], depth)

        assert keys == [
            tree_run.key_id(GameId.POKEMON, key) for key in ("name", "attacks", "hp")
        ]
        assert ids[1] == self._masked_id(tree_run, "attacks")

    def test_the_outermost_selected_key_wins(self, tree_run: TreeRun) -> None:
        nested = self._masked(tree_run, ["attacks", "attacks[*].name"], AllLeaves())

        assert nested == self._masked(tree_run, ["attacks"], AllLeaves())

    @pytest.mark.parametrize(
        "depth, hidden",
        [(FIELD_DEPTH, "attacks"), (Levels(2), "attacks[*]")],
    )
    def test_a_key_too_deep_is_hidden_through_its_ancestor(
        self, tree_run: TreeRun, depth: FrontierDepth, hidden: str
    ) -> None:
        keys, ids = self._masked(tree_run, ["attacks[*].cost"], depth)

        assert keys == [
            tree_run.key_id(GameId.POKEMON, key) for key in ("name", hidden, "hp")
        ]
        assert ids[1] == self._masked_id(tree_run, hidden)

    def test_a_key_the_card_reaches_masks_only_itself(self, tree_run: TreeRun) -> None:
        keys, ids = self._masked(tree_run, ["attacks[*].cost"], AllLeaves())

        names = ["name", "attacks[*].name", "attacks[*].cost", "attacks[*].name", "hp"]
        assert keys == [tree_run.key_id(GameId.POKEMON, key) for key in names]
        assert ids[2] == self._masked_id(tree_run, "attacks[*].cost")

    def test_targets_cover_subtrees_and_ancestors(self, tree_run: TreeRun) -> None:
        key_id = tree_run.key_id
        members = np.zeros((1, len(tree_run.tables.registry)), dtype=bool)
        members[0, key_id(GameId.POKEMON, "attacks[*]")] = True

        groups = host_key_groups_of(np.ones(1), members, tree_run.tables.key_tree)

        targets = groups.targets[0]
        assert targets[key_id(GameId.POKEMON, "attacks")] == key_id(
            GameId.POKEMON, "attacks"
        )
        for below in ("attacks[*]", "attacks[*].cost", "attacks[*].name"):
            assert targets[key_id(GameId.POKEMON, below)] == key_id(
                GameId.POKEMON, "attacks[*]"
            )
        assert targets[key_id(GameId.POKEMON, "hp")] == 0


class TestHostKeyGroups:
    def test_refuses_chances_not_ending_at_one(self) -> None:
        with pytest.raises(ValueError, match="not 1"):
            HostKeyGroups(
                np.array([0.5]),
                np.zeros((1, 3), dtype=np.int32),
                np.zeros((1, 3), dtype=bool),
            )

    def test_refuses_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="key groups need"):
            HostKeyGroups(
                np.array([1.0]),
                np.zeros((2, 3), dtype=np.int32),
                np.zeros((2, 3), dtype=bool),
            )

    def test_refuses_heads_of_another_shape(self) -> None:
        with pytest.raises(ValueError, match="key groups need"):
            HostKeyGroups(
                np.array([1.0]),
                np.zeros((1, 3), dtype=np.int32),
                np.zeros((1, 2), dtype=bool),
            )

    def test_heads_are_the_outermost_selected_keys(self, tree_run: TreeRun) -> None:
        key_id = tree_run.key_id
        members = np.zeros((1, len(tree_run.tables.registry)), dtype=bool)
        for key in ("attacks[*]", "attacks[*].cost", "hp"):
            members[0, key_id(GameId.POKEMON, key)] = True

        groups = host_key_groups_of(np.ones(1), members, tree_run.tables.key_tree)

        # Not attacks (an uncovered ancestor), not cost (under attacks[*])
        heads = set(np.flatnonzero(groups.heads[0]).tolist())
        assert heads == {
            key_id(GameId.POKEMON, "attacks[*]"),
            key_id(GameId.POKEMON, "hp"),
        }


def _key_groups(
    run: TreeRun, chances: list[float], keys: list[list[str]]
) -> KeyGroupSelection:
    """Pokemon key groups of keys, with cumulative chances."""
    members = np.zeros((len(keys), len(run.tables.registry)), dtype=bool)
    for group, names in enumerate(keys):
        for name in names:
            members[group, run.key_id(GameId.POKEMON, name)] = True
    groups = host_key_groups_of(np.array(chances), members, run.tables.key_tree)
    return KeyGroupSelection({GameId.POKEMON: groups})


def _fixed_mask(run: TreeRun, keys: list[str]) -> ChunkPointerMod:
    """The masked-field task's one form over Pokemon keys."""
    spec = SelectedEditSpec(
        FixedKeysSpec(FixedKeys.of({GameId.POKEMON: keys})), MaskEdit()
    )
    (result,) = spec.staged(run.context).pointer_mods
    return result


class TestCertainMasks:
    """Pika: name, attacks (Zap: name, cost; Tail: name), hp."""

    def test_mask_over_a_slot_selection_is_a_slot_mask(self, tree_run: TreeRun) -> None:
        masked = run_wide_masked_ids(tree_run.tables)

        assert isinstance(RateSelection(0.5).mask_over(masked), MaskChunks)

    def test_mask_over_key_groups_is_a_subtree_mask(self, tree_run: TreeRun) -> None:
        masked = run_wide_masked_ids(tree_run.tables)
        selection = _key_groups(tree_run, [1.0], [["hp"]])

        assert isinstance(selection.mask_over(masked), SubtreeMask)

    def test_a_fixed_key_mask_certainly_masks_its_heads(
        self, tree_run: TreeRun
    ) -> None:
        mod = _fixed_mask(tree_run, ["attacks[*].cost", "hp"])

        assert mod.certainly_masked_keys(GameId.POKEMON) == {
            tree_run.key_id(GameId.POKEMON, "attacks[*].cost"),
            tree_run.key_id(GameId.POKEMON, "hp"),
        }
        assert mod.certainly_masked_keys(GameId.GUNDAM) == frozenset()

    def test_one_certain_key_group_masks_its_heads(self, tree_run: TreeRun) -> None:
        selection = _key_groups(tree_run, [1.0], [["hp"]])

        assert selection.certain_heads(GameId.POKEMON) == {
            tree_run.key_id(GameId.POKEMON, "hp")
        }

    def test_several_key_groups_mask_nothing_for_certain(
        self, tree_run: TreeRun
    ) -> None:
        selection = _key_groups(tree_run, [0.5, 1.0], [["hp"], ["hp", "name"]])

        assert selection.certain_heads(GameId.POKEMON) == frozenset()

    def test_an_empty_certain_group_masks_nothing(self, tree_run: TreeRun) -> None:
        selection = _key_groups(tree_run, [1.0], [[]])

        assert selection.certain_heads(GameId.POKEMON) == frozenset()

    def test_slot_masks_drops_and_shuffles_mask_nothing_for_certain(
        self, tree_run: TreeRun
    ) -> None:
        masked = run_wide_masked_ids(tree_run.tables)
        chain = StagedChain(
            pointer_mods=(
                MaskChunks(RateSelection(1.0), masked),
                _pointer_form(
                    SelectedEditSpec(RateSelectionSpec(1.0), DropEdit()), tree_run
                ),
                ShuffleChunks(),
            )
        )

        assert chain.certainly_masked_keys(GameId.POKEMON) == frozenset()

    def test_a_chain_unions_its_mods(self, tree_run: TreeRun) -> None:
        chain = StagedChain(
            pointer_mods=(
                _fixed_mask(tree_run, ["hp"]),
                _fixed_mask(tree_run, ["name"]),
            )
        )

        assert chain.certainly_masked_keys(GameId.POKEMON) == {
            tree_run.key_id(GameId.POKEMON, "hp"),
            tree_run.key_id(GameId.POKEMON, "name"),
        }

    @pytest.mark.parametrize("depth", [FIELD_DEPTH, Levels(2)])
    def test_a_nested_masked_key_opens_its_ancestors_around_it(
        self, tree_run: TreeRun, depth: FrontierDepth
    ) -> None:
        mask = _fixed_mask(tree_run, ["attacks[*].cost"])
        task = StagedChain(pointer_mods=(mask,))
        skipped = task.certainly_masked_keys(GameId.POKEMON)
        chain = with_skipped_keys(
            StagedChain(size_mods=(tree_run.expand(),)).then(task),
            skipped,
            tree_run.tables.key_tree,
        )

        # Only cost's subtree is skipped: attacks and attacks[*] still open
        (expand,) = expansions_in(chain)
        cost = tree_run.key_id(GameId.POKEMON, "attacks[*].cost")
        expected = tree_run.tables.key_tree.subtree_mask({cost})
        assert expand.skipped.tolist() == expected.tolist()
        bay, _ = tree_run.planned(
            GameId.POKEMON,
            (PlannedChain(depth, size_mods=chain.size_mods, pointer_mods=(mask,)),),
        )
        row = tree_run.row_with(GameId.POKEMON, "attacks")
        names = ["name", "attacks[*].name", "attacks[*].cost", "attacks[*].name", "hp"]
        assert tree_run.keys_in(bay, row) == [
            tree_run.key_id(GameId.POKEMON, key) for key in names
        ]
