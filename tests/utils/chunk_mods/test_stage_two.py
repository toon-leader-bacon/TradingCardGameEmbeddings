"""Tests for stage 2 and the stage-3 selections on the host: the host
selections and pointer mods against their device forms (distributions),
subtree masking in a tree run, and the fixed-key mask planned equal to
the assembled one in a field run."""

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
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.utils.chunk_mods.card_assembler import CardAssembler
from src.utils.chunk_mods.chunk_edits import DropEdit, MaskEdit, SelectedEdit
from src.utils.chunk_mods.chunk_selections import (
    ChunkSelection,
    CountSelection,
    FixedKeysSpec,
    KeyGroupSelection,
    OneChunkByChance,
    RateSelection,
)
from src.utils.chunk_mods.chunk_slot_mods import ShuffleChunks
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.planned_pointer_mods import (
    NO_MASKED_CHUNK,
    PlannedMask,
    PlannedShuffle,
    PlannedSubtreeMask,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.planned_selections import (
    HostKeyGroups,
    PlannedKeyGroupSelection,
    PlannedRateSelection,
    host_key_groups_of,
)
from src.utils.step_planning.csr_ids import CsrIds
from src.utils.step_planning.host_card_chunks import HostCardChunks
from src.utils.step_planning.step_planner import PlannedChain
from tests.utils.chunk_mods.tree_run_fakes import TreeRun

# Synthetic cards for the distribution tests: lengths 1..5, every fourth
# slot already at weight 0
_CARDS = 4000
_LENGTHS = np.tile(np.array([1, 2, 3, 4, 5]), _CARDS // 5)
_TOLERANCE = 0.02


def _paired(run: TreeRun, game: GameId) -> tuple[HostCardChunks, ChunkBatch]:
    """The same synthetic cards as host cards and as a device batch: ids
    drawn from game's chunks, weight 0 on every fourth slot."""
    generator = np.random.default_rng(1)
    start = run.tables.chunk_starts[game]
    count = run.tables.chunks_of(game).pad_row  # its chunk count
    pointers = CsrIds.of_lengths(
        _LENGTHS, start + generator.integers(0, count, int(_LENGTHS.sum()))
    )
    weights = np.where(np.arange(len(pointers.ids)) % 4 == 3, 0.0, 1.0)
    cards = HostCardChunks(
        game, pointers, weights.astype(np.float32), np.zeros(_CARDS, dtype=bool)
    )

    # The batch: left-aligned slots, zero vectors (selections read none)
    owners = pointers.owners()
    columns = np.arange(len(owners)) - pointers.offsets[owners]
    width = int(_LENGTHS.max())
    batch_weights = torch.zeros((_CARDS, width))
    key_ids = torch.zeros((_CARDS, width), dtype=torch.int32)
    batch_weights[owners, columns] = torch.from_numpy(cards.weights)
    key_ids[owners, columns] = torch.from_numpy(
        run.shapes.chunk_key_ids[pointers.ids].astype(np.int32)
    )
    vectors = torch.zeros((_CARDS, width, 1))
    return cards, ChunkBatch(vectors, batch_weights, key_ids)


def _device_counts(chosen: torch.Tensor) -> np.ndarray:
    """Each card's chosen count on the device."""
    return chosen.sum(dim=1).numpy()


def _host_counts(cards: HostCardChunks, chosen: np.ndarray) -> np.ndarray:
    """Each card's chosen count on the host."""
    return np.bincount(cards.pointers.owners()[chosen], minlength=cards.card_count)


def _count_histogram(counts: np.ndarray) -> np.ndarray:
    return np.bincount(counts, minlength=6)[:6] / len(counts)


@pytest.fixture
def field_run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, ChunkerKind.FIELD)


@pytest.fixture
def tree_run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path)


class TestSelectionDistributions:
    """Each host selection chooses like its device form (same per-card
    count histogram), and only real slots."""

    @pytest.mark.parametrize(
        "selection",
        [RateSelection(0.3), CountSelection(1, 2), OneChunkByChance(0.4)],
        ids=["rate", "count", "one_by_chance"],
    )
    def test_host_counts_match_the_device(
        self, field_run: TreeRun, selection: ChunkSelection
    ) -> None:
        cards, batch = _paired(field_run, GameId.MTG)

        host = selection.planned(field_run.tables).chosen(
            cards, field_run.shapes, np.random.default_rng(0)
        )
        device = selection.chosen(batch, GameId.MTG, torch.Generator().manual_seed(0))

        assert not host[~cards.real].any()
        np.testing.assert_allclose(
            _count_histogram(_host_counts(cards, host)),
            _count_histogram(_device_counts(device)),
            atol=_TOLERANCE,
        )

    def test_key_groups_choose_each_key_like_the_device(
        self, field_run: TreeRun
    ) -> None:
        groups = {
            GameId.GUNDAM: {frozenset({"cost"}): 0.25, frozenset({"ap", "name"}): 0.75}
        }
        selection = KeyGroupSelection.of(
            field_run.tables.registry, groups, torch.device("cpu")
        )
        cards, batch = _paired(field_run, GameId.GUNDAM)

        host = selection.planned(field_run.tables).chosen(
            cards, field_run.shapes, np.random.default_rng(0)
        )
        device = selection.chosen(
            batch, GameId.GUNDAM, torch.Generator().manual_seed(0)
        )

        host_keys = field_run.shapes.chunk_key_ids[cards.pointers.ids]
        for key in ("ap", "cost", "name"):
            key_id = field_run.key_id(GameId.GUNDAM, key)
            on_host = host[host_keys == key_id].mean()
            on_device = device[batch.key_ids == key_id].float().mean().item()
            real_share = cards.real[host_keys == key_id].mean()
            assert on_host == pytest.approx(on_device, abs=_TOLERANCE)
            assert on_host <= real_share

    def test_a_game_without_groups_chooses_nothing(self, field_run: TreeRun) -> None:
        selection = PlannedKeyGroupSelection({})
        cards, _ = _paired(field_run, GameId.MTG)

        chosen = selection.chosen(cards, field_run.shapes, np.random.default_rng(0))

        assert not chosen.any()


class TestPointerModDistributions:
    def test_drop_zeroes_its_selections_slots(self, field_run: TreeRun) -> None:
        cards, batch = _paired(field_run, GameId.MTG)
        mod = SelectedEdit(RateSelection(0.5), DropEdit())

        host = mod.planned(field_run.tables).applied_to(
            cards, field_run.shapes, np.random.default_rng(0)
        )
        device = mod.applied_to(
            batch, GameId.MTG, field_run.tables, torch.Generator().manual_seed(0)
        )

        assert (host.pointers.ids == cards.pointers.ids).all()
        assert host.real.mean() == pytest.approx(
            (device.weights > 0).sum().item() / len(cards.real), abs=_TOLERANCE
        )

    def test_shuffle_permutes_each_card_like_the_device(
        self, field_run: TreeRun
    ) -> None:
        cards, batch = _paired(field_run, GameId.MTG)
        host = (
            ShuffleChunks()
            .planned(field_run.tables)
            .applied_to(cards, field_run.shapes, np.random.default_rng(0))
        )
        device = ShuffleChunks().applied_to(
            batch, GameId.MTG, field_run.tables, torch.Generator().manual_seed(0)
        )

        # Each card keeps its (id, weight) pairs
        owners = cards.pointers.owners()
        before = np.lexsort((cards.weights, cards.pointers.ids, owners))
        after = np.lexsort((host.weights, host.pointers.ids, owners))
        assert (cards.pointers.ids[before] == host.pointers.ids[after]).all()
        assert (cards.weights[before] == host.weights[after]).all()

        # Five-slot cards keep their first slot's key first as often on both
        fives = np.flatnonzero(_LENGTHS == 5)
        first = cards.pointers.offsets[fives]
        keys = field_run.shapes.chunk_key_ids
        on_host = keys[host.pointers.ids[first]] == keys[cards.pointers.ids[first]]
        on_device = device.key_ids[fives, 0] == batch.key_ids[fives, 0]
        assert on_host.mean() == pytest.approx(
            on_device.float().mean().item(), abs=0.04
        )

    def test_shuffle_is_its_own_form(self, field_run: TreeRun) -> None:
        assert ShuffleChunks().planned(field_run.tables) == PlannedShuffle()


class TestMask:
    def test_mask_under_a_slot_selection_is_a_slot_mask(
        self, field_run: TreeRun
    ) -> None:
        mod = SelectedEdit(RateSelection(1.0), MaskEdit()).planned(field_run.tables)

        assert isinstance(mod, PlannedMask)

    def test_another_games_chunk_stays_unmasked(self, field_run: TreeRun) -> None:
        masked = run_wide_masked_ids(field_run.tables)
        mod = PlannedMask(PlannedRateSelection(1.0), masked)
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

    def test_fixed_key_mask_planned_is_the_assembled_mask(
        self, field_run: TreeRun
    ) -> None:
        keys = FixedKeys.of({GameId.GUNDAM: ["ap", "cost"]})
        mod = SelectedEdit(FixedKeysSpec(keys).built(field_run.context), MaskEdit())
        planned = mod.planned(field_run.tables)
        assert isinstance(planned, PlannedSubtreeMask)
        chain = PlannedChain(FIELD_DEPTH, pointer_mods=(planned,))
        rows = np.arange(field_run.tables.chunks_of(GameId.GUNDAM).card_count)

        bay, _ = field_run.planned(GameId.GUNDAM, (chain,))
        batch = CardAssembler(field_run.tables, 0).assemble(
            GameId.GUNDAM, torch.from_numpy(rows), (mod,), torch.Generator()
        )

        n, width = batch.weights.shape
        ids = bay.chunk_ids[:n].long()
        real = batch.weights > 0
        assert torch.equal(bay.weights[:n, :width], batch.weights)
        assert torch.equal(
            field_run.tables.run_table[ids][:, :width].float()[real],
            batch.vectors[real],
        )
        assert not bay.weights[:n, width:].any()


class TestSubtreeMask:
    """Pika: name, attacks (Zap: name, cost; Tail: name), hp."""

    def _masked(
        self, run: TreeRun, keys: list[str], depth: FrontierDepth
    ) -> tuple[list[int], list[int]]:
        """Pika's real slots' keys and ids under the keys' mask at depth."""
        spec = FixedKeysSpec(FixedKeys.of({GameId.POKEMON: keys}))
        mod = SelectedEdit(spec.built(run.context), MaskEdit()).planned(run.tables)
        bay, _ = run.planned(
            GameId.POKEMON, (PlannedChain(depth, pointer_mods=(mod,)),)
        )
        row = run.row_with(GameId.POKEMON, "attacks")
        ids = bay.chunk_ids[row][bay.weights[row] > 0].long()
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
            HostKeyGroups(np.array([0.5]), np.zeros((1, 3), dtype=np.int32))

    def test_refuses_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="key groups need"):
            HostKeyGroups(np.array([1.0]), np.zeros((2, 3), dtype=np.int32))
