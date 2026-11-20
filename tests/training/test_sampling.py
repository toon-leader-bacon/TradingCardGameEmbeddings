from collections import Counter

import pytest
import torch

from src.schema.splits import Split
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.positive_groups import DeckGroups, NeighbourLists
from src.training.resident_training.sampling import (
    DeckSampler,
    NeighbourSampler,
    SamplerSpec,
    TrainingBatch,
    _layout_masks,
    distinct_member_positions,
    require_groups_hold_k,
)
from src.training.resident_training.variants.variant_factory import TEST_SLOT
from tests.training.resident_structures import (
    csr_of,
    deck_groups,
    inputs_of,
    neighbour_lists,
    rows_of,
)

_ROWS = rows_of(40)


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _deck_tensors(
    groups: list[list[int]], rows: CardRows = _ROWS, weights: tuple[float, ...] = (1.0,)
) -> GameTensors[DeckGroups]:
    return GameTensors(
        inputs_of(rows, weights),
        SplitPositives(
            deck_groups(rows, Split.TRAIN, groups),
            deck_groups(rows, Split.TEST, groups),
        ),
    )


def _neighbour_tensors(
    anchors: list[int],
    neighbours: list[list[int]],
    weights: list[list[float]] | None = None,
) -> GameTensors[NeighbourLists]:
    def lists(split: Split) -> NeighbourLists:
        return neighbour_lists(_ROWS, split, anchors, neighbours, weights)

    return GameTensors(
        inputs_of(_ROWS), SplitPositives(lists(Split.TRAIN), lists(Split.TEST))
    )


def _pairs(mask: torch.Tensor) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for i, j in mask.nonzero().tolist()}


class TestSamplerSpec:
    def test_batch_size_is_g_times_k(self) -> None:
        assert SamplerSpec(256).batch_size == 512
        assert SamplerSpec(10, 3).batch_size == 30

    @pytest.mark.parametrize("groups, cards", [(0, 2), (1, 1)])
    def test_bad_sizes_are_refused(self, groups: int, cards: int) -> None:
        with pytest.raises(ValueError, match="at least"):
            SamplerSpec(groups, cards)


def _expected_masks(
    rows: list[int], cards_per_group: int, star: bool
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """The masks the layout rule gives for rows: slots of k, anchor first."""
    positives, negatives = set(), set()
    for i, row_i in enumerate(rows):
        for j, row_j in enumerate(rows):
            if row_i == row_j:
                continue
            same_slot = i // cards_per_group == j // cards_per_group
            with_anchor = i % cards_per_group == 0 or j % cards_per_group == 0
            if same_slot and (with_anchor or not star):
                positives.add((i, j))
            elif not same_slot:
                negatives.add((i, j))
    return positives, negatives


class TestDeckSampler:
    def test_each_slot_holds_distinct_members_of_one_group(self) -> None:
        groups = [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12], [13, 14, 15]]
        tensors = _deck_tensors(groups)

        for seed in range(20):
            batch = DeckSampler(SamplerSpec(3, 3)).draw(
                tensors, Split.TRAIN, _generator(seed)
            )
            for block in batch.rows.reshape(3, 3).tolist():
                assert len(set(block)) == 3
                assert any(set(block) <= set(group) for group in groups)

    @pytest.mark.parametrize("seed", range(10))
    def test_a_clique_at_k_3(self, seed: int) -> None:
        tensors = _deck_tensors([[1, 2, 3], [4, 5, 6]])

        batch = DeckSampler(SamplerSpec(2, 3)).draw(
            tensors, Split.TRAIN, _generator(seed)
        )

        rows = batch.rows.tolist()
        positives, negatives = _expected_masks(rows, 3, star=False)
        assert _pairs(batch.positives) == positives
        assert _pairs(batch.negatives) == negatives
        # Two different decks: all six ordered pairs inside each are positive
        if set(rows[:3]) != set(rows[3:]):
            assert len(positives) == 12 and len(negatives) == 18

    def test_groups_are_drawn_with_replacement(self) -> None:
        tensors = _deck_tensors([[1, 2], [3, 4]])
        sampler = DeckSampler(SamplerSpec(2, 2))
        generator = _generator()

        repeats = sum(
            len(set(sampler.draw(tensors, Split.TRAIN, generator).rows.tolist())) == 2
            for _ in range(400)
        )

        # Half the draws pick one deck twice
        assert 150 < repeats < 250

    def test_uniform_member_draws(self) -> None:
        tensors = _deck_tensors([[1, 2, 3, 4]])
        counts: Counter[int] = Counter()
        sampler = DeckSampler(SamplerSpec(1, 2))
        generator = _generator()
        for _ in range(4000):
            counts.update(sampler.draw(tensors, Split.TRAIN, generator).rows.tolist())
        assert all(1800 < counts[row] < 2200 for row in (1, 2, 3, 4))


class TestNeighbourSampler:
    @pytest.mark.parametrize("seed", range(10))
    def test_a_star_at_k_3(self, seed: int) -> None:
        tensors = _neighbour_tensors([1, 4], [[2, 3], [5, 6]])

        batch = NeighbourSampler(SamplerSpec(2, 3), False).draw(
            tensors, Split.TRAIN, _generator(seed)
        )

        rows = batch.rows.tolist()
        positives, negatives = _expected_masks(rows, 3, star=True)
        assert _pairs(batch.positives) == positives
        assert _pairs(batch.negatives) == negatives
        # n1-n2 of one group are neither
        assert not batch.negatives[1, 2] and not batch.positives[1, 2]
        # Rows are [anchor, n1, n2]: only pairs with the anchor
        assert {(0, 1), (1, 0), (0, 2), (2, 0)} <= _pairs(batch.positives)

    def test_the_anchor_leads_its_group(self) -> None:
        tensors = _neighbour_tensors([1, 4], [[2, 3], [5, 6]])

        for seed in range(10):
            batch = NeighbourSampler(SamplerSpec(2, 2), False).draw(
                tensors, Split.TRAIN, _generator(seed)
            )
            for anchor, neighbour in batch.rows.reshape(2, 2).tolist():
                assert (anchor, neighbour in (2, 3)) in ((1, True), (4, False))
                assert anchor == 1 or neighbour in (5, 6)

    def test_weighted_neighbours_follow_the_cosines(self) -> None:
        tensors = _neighbour_tensors([1], [[2, 3]], [[0.9, 0.1]])
        sampler = NeighbourSampler(SamplerSpec(1, 2), True)
        generator = _generator()

        picks = Counter(
            sampler.draw(tensors, Split.TRAIN, generator).rows[1].item()
            for _ in range(3000)
        )

        assert 0.86 < picks[2] / 3000 < 0.94


class TestMasks:
    def test_at_k_2_both_samplers_give_the_same_masks(self) -> None:
        deck = DeckSampler(SamplerSpec(2, 2)).draw(
            _deck_tensors([[1, 2], [3, 4]]), Split.TRAIN, _generator()
        )
        star = NeighbourSampler(SamplerSpec(2, 2), False).draw(
            _neighbour_tensors([1, 3], [[2], [4]]), Split.TRAIN, _generator()
        )

        assert torch.equal(deck.positives, star.positives)
        assert torch.equal(deck.negatives, star.negatives)

    def test_a_card_drawn_twice_is_neither_to_itself(self) -> None:
        # Card 5 is in both groups
        tensors = _deck_tensors([[1, 5], [5, 2]])

        batch = DeckSampler(SamplerSpec(2, 2)).draw(tensors, Split.TRAIN, _generator())

        fives = (batch.rows == 5).nonzero().flatten().tolist()
        assert len(fives) == 2
        i, j = fives
        assert not batch.positives[i, j] and not batch.negatives[i, j]

    def test_a_cached_layout_is_not_changed_by_draws(self) -> None:
        # Draws share the memoized layout; every batch's masks are fresh
        # tensors, so writing one cannot reach the next batch
        tensors = _deck_tensors([[1, 2, 3], [4, 5, 6]])
        sampler = DeckSampler(SamplerSpec(2, 3))
        first = sampler.draw(tensors, Split.TRAIN, _generator(0))
        first.positives.fill_(False)
        first.negatives.fill_(False)

        second = sampler.draw(tensors, Split.TRAIN, _generator(0))

        assert second.positives.sum().item() == 2 * 3 * 2  # 2 cliques of 3
        assert second.negatives.sum().item() == 6 * 3

    @pytest.mark.parametrize("sampler", [DeckSampler, NeighbourSampler])
    def test_the_cached_positive_layout_has_no_diagonal(self, sampler: type) -> None:
        positives, negatives = _layout_masks(
            sampler._positive_pairs, 6, 3, torch.device("cpu")
        )

        assert not positives.diagonal().any()
        assert not negatives.diagonal().any()
        assert positives.sum().item() == (6 if sampler is DeckSampler else 4) * 2

    @pytest.mark.parametrize("seed", range(5))
    def test_masks_are_disjoint_with_an_empty_diagonal(self, seed: int) -> None:
        for batch in _some_batches(seed):
            assert not (batch.positives & batch.negatives).any()
            assert not batch.positives.diagonal().any()
            assert not batch.negatives.diagonal().any()


def _some_batches(seed: int) -> list[TrainingBatch]:
    groups = [[1, 2, 3], [3, 4, 5], [6, 7, 8], [8, 9, 1]]
    deck = DeckSampler(SamplerSpec(3, 3)).draw(
        _deck_tensors(groups), Split.TRAIN, _generator(seed)
    )
    star = NeighbourSampler(SamplerSpec(3, 3), True).draw(
        _neighbour_tensors([1, 4, 6, 9], [[2, 3], [5, 1], [7, 8], [1, 2]]),
        Split.TRAIN,
        _generator(seed),
    )
    return [deck, star]


class TestVariantSlots:
    def test_train_draws_slots_by_weight_and_never_a_zero_weight_slot(self) -> None:
        tensors = _deck_tensors([[1, 2], [3, 4]], weights=(0.0, 1.0, 3.0))
        sampler = DeckSampler(SamplerSpec(2, 2))
        generator = _generator()

        slots = Counter(
            slot
            for _ in range(1000)
            for slot in sampler.draw(tensors, Split.TRAIN, generator).variants.tolist()
        )

        assert slots[0] == 0
        assert 0.70 < slots[2] / 4000 < 0.80

    def test_test_batches_use_the_test_slot(self) -> None:
        tensors = _deck_tensors([[1, 2], [3, 4]], weights=(1.0, 1.0))

        batch = DeckSampler(SamplerSpec(2, 2)).draw(tensors, Split.TEST, _generator())

        assert batch.variants.tolist() == [TEST_SLOT] * 4
        assert batch.split is Split.TEST

    def test_validation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="TRAIN or TEST"):
            DeckSampler(SamplerSpec(1, 2)).draw(
                _deck_tensors([[1, 2]]), Split.VALIDATION, _generator()
            )


class TestDistinctMemberPositions:
    def test_positions_stay_inside_each_group(self) -> None:
        groups = csr_of([[1, 2], [3, 4, 5, 6, 7], [8, 9, 10]])

        positions = distinct_member_positions(
            groups, torch.tensor([0, 1, 2]), 2, _generator(), None
        )

        offsets = groups.offsets.tolist()
        for g, row in enumerate(positions.tolist()):
            assert len(set(row)) == 2
            assert all(offsets[g] <= p < offsets[g + 1] for p in row)


class TestRequireFits:
    def test_groups_of_k_fit(self) -> None:
        tensors = _deck_tensors([[1, 2, 3], [4, 5, 6]])

        DeckSampler(SamplerSpec(2, 3)).require_fits(tensors, "mtg.decks")

    def test_a_group_smaller_than_k_is_refused_by_name(self) -> None:
        tensors = _deck_tensors([[1, 2, 3], [4, 5]])

        with pytest.raises(
            ValueError,
            match=r"mtg.decks: a train group holds 2 cards, fewer than "
            r"cards_per_group 3",
        ):
            DeckSampler(SamplerSpec(2, 3)).require_fits(tensors, "mtg.decks")

    def test_stars_count_their_anchor(self) -> None:
        tensors = _neighbour_tensors([1, 3], [[2], [4]])
        groups = tensors.positives.train

        require_groups_hold_k(groups, SamplerSpec(2, 2), "mtg.teacher_neighbours")
        with pytest.raises(ValueError, match="holds 2 cards"):
            require_groups_hold_k(groups, SamplerSpec(2, 3), "mtg.teacher_neighbours")
