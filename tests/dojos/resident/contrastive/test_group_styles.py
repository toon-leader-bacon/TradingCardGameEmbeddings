"""Tests for the contrastive group styles: the pooled-unit layouts
(missing card, cross-slice card match, slice match, card in contexts),
PooledUnitsStyle, OddOneOutStyle with the decks source's membership, and
the decks.<style> specs and kinds."""

import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch

from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
    SelfPairPositivesSpec,
)
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.group_layouts import (
    CardInContextsLayout,
    CrossSliceCardLayout,
    MissingCardLayout,
    SliceMatchLayout,
)
from src.dojos.resident.contrastive.contrastive_style import ContrastivePassPart
from src.dojos.resident.contrastive.host_draws import shuffled_rows
from src.dojos.resident.contrastive.odd_one_out_style import OddOneOutStyle
from src.dojos.resident.contrastive.pooled_units_style import (
    PooledUnitsStyle,
    UnitTask,
    pooled_units,
)
from src.dojos.resident.contrastive.positive_source import HostBlock
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from tests.dojos.resident.contrastive.contrastive_fakes import (
    DECKS,
    build_context,
    contrastive_step,
)
from tests.encoder_model.chunked.chunk_fakes import CPU
from src.utils.task_staging import DirectTaskCopier

_COPIES = DirectTaskCopier(torch.device("cpu"))

MTG = DeckSourceId.main(GameId.MTG)


def _generator(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _spec(
    style: ContrastiveStyleKind, per_group: int, **changes: Any
) -> ContrastiveDojoSpec:
    fields: dict[str, Any] = {
        "name": f"decks.{style.value}",
        "game": GameId.MTG,
        "augmentation": None,
        "head_reset": NeverReset(),
        "positives": DeckPositivesSpec(),
        "per_group": per_group,
        "style": style,
    }
    fields.update(changes)
    return ContrastiveDojoSpec(**fields)


class _Laid(NamedTuple):
    """A layout's example rows as the host lays them out, and their units."""

    rows: torch.Tensor
    sizes: tuple[int, ...]
    task: UnitTask


def _laid(layout: Any, rows: torch.Tensor, generator: np.random.Generator) -> _Laid:
    """rows shuffled and arranged by layout (PooledHostLayout.laid_out),
    and their units."""
    groups, per_group = rows.shape
    shuffled, _ = shuffled_rows(rows.numpy(), generator)
    arranged = torch.from_numpy(shuffled[:, layout.example_columns(per_group)])
    sizes = layout.example_groups(per_group) * groups
    return _Laid(arranged.reshape(-1), sizes, layout.units_of(arranged))


def test_shuffling_keeps_each_block_row_cards() -> None:
    rows = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    shuffled, _ = shuffled_rows(rows, _generator())
    assert [sorted(row) for row in shuffled.tolist()] == rows.tolist()


class TestMissingCardLayout:
    def test_each_deck_is_its_slice_then_its_lone_card(self) -> None:
        rows = torch.tensor([[1, 2, 3], [4, 5, 6]])
        laid = _laid(MissingCardLayout(), rows, _generator())
        assert laid.sizes == (2, 1, 2, 1)
        order = laid.rows.tolist()
        for deck in range(2):
            assert sorted(order[3 * deck : 3 * deck + 3]) == rows[deck].tolist()

    def test_units_are_slice_means_and_lone_cards(self) -> None:
        laid = _laid(
            MissingCardLayout(), torch.tensor([[1, 2, 3], [4, 5, 6]]), _generator()
        )
        task = laid.task
        assert task.members.tolist() == [[0, 1], [3, 4], [2, 0], [5, 0]]
        assert task.weights.tolist() == [[0.5, 0.5], [0.5, 0.5], [1.0, 0.0], [1.0, 0.0]]

    def test_contexts_match_cards_across_only(self) -> None:
        laid = _laid(MissingCardLayout(), torch.tensor([[1, 2], [3, 4]]), _generator())
        masks = laid.task.masks
        assert masks.positives.tolist() == [
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ]
        assert masks.ignored.tolist() == [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ]

    def test_decks_missing_the_same_card_are_positives(self) -> None:
        # k = 2 with the same pair twice: some seed misses the same card in both
        rows = torch.tensor([[1, 2], [1, 2]])
        for seed in range(20):
            laid = _laid(MissingCardLayout(), rows, _generator(seed))
            missing = laid.rows[[1, 3]].tolist()
            if missing[0] == missing[1]:
                assert laid.task.masks.positives[0, 3] == 1
                return
        pytest.fail("no seed missed the same card twice")

    def test_needs_k_of_two(self) -> None:
        with pytest.raises(ValueError, match="missing card"):
            MissingCardLayout().require_per_group(1)


class TestSliceLayouts:
    def test_cross_slice_cards_match_the_other_slice(self) -> None:
        laid = _laid(CrossSliceCardLayout(), torch.tensor([[1, 2, 3, 4]]), _generator())
        masks = laid.task.masks
        assert laid.sizes == (2, 2)
        assert masks.positives.tolist() == [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
        ]
        assert masks.ignored[0, 1] and masks.ignored[0, 0] and not masks.ignored[0, 2]

    def test_cross_slice_ignores_the_same_card_in_another_deck(self) -> None:
        laid = _laid(
            CrossSliceCardLayout(), torch.tensor([[1, 2], [1, 3]]), _generator()
        )
        rows = laid.rows.tolist()
        first, second = rows.index(1), 2 + rows[2:].index(1)
        assert laid.task.masks.ignored[first, second]
        assert laid.task.masks.positives[first, second] == 0

    def test_slice_match_pairs_a_deck_slices(self) -> None:
        laid = _laid(
            SliceMatchLayout(), torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), _generator()
        )
        masks = laid.task.masks
        assert laid.task.members.shape == (4, 2)
        assert masks.positives.tolist() == [
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ]
        assert not masks.ignored[0, 2]

    def test_slice_match_ignores_the_same_cards_in_any_order(self) -> None:
        # Two decks of the same two cards: slices of one card each
        rows = torch.tensor([[1, 2], [2, 1]])
        laid = _laid(SliceMatchLayout(), rows, _generator())
        # Slices are single cards: deck 0's {1} and deck 1's {1} match
        slices = laid.rows.tolist()
        first, second = slices.index(1), 2 + slices[2:].index(1)
        assert laid.task.masks.ignored[first, second]

    @pytest.mark.parametrize("layout", [CrossSliceCardLayout(), SliceMatchLayout()])
    def test_slices_need_an_even_k(self, layout: Any) -> None:
        with pytest.raises(ValueError, match="even"):
            layout.require_per_group(3)


class TestCardInContextsLayout:
    def test_the_anchor_fronts_two_disjoint_slices(self) -> None:
        rows = torch.tensor([[1, 2, 3, 4, 5]])
        laid = _laid(CardInContextsLayout(), rows, _generator())
        first, second = laid.rows[:3].tolist(), laid.rows[3:].tolist()
        assert laid.sizes == (3, 3)
        assert first[0] == second[0]
        assert sorted(first + second[1:]) == [1, 2, 3, 4, 5]
        assert laid.task.members.flatten().tolist() == [0, 3]
        assert laid.task.masks.positives.tolist() == [[0, 1], [1, 0]]

    def test_the_same_anchor_card_elsewhere_is_ignored(self) -> None:
        laid = _laid(
            CardInContextsLayout(), torch.tensor([[7, 7, 7], [7, 7, 7]]), _generator()
        )
        assert laid.task.masks.ignored[0, 2] and laid.task.masks.ignored[1, 3]

    @pytest.mark.parametrize("per_group", [1, 2, 4])
    def test_needs_an_odd_k_of_three(self, per_group: int) -> None:
        with pytest.raises(ValueError, match="odd"):
            CardInContextsLayout().require_per_group(per_group)

    def test_an_example_counts_the_anchor_twice(self) -> None:
        assert len(CardInContextsLayout().example_columns(15)) == 16


@pytest.mark.parametrize(
    "layout, per_group",
    [
        (MissingCardLayout(), 5),
        (CrossSliceCardLayout(), 4),
        (SliceMatchLayout(), 6),
        (CardInContextsLayout(), 7),
    ],
)
def test_the_row_counts_agree(layout: Any, per_group: int) -> None:
    columns = layout.example_columns(per_group)
    assert len(columns) == sum(layout.example_groups(per_group))
    assert set(columns.tolist()) == set(range(per_group))


class TestPooledUnitsStyle:
    def test_pooled_units_weigh_members(self) -> None:
        units = pooled_units(
            torch.eye(2), torch.tensor([[0, 1]]), torch.tensor([[0.5, 0.5]])
        )
        assert units.tolist() == [[0.5, 0.5]]

    def test_the_host_layout_groups_the_slices(self, tmp_path: Path) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        style = PooledUnitsStyle(chunks, SliceMatchLayout())
        host = style.host_layout(4)
        block = HostBlock(np.array([[3, 9, 10, 11], [2, 3, 7, 8]]))

        order = host.laid_out(block, np.arange(2), _generator())

        assert host.group_sizes == (2, 2) and host.rows_per_example == 4
        assert order.rows.shape == (2, 4)
        assert style.device_task(order, 9, None, _COPIES).members.shape == (4, 2)

    def test_loss_falls_when_units_match(self, tmp_path: Path) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        layout = CardInContextsLayout()
        style = PooledUnitsStyle(chunks, layout)
        rows = np.array([[3, 9, 10], [2, 7, 8]])[:, layout.example_columns(3)]
        task = style.device_task(
            ContrastivePassPart(np.arange(2), rows), 8, None, _COPIES
        )
        # Deck 0's anchor outputs point one way, deck 1's another
        embeddings = torch.zeros(8, 2)
        embeddings[[0, 2]] = torch.tensor([1.0, 0.0])
        embeddings[[4, 6]] = torch.tensor([0.0, 1.0])
        loss = style.task_loss(embeddings, task, 0.1)
        assert float(loss.value) < float(loss.baseline)
        # Each anchor: one positive, two negatives
        assert float(loss.baseline) == pytest.approx(math.log(3))


@pytest.fixture
def decks(tmp_path: Path) -> DeckPositives:
    context = build_context(tmp_path)
    table = context.deck_tables.table_of(MTG)
    return DeckPositives(table, context.card_snapshots[GameId.MTG].card_count, 2, CPU)


class TestDeckMembership:
    def test_a_block_carries_its_deck_ids(self, decks: DeckPositives) -> None:
        block = decks.host_positives().block_of(
            Split.TRAIN, np.array([0, 1, 1, 0]), _generator()
        )
        assert block.membership_ids is not None
        assert set(block.membership_ids.tolist()) <= {0, 1}

    def test_holds_checks_every_entry_of_the_deck(self, decks: DeckPositives) -> None:
        ids = np.array([0, 1, 3])
        rows = np.array([[3, 2], [2, 10], [12, 0]])
        held = decks.host_membership().holds(ids, rows)
        assert held.tolist() == [[True, False], [True, False], [True, False]]


class TestOddOneOutStyle:
    def _style(self, tmp_path: Path, decks: DeckPositives) -> OddOneOutStyle:
        return OddOneOutStyle(
            build_context(tmp_path).tables.chunks_of(GameId.MTG), decks
        )

    def test_the_intruder_is_from_another_deck_and_not_the_host(
        self, tmp_path: Path, decks: DeckPositives
    ) -> None:
        host_layout = self._style(tmp_path / "x", decks).host_layout(2)
        deck_ids = np.array([0, 3, 2])
        block = HostBlock(np.array([[3, 9], [2, 7], [0, 1]]), membership_ids=deck_ids)
        for seed in range(10):
            order = host_layout.laid_out(block, np.arange(3), _generator(seed))
            assert order.intruders is not None
            for g, place in enumerate(order.intruders.places.tolist()):
                if order.intruders.valid[g]:
                    intruder = int(order.rows[g, place])
                    assert intruder not in DECKS[int(deck_ids[g])]

    def test_one_block_row_has_no_intruder(
        self, tmp_path: Path, decks: DeckPositives
    ) -> None:
        style = self._style(tmp_path / "x", decks)
        block = HostBlock(np.array([[3, 9]]), membership_ids=np.array([0]))
        order = style.host_layout(2).laid_out(block, np.arange(1), _generator())
        task = style.device_task(order, 3, None, _COPIES)
        loss = style.task_loss(torch.randn(3, 4), task, 0.07)
        assert float(loss.value) == 0.0 and float(loss.baseline) == 0.0

    def test_a_misfit_intruder_lowers_the_loss(
        self, tmp_path: Path, decks: DeckPositives
    ) -> None:
        style = self._style(tmp_path / "x", decks)
        block = HostBlock(np.array([[3, 9], [0, 1]]), membership_ids=np.array([0, 2]))
        order = style.host_layout(2).laid_out(block, np.arange(2), _generator())
        task = style.device_task(order, 6, None, _COPIES)
        assert bool(task.valid.all())
        embeddings = torch.tensor([1.0, 0.0]).repeat(6, 1)
        for g, place in enumerate(task.intruders.tolist()):
            embeddings[3 * g + place] = torch.tensor([-1.0, 0.0])
        loss = style.task_loss(embeddings, task, 0.1)
        assert float(loss.baseline) == pytest.approx(math.log(3))
        assert float(loss.value) < 0.1

    def test_a_block_without_membership_ids_is_refused(
        self, tmp_path: Path, decks: DeckPositives
    ) -> None:
        host_layout = self._style(tmp_path / "x", decks).host_layout(2)
        with pytest.raises(ValueError, match="membership_ids"):
            host_layout.laid_out(
                HostBlock(np.array([[3, 9]])), np.arange(1), _generator()
            )


class TestSpecs:
    @pytest.mark.parametrize(
        ("style", "per_group"),
        [
            (ContrastiveStyleKind.MISSING_CARD, 3),
            (ContrastiveStyleKind.ODD_ONE_OUT, 2),
            (ContrastiveStyleKind.CROSS_SLICE, 2),
            (ContrastiveStyleKind.SLICE_MATCH, 2),
            (ContrastiveStyleKind.CARD_IN_CONTEXTS, 3),
        ],
    )
    def test_every_group_style_trains_and_scores(
        self, tmp_path: Path, style: ContrastiveStyleKind, per_group: int
    ) -> None:
        dojo = _spec(style, per_group).built(build_context(tmp_path))
        step = contrastive_step(dojo, Split.TRAIN, 4, 16)
        assert step.candidates.example_count == 4
        loss = dojo.task_loss(torch.randn(16, 4, requires_grad=True), step.task)
        assert torch.isfinite(loss.value)
        scoring = contrastive_step(dojo, Split.VALIDATION, 4, 16, pass_examples=4)
        assert scoring.candidates.example_count > 0

    def test_a_group_style_over_self_pairs_is_refused(self) -> None:
        with pytest.raises(ValueError, match="decks only"):
            _spec(
                ContrastiveStyleKind.SLICE_MATCH,
                2,
                positives=SelfPairPositivesSpec("jitter"),
            )

    def test_a_per_group_the_style_cannot_lay_out_is_refused(self) -> None:
        with pytest.raises(ValueError, match="decks.card_in_contexts"):
            _spec(ContrastiveStyleKind.CARD_IN_CONTEXTS, 2)

    def test_the_kinds_parse_with_their_style(self) -> None:
        entry = {"name": "decks.mtg", "kind": "decks.odd_one_out", "game": "mtg"}
        (spec,) = parse_dojo_specs(
            [ConfigSection(entry, "dojos.0")], RESIDENT_DOJO_KINDS
        )
        assert isinstance(spec, ContrastiveDojoSpec)
        assert spec.style is ContrastiveStyleKind.ODD_ONE_OUT
