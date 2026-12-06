"""Tests for CardGroups and the context stages."""

import pytest
import torch

from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.context_stages import (
    NoContext,
    NoContextSpec,
    context_stage_of,
)
from src.encoder_model.group_attention_spec import GroupAttentionSpec

_CPU = torch.device("cpu")


class TestCardGroups:
    def test_singletons_put_every_card_alone_with_one_copy(self) -> None:
        groups = CardGroups.singletons(3, _CPU)

        assert torch.equal(groups.group_ids, torch.tensor([0, 1, 2], dtype=torch.int32))
        assert torch.equal(groups.copies, torch.ones(3))
        assert groups.card_count == 3

    def test_no_cards_is_an_empty_grouping(self) -> None:
        assert CardGroups.singletons(0, _CPU).card_count == 0

    def test_a_negative_count_is_refused(self) -> None:
        with pytest.raises(ValueError, match="count must be >= 0"):
            CardGroups.singletons(-1, _CPU)

    def test_ids_and_copies_are_taken_as_given(self) -> None:
        groups = CardGroups(
            torch.tensor([7, 7, 2], dtype=torch.int32), torch.tensor([1.0, 4.0, 1.0])
        )

        assert groups.card_count == 3

    @pytest.mark.parametrize(
        "group_ids, copies, problem",
        [
            (torch.zeros(3, dtype=torch.int64), torch.ones(3), "group_ids are"),
            (torch.zeros(1, 3, dtype=torch.int32), torch.ones(1, 3), "group_ids are"),
            (
                torch.zeros(3, dtype=torch.int32),
                torch.ones(3, dtype=torch.float64),
                "copies are",
            ),
            (torch.zeros(3, dtype=torch.int32), torch.ones(2), "copies are"),
        ],
    )
    def test_mismatched_parts_are_refused(
        self, group_ids: torch.Tensor, copies: torch.Tensor, problem: str
    ) -> None:
        with pytest.raises(ValueError, match=problem):
            CardGroups(group_ids, copies)


class TestNoContext:
    def test_returns_the_embeddings_unchanged(self) -> None:
        embeddings = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
        groups = CardGroups(torch.zeros(3, dtype=torch.int32), torch.ones(3))

        assert NoContext(4)(embeddings, groups) is embeddings

    def test_keeps_the_width_and_has_no_state(self) -> None:
        stage = NoContext(8)

        assert (stage.input_dim, stage.output_dim) == (8, 8)
        assert not stage.state_dict()

    def test_a_width_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="widths must be >= 1"):
            NoContext(0)


class TestContextStageOf:
    def test_no_context_spec_builds_no_context_at_the_width(self) -> None:
        stage = context_stage_of(NoContextSpec(), 256)

        assert isinstance(stage, NoContext)
        assert stage.output_dim == 256

    def test_group_attention_heads_must_divide_the_width(self) -> None:
        with pytest.raises(ValueError, match="divides, got 6"):
            context_stage_of(GroupAttentionSpec(num_heads=4), 6)
