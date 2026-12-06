"""Tests for the GroupAttention context stage, its attention bias and the
shared attention stack (seeded: torch.manual_seed before every build and
draw)."""

import pytest
import torch
import torch.nn as nn

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.encoder_model.chunked.card_groups import CardGroups
from src.encoder_model.chunked.context_stages import (
    ContextStage,
    GroupAttention,
    NoContext,
    context_stage_of,
    group_attention_bias,
)
from src.encoder_model.group_attention_encoder import build_group_attention_encoder
from src.encoder_model.group_attention_spec import GroupAttentionSpec
from src.encoder_model.multi_card_model import MultiCardModel
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    FrozenEncoderSpec,
    MeanReaderSpec,
    ResidualMlpHeadSpec,
)
from tests.encoder_model.fakes import fake_card_pipeline

_CPU = torch.device("cpu")
_WIDTH = 16
# Small and dropout-free unless a test says otherwise
_SPEC = GroupAttentionSpec(num_layers=2, num_heads=4, ffn_dim=32, dropout=0.0)
_TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}


def _groups(ids: list[int], copies: list[float] | None = None) -> CardGroups:
    """CardGroups from host lists (copies all 1 when None)."""
    return CardGroups(
        torch.tensor(ids, dtype=torch.int32),
        torch.tensor(copies or [1.0] * len(ids), dtype=torch.float32),
    )


def _stage(spec: GroupAttentionSpec = _SPEC, seed: int = 0) -> GroupAttention:
    """A GroupAttention at _WIDTH built under seed, in eval mode."""
    torch.manual_seed(seed)
    return GroupAttention(_WIDTH, spec).eval()


def _random_grouping(seed: int) -> tuple[list[int], list[list[int]]]:
    """8 random groups of sizes 1-5 over a shuffled batch: (group id per
    row, each group's row indices)."""
    generator = torch.Generator().manual_seed(seed)
    sizes = torch.randint(1, 6, (8,), generator=generator).tolist()
    ids = [group for group, size in enumerate(sizes) for _ in range(size)]
    order = torch.randperm(len(ids), generator=generator).tolist()
    ids = [ids[index] for index in order]
    members = [[row for row, group in enumerate(ids) if group == g] for g in range(8)]
    return ids, members


class TestGroupAttentionSpecWidth:
    def test_a_width_the_heads_divide_is_accepted(self) -> None:
        GroupAttentionSpec(num_heads=4).require_fits_width(256)

    @pytest.mark.parametrize("width", [0, -4, 6])
    def test_a_width_below_one_or_not_divided_is_refused(self, width: int) -> None:
        with pytest.raises(ValueError, match=f"num_heads \\(4\\) divides, got {width}"):
            GroupAttentionSpec(num_heads=4).require_fits_width(width)


class TestGroupAttentionEncoder:
    def test_builds_the_layers_the_spec_names(self) -> None:
        torch.manual_seed(0)
        encoder = build_group_attention_encoder(_WIDTH, _SPEC)

        assert encoder.num_layers == 2
        layer = encoder.layers[0]
        assert isinstance(layer, nn.TransformerEncoderLayer)
        assert layer.self_attn.num_heads == 4
        assert layer.linear1.out_features == 32
        assert layer.norm_first is True

    def test_heads_that_do_not_divide_the_width_are_refused(self) -> None:
        """ValueError naming both numbers, not torch's AssertionError."""
        with pytest.raises(ValueError, match="num_heads \\(4\\) divides, got 6"):
            build_group_attention_encoder(6, _SPEC)

    def test_a_width_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="got 0"):
            build_group_attention_encoder(0, _SPEC)

    def test_the_stack_ends_in_a_layer_norm_without_gain_or_bias(self) -> None:
        torch.manual_seed(0)
        encoder = build_group_attention_encoder(_WIDTH, _SPEC)

        assert isinstance(encoder.norm, nn.LayerNorm)
        assert encoder.norm.weight is None and encoder.norm.bias is None

    def test_a_chunked_spec_with_unfit_heads_is_refused_at_load(self) -> None:
        """ChunkedModelSpec: head size 256, num_heads 3 -> ValueError."""
        with pytest.raises(ValueError, match="num_heads \\(3\\) divides, got 256"):
            ChunkedModelSpec(
                chunker=ChunkerKind.FIELD,
                chunker_version=1,
                frozen=FrozenEncoderSpec("answerdotai/ModernBERT-base", None, "fp32"),
                key_normalization=None,
                reader=MeanReaderSpec(),
                head=ResidualMlpHeadSpec(256, 512, 3),
                context=GroupAttentionSpec(num_heads=3),
            )

    def test_multi_card_model_refuses_unfit_heads_with_value_error(self) -> None:
        with pytest.raises(ValueError, match="num_heads \\(4\\) divides, got 6"):
            MultiCardModel(fake_card_pipeline(6), num_heads=4)


class TestGroupAttentionBias:
    def test_same_group_keys_get_log_copies_and_others_minus_infinity(self) -> None:
        """The docstring example: ids [0, 0, 1], copies [1, 2, 1]."""
        bias = group_attention_bias(_groups([0, 0, 1], [1.0, 2.0, 1.0]), torch.float32)

        log2 = torch.log(torch.tensor(2.0)).item()
        inf = float("inf")
        expected = torch.tensor(
            [[0.0, log2, -inf], [0.0, log2, -inf], [-inf, -inf, 0.0]]
        )
        torch.testing.assert_close(bias, expected)

    def test_singletons_are_a_diagonal_of_zeros(self) -> None:
        bias = group_attention_bias(CardGroups.singletons(3, _CPU), torch.float32)

        assert torch.equal(torch.diagonal(bias), torch.zeros(3))
        off_diagonal = bias[~torch.eye(3, dtype=torch.bool)]
        assert torch.all(torch.isneginf(off_diagonal))

    def test_the_bias_takes_the_dtype_and_device_asked_for(self) -> None:
        bias = group_attention_bias(_groups([0, 0], [1.0, 3.0]), torch.float16)

        assert bias.dtype == torch.float16
        assert bias.device == _CPU
        assert bias.shape == (2, 2)

    def test_no_cards_is_an_empty_bias(self) -> None:
        bias = group_attention_bias(CardGroups.singletons(0, _CPU), torch.float32)

        assert bias.shape == (0, 0)


class TestGroupAttention:
    def test_keeps_the_width(self) -> None:
        stage = _stage()
        torch.manual_seed(1)

        output = stage(torch.randn(5, _WIDTH), _groups([0, 0, 1, 1, 1]))

        assert stage.input_dim == stage.output_dim == _WIDTH
        assert output.shape == (5, _WIDTH)
        assert output.dtype == torch.float32

    def test_context_stage_of_builds_it_from_its_spec(self) -> None:
        torch.manual_seed(0)
        stage = context_stage_of(_SPEC, _WIDTH)

        assert isinstance(stage, GroupAttention)
        assert stage.output_dim == _WIDTH

    @pytest.mark.parametrize("kind", ["no_context", "group_attention"])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_changing_one_group_leaves_every_other_group_unchanged(
        self, kind: str, seed: int
    ) -> None:
        """The invariant, for both stages, exact (eval mode, one
        device): random groups of sizes 1-5, one group's rows redrawn;
        every other row bitwise equal."""
        stage: ContextStage = NoContext(_WIDTH) if kind == "no_context" else _stage()
        ids, members = _random_grouping(seed)
        groups = _groups(ids)
        torch.manual_seed(seed)
        embeddings = torch.randn(len(ids), _WIDTH)
        changed = embeddings.clone()
        changed[members[3]] = torch.randn(len(members[3]), _WIDTH)

        with torch.no_grad():
            before = stage(embeddings, groups)
            after = stage(changed, groups)

        others = [row for row in range(len(ids)) if row not in members[3]]
        assert torch.equal(before[others], after[others])

    def test_the_invariant_holds_in_train_mode_under_one_generator_state(
        self,
    ) -> None:
        """dropout 0.1: same seed before both forwards -> other groups
        unchanged."""
        stage = _stage(GroupAttentionSpec(2, 4, 32, dropout=0.1)).train()
        ids, members = _random_grouping(5)
        groups = _groups(ids)
        torch.manual_seed(5)
        embeddings = torch.randn(len(ids), _WIDTH)
        changed = embeddings.clone()
        changed[members[0]] = torch.randn(len(members[0]), _WIDTH)

        torch.manual_seed(9)
        before = stage(embeddings, groups)
        torch.manual_seed(9)
        after = stage(changed, groups)

        others = [row for row in range(len(ids)) if row not in members[0]]
        assert torch.equal(before[others], after[others])

    def test_a_singleton_does_not_see_the_rest_of_the_batch(self) -> None:
        """A lone row's output equals the stage run on that row alone."""
        stage = _stage()
        torch.manual_seed(2)
        embeddings = torch.randn(4, _WIDTH)

        with torch.no_grad():
            batch = stage(embeddings, _groups([0, 0, 1, 0]))
            alone = stage(embeddings[2:3], _groups([7]))

        torch.testing.assert_close(batch[2:3], alone, **_TOLERANCE)

    def test_one_row_with_n_copies_acts_as_n_identical_rows(self) -> None:
        """Eval mode, within tolerance: a and b in one group; [a (copies
        3), b] vs [a, a, a, b] (copies 1), on a's and b's outputs."""
        stage = _stage()
        torch.manual_seed(3)
        a, b = torch.randn(2, _WIDTH)

        with torch.no_grad():
            weighted = stage(torch.stack([a, b]), _groups([0, 0], [3.0, 1.0]))
            multiset = stage(torch.stack([a, a, a, b]), _groups([0, 0, 0, 0]))

        torch.testing.assert_close(weighted[0], multiset[0], **_TOLERANCE)
        torch.testing.assert_close(weighted[1], multiset[3], **_TOLERANCE)

    def test_eval_without_grad_matches_the_path_with_grad(self) -> None:
        """Copies count in eval mode under no_grad too (torch's fused
        fast path, which drops finite mask terms, stays off), and the
        fast path flag is restored afterwards."""
        stage = _stage()
        torch.manual_seed(8)
        embeddings = torch.randn(4, _WIDTH)
        groups = _groups([0, 0, 0, 1], [3.0, 1.0, 2.0, 1.0])

        with torch.no_grad():
            without_grad = stage(embeddings, groups)
        with_grad = stage(embeddings, groups).detach()

        torch.testing.assert_close(without_grad, with_grad, **_TOLERANCE)
        assert torch.backends.mha.get_fastpath_enabled() is True

    def test_rows_of_a_group_may_come_in_any_order(self) -> None:
        """Interleaved group ids give the same per-row outputs as the
        grouped order (no positional encoding)."""
        stage = _stage()
        torch.manual_seed(4)
        embeddings = torch.randn(6, _WIDTH)
        order = [3, 0, 4, 1, 5, 2]

        with torch.no_grad():
            grouped = stage(embeddings, _groups([0, 0, 0, 1, 1, 1]))
            interleaved = stage(embeddings[order], _groups([1, 0, 1, 0, 1, 0]))

        torch.testing.assert_close(interleaved, grouped[order], **_TOLERANCE)

    def test_gradients_reach_every_row_of_a_group(self) -> None:
        stage = _stage()
        torch.manual_seed(5)
        embeddings = torch.randn(4, _WIDTH, requires_grad=True)

        # A fixed projection: a gainless layer norm's row sum is always 0
        projection = torch.randn(_WIDTH)
        (stage(embeddings, _groups([0, 0, 0, 1]))[0] * projection).sum().backward()

        assert embeddings.grad is not None
        row_gradients = embeddings.grad.abs().sum(dim=1)
        assert torch.all(row_gradients[:3] > 0)
        assert row_gradients[3] == 0

    def test_no_cards_gives_no_rows(self) -> None:
        stage = _stage()

        output = stage(torch.zeros(0, _WIDTH), CardGroups.singletons(0, _CPU))

        assert output.shape == (0, _WIDTH)


class TestParityWithMultiCardModel:
    """The object path's MultiCardModel.self_attention, same settings and
    weights (its state_dict loaded into GroupAttention), run as one padded
    sequence per group with a key padding mask; copies 1 only; within a
    tolerance, not bitwise (different kernels)."""

    @staticmethod
    def _pair(norm_first: bool) -> tuple[MultiCardModel, GroupAttention]:
        """A MultiCardModel and a GroupAttention holding its weights."""
        torch.manual_seed(0)
        multi = MultiCardModel(
            fake_card_pipeline(_WIDTH),
            num_heads=4,
            num_layers=2,
            ffn_dim=32,
            dropout=0.0,
            norm_first=norm_first,
        ).eval()
        torch.manual_seed(1)
        spec = GroupAttentionSpec(2, 4, 32, dropout=0.0, norm_first=norm_first)
        stage = GroupAttention(_WIDTH, spec).eval()
        stage.self_attention.load_state_dict(multi.self_attention.state_dict())
        return multi, stage

    @pytest.mark.parametrize("norm_first", [True, False])
    def test_outputs_match_the_object_path_per_group(self, norm_first: bool) -> None:
        multi, stage = self._pair(norm_first)
        ids, members = _random_grouping(7)
        torch.manual_seed(7)
        embeddings = torch.randn(len(ids), _WIDTH)

        # The object path: one padded sequence per group
        longest = max(len(rows) for rows in members)
        cards = torch.zeros(len(members), longest, _WIDTH)
        mask = torch.zeros(len(members), longest, dtype=torch.bool)
        for group, rows in enumerate(members):
            cards[group, : len(rows)] = embeddings[rows]
            mask[group, : len(rows)] = True

        with torch.no_grad():
            reference = multi.contextualize(cards, mask)
            output = stage(embeddings, _groups(ids))

        for group, rows in enumerate(members):
            torch.testing.assert_close(
                output[rows], reference[group, : len(rows)], atol=1e-5, rtol=1e-4
            )

    def test_the_state_dict_loads_with_no_missing_or_extra_keys(self) -> None:
        multi, stage = self._pair(norm_first=True)

        missing, unexpected = stage.self_attention.load_state_dict(
            multi.self_attention.state_dict()
        )

        assert missing == [] and unexpected == []


class TestNoDeviceRead:
    @staticmethod
    def _on_gpu() -> tuple[GroupAttention, torch.Tensor, CardGroups]:
        """The stage, embeddings and groups on the GPU."""
        device = torch.device("cuda")
        stage = _stage().to(device)
        torch.manual_seed(6)
        embeddings = torch.randn(6, _WIDTH, device=device, requires_grad=True)
        groups = CardGroups(
            torch.tensor([0, 0, 1, 1, 1, 2], dtype=torch.int32, device=device),
            torch.tensor([1.0, 2.0, 1.0, 1.0, 3.0, 1.0], device=device),
        )
        return stage, embeddings, groups

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_forward_and_backward_pass_the_sync_guard(self) -> None:
        """Under torch.cuda.set_sync_debug_mode("error"), a forward and
        backward on the GPU raise nothing (is_causal=False, the bias built
        on the device)."""
        stage, embeddings, groups = self._on_gpu()
        stage.train()

        torch.cuda.set_sync_debug_mode("error")
        try:
            stage(embeddings, groups).sum().backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_an_eval_forward_without_grad_passes_the_sync_guard(self) -> None:
        """The eval route under no_grad (where torch would take its fused
        fast path, kept off by GroupAttention) raises nothing under the
        guard either."""
        stage, embeddings, groups = self._on_gpu()

        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.no_grad():
                stage(embeddings, groups)
        finally:
            torch.cuda.set_sync_debug_mode("default")
