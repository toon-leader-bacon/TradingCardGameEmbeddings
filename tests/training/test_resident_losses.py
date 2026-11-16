import math

import pytest
import torch

from src.dojos.contrastive.contrastive_loss import (
    ComparisonMasks,
    constant_logit_baseline,
    constant_logit_baseline_on_device,
    cosine_logits,
    info_nce_loss,
    info_nce_on_device,
)
from src.schema.splits import Split
from src.training.resident_training.batch_source import GroupSource
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.losses import InfoNceLoss, TeacherKlLoss
from src.training.resident_training.sampling import (
    DeckSampler,
    NeighbourSampler,
    SamplerSpec,
    TrainingBatch,
)
from src.training.resident_training.target_table import TargetTable
from tests.training.resident_structures import (
    deck_groups,
    inputs_of,
    neighbour_lists,
    rows_of,
)

_ROWS = rows_of(12)


def _batch(seed: int = 0) -> TrainingBatch:
    tensors = GameTensors(
        inputs_of(_ROWS),
        SplitPositives(
            deck_groups(_ROWS, Split.TRAIN, [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            deck_groups(_ROWS, Split.TEST, [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ),
    )
    return DeckSampler(SamplerSpec(3, 2)).draw(
        tensors, Split.TRAIN, torch.Generator().manual_seed(seed)
    )


def _three_decks_batch() -> TrainingBatch:
    """The first seeded batch whose three slots hold three different decks
    (groups are drawn with replacement), so each anchor has 1 positive
    and 4 negatives."""
    for seed in range(100):
        batch = _batch(seed)
        if len(set(batch.rows.tolist())) == 6:
            return batch
    raise AssertionError("no seed drew three different decks")


def _targets(vectors: torch.Tensor) -> dict[Split, TargetTable]:
    covered = vectors.norm(dim=1) > 0
    return {
        split: TargetTable(_ROWS, split, vectors, covered)
        for split in (Split.TRAIN, Split.TEST)
    }


def _unit_targets(seed: int = 0) -> torch.Tensor:
    vectors = torch.randn(_ROWS.count, 5, generator=torch.Generator().manual_seed(seed))
    vectors[_ROWS.unknown_row] = 0
    return torch.nn.functional.normalize(vectors, dim=1)


class TestInfoNceCore:
    def test_the_device_core_is_info_nce_loss(self) -> None:
        batch = _batch()
        units = torch.randn(6, 4, generator=torch.Generator().manual_seed(1))

        masks = ComparisonMasks(batch.positives, batch.negatives)
        want = info_nce_loss(units, masks, 0.1)
        got = info_nce_on_device(
            cosine_logits(units, 0.1), batch.positives, batch.negatives
        )

        torch.testing.assert_close(got, want)

    def test_the_device_baseline_is_constant_logit_baseline(self) -> None:
        batch = _batch()

        got = constant_logit_baseline_on_device(batch.positives, batch.negatives)

        want = constant_logit_baseline(
            ComparisonMasks(batch.positives, batch.negatives)
        )
        assert got.item() == pytest.approx(want, rel=1e-6)

    def test_three_pairs_give_ln_5(self) -> None:
        # 3 groups of 2: each anchor has 1 positive and 4 negatives
        batch = _three_decks_batch()
        assert constant_logit_baseline_on_device(
            batch.positives, batch.negatives
        ).item() == pytest.approx(math.log(5))


class TestInfoNceLoss:
    def test_scores_the_batch_with_its_own_masks(self) -> None:
        batch = _three_decks_batch()
        embeddings = torch.randn(6, 4, generator=torch.Generator().manual_seed(2))

        value = InfoNceLoss(0.07)(embeddings, batch)

        masks = ComparisonMasks(batch.positives, batch.negatives)
        torch.testing.assert_close(value.loss, info_nce_loss(embeddings, masks, 0.07))
        assert value.baseline.item() == pytest.approx(math.log(5))

    def test_is_game_agnostic(self) -> None:
        loss = InfoNceLoss(0.07)
        assert loss.rows is None and loss.device is None

    @pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_bad_temperature_is_refused(self, temperature: float) -> None:
        with pytest.raises(ValueError, match="temperature"):
            InfoNceLoss(temperature)


class TestTeacherKlLoss:
    def test_a_student_equal_to_the_teacher_scores_zero(self) -> None:
        targets = _unit_targets()
        batch = _batch()
        loss = TeacherKlLoss(0.1, _targets(targets), _ROWS)

        value = loss(targets[batch.rows], batch)

        assert value.loss.item() == pytest.approx(0.0, abs=1e-5)
        assert value.baseline.item() > 0

    def test_a_uniform_student_scores_the_baseline(self) -> None:
        batch = _batch()
        loss = TeacherKlLoss(0.1, _targets(_unit_targets()), _ROWS)

        # Every embedding equal: every logit equal, a uniform softmax
        value = loss(torch.ones(6, 3), batch)

        assert value.loss.item() == pytest.approx(value.baseline.item(), rel=1e-5)

    def test_gradients_are_finite(self) -> None:
        batch = _batch()
        loss = TeacherKlLoss(0.1, _targets(_unit_targets()), _ROWS)
        embeddings = torch.randn(6, 3, requires_grad=True)

        loss(embeddings, batch).loss.backward()

        assert embeddings.grad is not None
        assert torch.isfinite(embeddings.grad).all()

    def test_a_card_drawn_twice_keeps_gradients_finite(self) -> None:
        # Card 5 in both groups: its two rows compare to neither each other
        tensors = GameTensors(
            inputs_of(_ROWS),
            SplitPositives(
                deck_groups(_ROWS, Split.TRAIN, [[1, 5], [5, 2]]),
                deck_groups(_ROWS, Split.TEST, [[1, 5], [5, 2]]),
            ),
        )
        batch = DeckSampler(SamplerSpec(2, 2)).draw(
            tensors, Split.TRAIN, torch.Generator().manual_seed(0)
        )
        assert (batch.rows == 5).sum() >= 1
        loss = TeacherKlLoss(0.1, _targets(_unit_targets()), _ROWS)
        embeddings = torch.randn(4, 3, requires_grad=True)

        value = loss(embeddings, batch)
        value.loss.backward()

        assert torch.isfinite(value.loss) and torch.isfinite(value.baseline)
        assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()

    def test_with_two_rows_of_one_card_both_still_score(self) -> None:
        batch = TrainingBatch(
            _ROWS.game,
            Split.TRAIN,
            torch.tensor([1, 5, 5, 2]),
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4, 4, dtype=torch.bool),
            torch.zeros(4, 4, dtype=torch.bool),
        )
        targets = _unit_targets()
        loss = TeacherKlLoss(0.1, _targets(targets), _ROWS)

        value = loss(targets[batch.rows], batch)

        assert value.loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_binds_to_its_games_rows_and_device(self) -> None:
        loss = TeacherKlLoss(0.1, _targets(_unit_targets()), _ROWS)
        assert loss.rows is _ROWS
        assert loss.device == torch.device("cpu")

    def test_a_missing_split_is_refused(self) -> None:
        tables = _targets(_unit_targets())
        del tables[Split.TEST]
        with pytest.raises(ValueError, match="test target table"):
            TeacherKlLoss(0.1, tables, _ROWS)

    def test_a_table_filed_under_another_split_is_refused(self) -> None:
        tables = _targets(_unit_targets())
        tables[Split.TEST] = tables[Split.TRAIN]
        with pytest.raises(ValueError, match="built for"):
            TeacherKlLoss(0.1, tables, _ROWS)

    def test_another_games_rows_are_refused(self) -> None:
        with pytest.raises(ValueError, match="target table"):
            TeacherKlLoss(0.1, _targets(_unit_targets()), rows_of(11))


class TestGroupSource:
    def _tensors(self, groups: list[list[int]]) -> GameTensors:
        return GameTensors(
            inputs_of(_ROWS),
            SplitPositives(
                deck_groups(_ROWS, Split.TRAIN, groups),
                deck_groups(_ROWS, Split.TEST, groups),
            ),
        )

    def test_draw_and_loss_delegate(self) -> None:
        source = GroupSource(
            "mtg.decks",
            1.0,
            self._tensors([[1, 2], [3, 4]]),
            DeckSampler(SamplerSpec(2, 2)),
            InfoNceLoss(0.07),
        )

        batch = source.draw(Split.TRAIN, torch.Generator().manual_seed(0))
        value = source.loss(torch.randn(4, 3), batch)

        assert batch.rows.shape == (4,)
        assert value.baseline.item() == pytest.approx(math.log(3))

    def test_fewer_groups_than_g_still_fill_a_batch(self) -> None:
        source = GroupSource(
            "mtg.decks",
            1.0,
            self._tensors([[1, 2], [3, 4]]),
            DeckSampler(SamplerSpec(5, 2)),
            InfoNceLoss(0.07),
        )

        batch = source.draw(Split.TRAIN, torch.Generator().manual_seed(0))

        assert batch.rows.shape == (10,)

    def test_groups_built_for_a_smaller_k_are_refused(self) -> None:
        with pytest.raises(ValueError, match="fewer than cards_per_group"):
            GroupSource(
                "mtg.decks",
                1.0,
                self._tensors([[1, 2, 3], [4, 5]]),
                DeckSampler(SamplerSpec(2, 3)),
                InfoNceLoss(0.07),
            )

    def test_a_star_needs_k_minus_one_neighbours(self) -> None:
        lists = {
            split: neighbour_lists(_ROWS, split, [1, 4], [[2, 3], [5]])
            for split in (Split.TRAIN, Split.TEST)
        }
        tensors = GameTensors(
            inputs_of(_ROWS), SplitPositives(lists[Split.TRAIN], lists[Split.TEST])
        )
        with pytest.raises(ValueError, match="holds 2 cards"):
            GroupSource(
                "mtg.teacher_neighbours",
                1.0,
                tensors,
                NeighbourSampler(SamplerSpec(2, 3), False),
                InfoNceLoss(0.07),
            )

    def test_a_loss_bound_to_another_game_is_refused(self) -> None:
        other = rows_of(11)
        vectors = torch.zeros(other.count, 2)
        tables = {
            split: TargetTable(
                other, split, vectors, torch.zeros(other.count, dtype=torch.bool)
            )
            for split in (Split.TRAIN, Split.TEST)
        }
        with pytest.raises(ValueError, match="loss targets"):
            GroupSource(
                "mtg.teacher_neighbours",
                1.0,
                self._tensors([[1, 2], [3, 4]]),
                DeckSampler(SamplerSpec(2, 2)),
                TeacherKlLoss(0.1, tables, other),
            )

    @pytest.mark.parametrize("weight", [-1.0, float("inf")])
    def test_a_bad_weight_is_refused(self, weight: float) -> None:
        with pytest.raises(ValueError, match="weight"):
            GroupSource(
                "mtg.decks",
                weight,
                self._tensors([[1, 2], [3, 4]]),
                DeckSampler(SamplerSpec(2, 2)),
                InfoNceLoss(0.07),
            )
