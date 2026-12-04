import math

import pytest
import torch

from src.dojos.contrastive.contrastive_loss import (
    ContrastiveTemperature,
    clique_positive_mask,
    info_nce_loss,
    info_nce_masks,
    temperature_module,
)
from src.dojos.contrastive.contrastive_settings import ContrastiveSettings
from src.dojos.contrastive.styles.single_card import (
    SingleCardInfoNCELoss,
    SingleCardStyle,
)
from src.schema.padded_embeddings import PaddedEmbeddings


def _masks():
    positive = clique_positive_mask([[0, 1], [2, 3]], 4)
    return info_nce_masks(positive, [(i,) for i in range(4)], None)


class TestContrastiveTemperature:
    def test_a_fixed_temperature_is_the_exact_float_and_has_no_gradient(self) -> None:
        temperature = ContrastiveTemperature(0.07)

        assert temperature.current() == 0.07
        assert not temperature.log_scale.requires_grad

    def test_a_learnable_temperature_starts_at_its_initial_value(self) -> None:
        temperature = ContrastiveTemperature(0.07, learnable=True)

        current = temperature.current()

        assert isinstance(current, torch.Tensor)
        assert current.item() == pytest.approx(0.07)
        assert temperature.log_scale.requires_grad

    def test_a_learned_temperature_is_clamped_at_its_floor(self) -> None:
        temperature = ContrastiveTemperature(0.07, learnable=True, min_temperature=0.01)
        with torch.no_grad():
            temperature.log_scale.fill_(math.log(1e6))

        assert float(torch.as_tensor(temperature.current()).detach()) == pytest.approx(
            0.01
        )

    def test_reset_restores_the_initial_value(self) -> None:
        temperature = ContrastiveTemperature(0.2, learnable=True)
        with torch.no_grad():
            temperature.log_scale.add_(1.0)

        temperature.reset()

        assert float(torch.as_tensor(temperature.current()).detach()) == pytest.approx(
            0.2
        )

    @pytest.mark.parametrize(
        "initial, floor", [(0.0, 0.01), (-1.0, 0.01), (0.05, 0.1), (math.inf, 0.01)]
    )
    def test_rejects_a_bad_range(self, initial: float, floor: float) -> None:
        with pytest.raises(ValueError):
            ContrastiveTemperature(initial, min_temperature=floor)

    def test_a_float_becomes_a_fixed_module_and_a_module_is_kept(self) -> None:
        learnable = ContrastiveTemperature(0.1, learnable=True)

        assert temperature_module(0.1).current() == 0.1
        assert temperature_module(learnable) is learnable
        with pytest.raises(ValueError):
            temperature_module(0.0)


class TestLearnedTemperatureInTheLoss:
    def test_matches_the_fixed_loss_at_the_same_value(self) -> None:
        torch.manual_seed(0)
        units = torch.randn(4, 8)
        learned = ContrastiveTemperature(0.1, learnable=True).current()

        fixed_loss = info_nce_loss(units, _masks(), 0.1)
        learned_loss = info_nce_loss(units, _masks(), learned)

        assert learned_loss.item() == pytest.approx(fixed_loss.item(), rel=1e-5)

    def test_the_loss_trains_the_temperature(self) -> None:
        torch.manual_seed(0)
        temperature = ContrastiveTemperature(0.07, learnable=True)
        loss_fn = SingleCardInfoNCELoss(temperature)
        embeddings = PaddedEmbeddings.from_single_cards(torch.randn(4, 8))

        loss = loss_fn.calculate(embeddings, [(i,) for i in range(4)], [[0, 1], [2, 3]])
        loss.backward()

        assert temperature.log_scale.grad is not None
        assert temperature.log_scale.grad.item() != 0.0

    def test_a_style_builds_its_loss_with_the_given_temperature(self) -> None:
        temperature = ContrastiveTemperature(0.07, learnable=True)
        loss_fn = SingleCardStyle().contrastive_loss(temperature)
        embeddings = PaddedEmbeddings.from_single_cards(torch.randn(4, 8))

        loss_fn.calculate(
            embeddings, [(i,) for i in range(4)], [[0, 1], [2, 3]]
        ).backward()

        assert temperature.log_scale.grad is not None


class TestContrastiveSettings:
    def test_defaults_build_today_s_fixed_temperature(self) -> None:
        temperature = ContrastiveSettings().build_temperature()

        assert temperature.current() == 0.07
        assert not temperature.learnable

    def test_each_build_is_a_new_module(self) -> None:
        settings = ContrastiveSettings(learnable_temperature=True)

        assert settings.build_temperature() is not settings.build_temperature()

    def test_rejects_a_floor_above_the_temperature(self) -> None:
        with pytest.raises(ValueError, match="min_temperature"):
            ContrastiveSettings(temperature=0.05, min_temperature=0.1)
