import pytest
import torch

from src.dojos.contrastive.contrastive_loss import (
    UnitCentering,
    centering_module,
    clique_positive_mask,
    info_nce_loss,
    info_nce_masks,
)
from src.dojos.contrastive.contrastive_settings import ContrastiveSettings
from src.dojos.contrastive.styles.single_card import (
    SingleCardInfoNCELoss,
    SingleCardStyle,
)
from src.schema.padded_embeddings import PaddedEmbeddings


def _units() -> torch.Tensor:
    return torch.tensor([[1.0, 2.0], [3.0, 2.0], [5.0, 8.0]])


def _identities(count: int) -> list[tuple]:
    return [(i,) for i in range(count)]


class TestUnitCentering:
    def test_none_leaves_the_units_alone(self) -> None:
        units = _units()

        assert UnitCentering("none")(units) is units
        assert centering_module(None).kind == "none"

    def test_batch_subtracts_the_batch_mean(self) -> None:
        centered = UnitCentering("batch")(_units())

        assert torch.allclose(centered.mean(dim=0), torch.zeros(2))
        assert torch.allclose(centered[0], torch.tensor([-2.0, -2.0]))

    def test_running_centers_the_first_batch_with_its_own_mean(self) -> None:
        centering = UnitCentering("running", momentum=0.5)

        centered = centering(_units())

        assert torch.allclose(centered.mean(dim=0), torch.zeros(2))
        assert torch.allclose(centering.center, torch.tensor([3.0, 4.0]))

    def test_running_uses_the_center_before_this_batch_updates_it(self) -> None:
        centering = UnitCentering("running", momentum=0.5)
        centering(_units())  # center (3, 4)

        centered = centering(torch.tensor([[7.0, 4.0], [7.0, 4.0]]))

        assert torch.allclose(centered[0], torch.tensor([4.0, 0.0]))
        # 0.5 x (3, 4) + 0.5 x (7, 4)
        assert torch.allclose(centering.center, torch.tensor([5.0, 4.0]))

    def test_running_does_not_move_without_gradients(self) -> None:
        centering = UnitCentering("running", momentum=0.5)
        centering(_units())

        with torch.no_grad():
            centered = centering(torch.tensor([[7.0, 4.0], [7.0, 4.0]]))

        assert torch.allclose(centering.center, torch.tensor([3.0, 4.0]))
        assert torch.allclose(centered[0], torch.tensor([4.0, 0.0]))

    def test_running_before_any_training_batch_centers_with_the_batch_mean(
        self,
    ) -> None:
        centering = UnitCentering("running")

        with torch.no_grad():
            centered = centering(_units())

        assert torch.allclose(centered.mean(dim=0), torch.zeros(2))
        assert centering.center.numel() == 0

    def test_reset_forgets_the_running_center(self) -> None:
        centering = UnitCentering("running")
        centering(_units())

        centering.reset()

        assert centering.center.numel() == 0

    def test_the_center_is_a_buffer_not_a_parameter(self) -> None:
        centering = UnitCentering("running")
        centering(_units())

        assert list(centering.parameters()) == []
        assert "center" in dict(centering.named_buffers())

    def test_rejects_an_unknown_kind_or_a_bad_momentum(self) -> None:
        with pytest.raises(ValueError, match="centering"):
            UnitCentering("whiten")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="momentum"):
            UnitCentering("running", momentum=1.0)


class TestCenteringInTheLoss:
    def test_a_shared_offset_cannot_hide_the_units_from_a_centered_loss(
        self,
    ) -> None:
        # Two cliques told apart by a small signal under a large offset:
        # centered, the loss sees the signal as if the offset were absent
        torch.manual_seed(0)
        signal = torch.randn(4, 8)
        offset = 100.0 * torch.ones(8)
        positive = clique_positive_mask([[0, 1], [2, 3]], 4)
        masks = info_nce_masks(positive, _identities(4), None)
        batch = UnitCentering("batch")

        offset_loss = info_nce_loss(batch(signal + offset), masks, 0.07)
        clean_loss = info_nce_loss(batch(signal), masks, 0.07)

        assert offset_loss.item() == pytest.approx(clean_loss.item(), rel=1e-4)

    def test_the_single_card_loss_centers_its_units(self) -> None:
        torch.manual_seed(0)
        cards = torch.randn(4, 8)
        cliques = [[0, 1], [2, 3]]
        centered = SingleCardInfoNCELoss(centering=UnitCentering("batch"))
        plain = SingleCardInfoNCELoss()

        shifted = PaddedEmbeddings.from_single_cards(cards + 50.0)
        expected = plain.calculate(
            PaddedEmbeddings.from_single_cards(cards - cards.mean(dim=0)),
            _identities(4),
            cliques,
        )

        actual = centered.calculate(shifted, _identities(4), cliques)
        assert actual.item() == pytest.approx(expected.item(), rel=1e-4)

    def test_a_style_passes_its_centering_to_the_loss(self) -> None:
        centering = UnitCentering("running")
        loss_fn = SingleCardStyle().contrastive_loss(0.07, centering)
        embeddings = PaddedEmbeddings.from_single_cards(torch.randn(4, 8))

        loss_fn.calculate(embeddings, _identities(4), [[0, 1], [2, 3]])

        assert centering.center.shape == (8,)


class TestCenteringSettings:
    def test_settings_build_a_new_centering_per_dojo(self) -> None:
        settings = ContrastiveSettings(centering="running", centering_momentum=0.8)

        first, second = settings.build_centering(), settings.build_centering()

        assert first is not second
        assert (first.kind, first.momentum) == ("running", 0.8)

    def test_the_default_is_no_centering(self) -> None:
        assert ContrastiveSettings().build_centering().kind == "none"

    def test_settings_reject_an_unknown_centering(self) -> None:
        with pytest.raises(ValueError, match="centering"):
            ContrastiveSettings(centering="whiten")  # type: ignore[arg-type]
