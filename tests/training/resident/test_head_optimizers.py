"""Tests for HeadOptimizers: registration, renewal, learning rates,
state and its moves."""

import pytest
import torch
from torch import nn

from src.training.resident.head_optimizers import HeadOptimizers


def _head() -> nn.Module:
    torch.manual_seed(0)
    return nn.Linear(3, 2)


def _stepped(heads: HeadOptimizers, dojo: str, head: nn.Module) -> None:
    head(torch.ones(1, 3)).sum().backward()
    optimizer = heads.optimizer_of(dojo)
    assert optimizer is not None
    optimizer.step()


class TestRegister:
    def test_headless_has_no_optimizer(self) -> None:
        heads = HeadOptimizers()
        heads.register("decks", None)
        assert heads.optimizer_of("decks") is None

    def test_head_gets_a_fused_adamw(self) -> None:
        heads = HeadOptimizers()
        head = _head()
        heads.register("cards", head)
        optimizer = heads.optimizer_of("cards")
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.defaults["fused"]
        assert optimizer.param_groups[0]["params"] == list(head.parameters())

    def test_twice_is_refused(self) -> None:
        heads = HeadOptimizers()
        heads.register("decks", None)
        with pytest.raises(ValueError, match="already registered"):
            heads.register("decks", None)

    def test_head_without_trainable_parameters_is_refused(self) -> None:
        head = _head().requires_grad_(False)
        with pytest.raises(ValueError, match="no trainable parameter"):
            HeadOptimizers().register("cards", head)

    def test_unknown_dojo(self) -> None:
        with pytest.raises(KeyError):
            HeadOptimizers().optimizer_of("nobody")


class TestRenew:
    def test_moments_do_not_carry_over(self) -> None:
        heads = HeadOptimizers()
        head = _head()
        heads.register("cards", head)
        heads.set_learning_rate(0.1)
        _stepped(heads, "cards", head)
        old = heads.optimizer_of("cards")

        heads.renew("cards", head)

        new = heads.optimizer_of("cards")
        assert new is not old and new is not None
        assert not new.state
        assert new.param_groups[0]["lr"] == 0.1

    def test_headless_is_refused(self) -> None:
        heads = HeadOptimizers()
        heads.register("decks", None)
        with pytest.raises(ValueError, match="without a head"):
            heads.renew("decks", _head())

    def test_another_module_is_refused(self) -> None:
        heads = HeadOptimizers()
        heads.register("cards", _head())
        with pytest.raises(ValueError, match="other parameters"):
            heads.renew("cards", _head())


class TestLearningRate:
    def test_every_head_and_later_ones(self) -> None:
        heads = HeadOptimizers()
        heads.register("a", _head())
        heads.register("none", None)
        heads.set_learning_rate(0.25)
        heads.register("b", _head())
        for name in ("a", "b"):
            optimizer = heads.optimizer_of(name)
            assert optimizer is not None
            assert optimizer.param_groups[0]["lr"] == 0.25

    def test_negative_is_refused(self) -> None:
        with pytest.raises(ValueError, match="learning_rate"):
            HeadOptimizers().set_learning_rate(-1.0)

    def test_a_step_moves_the_head(self) -> None:
        heads = HeadOptimizers()
        head = _head()
        heads.register("cards", head)
        heads.set_learning_rate(0.1)
        before = head.weight.detach().clone()
        _stepped(heads, "cards", head)
        assert not torch.equal(head.weight, before)


class TestState:
    def test_state_dict_by_headed_dojo(self) -> None:
        heads = HeadOptimizers()
        heads.register("decks", None)
        heads.register("cards", _head())
        assert sorted(heads.state_dict()) == ["cards"]

    def test_multiplier(self) -> None:
        assert HeadOptimizers().state_multiplier() == 2

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a device")
    def test_state_follows_the_parameters(self) -> None:
        heads = HeadOptimizers()
        head = _head().to("cuda")
        heads.register("cards", head)
        heads.set_learning_rate(0.1)
        head(torch.ones(1, 3, device="cuda")).sum().backward()
        optimizer = heads.optimizer_of("cards")
        assert optimizer is not None
        optimizer.step()
        weight = head.weight

        head.to("cpu")
        heads.move_state_with_head("cards")
        torch.cuda.synchronize()

        assert head.weight is weight
        for parameter, state in optimizer.state.items():
            assert parameter.device.type == "cpu"
            for value in state.values():
                assert value.device.type == "cpu"
        # And back: a step on the device still works
        head.to("cuda")
        heads.move_state_with_head("cards")
        head(torch.ones(1, 3, device="cuda")).sum().backward()
        optimizer.step()

    def test_headless_move_is_nothing(self) -> None:
        heads = HeadOptimizers()
        heads.register("decks", None)
        heads.move_state_with_head("decks")
