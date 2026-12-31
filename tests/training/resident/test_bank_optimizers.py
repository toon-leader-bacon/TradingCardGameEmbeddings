"""BankAdamW against torch.optim.AdamW: a moved head steps as AdamW over
its row would, a head that did not move is untouched (no momentum, no
decay, no count), a failed step moves nothing, and reset_head clears one
row's state. The batched per-bank update equals the per-parameter one
bit for bit, and a bank where some parameter has no gradient updates
only the others.
"""

import copy

import pytest
import torch
from torch import nn

from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_shapes import HeadShape
from src.training.resident import bank_optimizers
from src.training.resident.bank_optimizers import BankAdamW

LR = 1e-2
STEPS = 5


def _bank() -> HeadBank:
    torch.manual_seed(0)
    heads = {f"d{i}": nn.Linear(3, 2) for i in range(3)}
    shape = HeadShape.of_head("R", "C", heads["d0"], {}, (), torch.float32, False)
    return HeadBank.of_heads(shape, heads)


def test_moved_rows_step_as_adamw_and_others_stay() -> None:
    bank = _bank()
    banks = HeadBanks([bank])
    optimizer = BankAdamW(banks)
    name = bank.shape.name
    rows = [
        {n: p[h].detach().clone().requires_grad_() for n, p in bank.named_parameters()}
        for h in range(3)
    ]
    references = [torch.optim.AdamW(list(r.values()), lr=LR) for r in rows]
    generator = torch.Generator().manual_seed(1)
    lr = torch.tensor(LR)

    for step in range(STEPS):
        moved = torch.tensor([True, step % 2 == 0, False])
        for parameter in bank.parameters():
            parameter.grad = torch.randn(parameter.shape, generator=generator)
        for head in range(3):
            if bool(moved[head]):
                for key, row in rows[head].items():
                    row.grad = dict(bank.named_parameters())[key].grad[head].clone()
                references[head].step()
        optimizer.step({name: moved}, lr, torch.tensor(False))

    for head in range(3):
        for key, row in rows[head].items():
            torch.testing.assert_close(dict(bank.named_parameters())[key][head], row)


def test_a_failed_step_moves_nothing() -> None:
    bank = _bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    before = [p.detach().clone() for p in bank.parameters()]
    for parameter in bank.parameters():
        parameter.grad = torch.ones_like(parameter)

    optimizer.step(
        {bank.shape.name: torch.ones(3, dtype=torch.bool)},
        torch.tensor(LR),
        torch.tensor(True),
    )

    for parameter, old in zip(bank.parameters(), before, strict=True):
        assert torch.equal(parameter, old)


def test_reset_head_clears_one_row_s_state() -> None:
    bank = _bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    for parameter in bank.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step(
        {bank.shape.name: torch.ones(3, dtype=torch.bool)},
        torch.tensor(LR),
        torch.tensor(False),
    )
    stepped = copy.deepcopy(optimizer)

    optimizer.reset_head(bank, "d1")

    name = bank.shape.name
    state, old = optimizer.state_dict(), stepped.state_dict()
    assert state["steps"][name].tolist() == [1.0, 0.0, 1.0]
    for moment in ("averages", "squares"):
        for now, before in zip(state[moment][name], old[moment][name], strict=True):
            assert bool((now[1] == 0).all())
            assert torch.equal(now[0], before[0])


def _mlp_bank() -> HeadBank:
    """A bank of three two-layer heads (four parameters each)."""
    torch.manual_seed(0)
    heads = {
        f"d{i}": nn.Sequential(nn.Linear(4, 5), nn.GELU(), nn.Linear(5, 3))
        for i in range(3)
    }
    shape = HeadShape.of_head("R", "C", heads["d0"], {}, (), torch.float32, False)
    return HeadBank.of_heads(shape, heads)


def _stepped(
    per_parameter: bool, monkeypatch: pytest.MonkeyPatch
) -> tuple[HeadBank, BankAdamW]:
    """An MLP bank and its optimizer after STEPS seeded steps, batched or
    per parameter."""
    if per_parameter:
        monkeypatch.setattr(bank_optimizers, "_every_gradient", lambda _: None)
    bank = _mlp_bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    generator = torch.Generator().manual_seed(2)
    for step in range(STEPS):
        for parameter in bank.parameters():
            parameter.grad = torch.randn(parameter.shape, generator=generator)
        moved = torch.tensor([True, step % 2 == 0, False])
        optimizer.step({bank.shape.name: moved}, torch.tensor(LR), torch.tensor(False))
    monkeypatch.undo()
    return bank, optimizer


def test_the_batched_update_equals_the_per_parameter_one_bitwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batched, batched_optimizer = _stepped(False, monkeypatch)
    each, each_optimizer = _stepped(True, monkeypatch)
    for one, other in zip(batched.parameters(), each.parameters(), strict=True):
        assert torch.equal(one, other)
    name = batched.shape.name
    state, other_state = batched_optimizer.state_dict(), each_optimizer.state_dict()
    assert torch.equal(state["steps"][name], other_state["steps"][name])
    for moment in ("averages", "squares"):
        for one, other in zip(
            state[moment][name], other_state[moment][name], strict=True
        ):
            assert torch.equal(one, other)


def test_a_failed_step_with_non_finite_gradients_moves_nothing() -> None:
    bank = _mlp_bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    before = [p.detach().clone() for p in bank.parameters()]
    for parameter in bank.parameters():
        parameter.grad = torch.full_like(parameter, float("nan"))

    optimizer.step(
        {bank.shape.name: torch.ones(3, dtype=torch.bool)},
        torch.tensor(LR),
        torch.tensor(True),
    )

    state = optimizer.state_dict()
    for parameter, old in zip(bank.parameters(), before, strict=True):
        assert torch.equal(parameter, old)
    for moment in ("averages", "squares"):
        assert all(bool((m == 0).all()) for m in state[moment][bank.shape.name])


def test_state_views_stay_tied_to_the_flat_state_after_a_deepcopy() -> None:
    bank = _mlp_bank()
    optimizer = copy.deepcopy(BankAdamW(HeadBanks([bank])))
    name = bank.shape.name
    optimizer.state_dict()["averages"][name][2].fill_(1.0)
    optimizer.reset_head(bank, "d0")
    averages = optimizer.state_dict()["averages"][name]
    assert bool((averages[2][0] == 0).all())
    assert bool((averages[2][1] == 1).all())


def test_a_parameter_without_a_gradient_is_left_alone() -> None:
    bank = _mlp_bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    parameters = list(bank.parameters())
    before = [p.detach().clone() for p in parameters]
    for parameter in parameters[1:]:
        parameter.grad = torch.ones_like(parameter)

    optimizer.step(
        {bank.shape.name: torch.ones(3, dtype=torch.bool)},
        torch.tensor(LR),
        torch.tensor(False),
    )

    averages = optimizer.state_dict()["averages"][bank.shape.name]
    assert torch.equal(parameters[0], before[0])
    assert bool((averages[0] == 0).all())
    for parameter, old, average in zip(
        parameters[1:], before[1:], averages[1:], strict=True
    ):
        assert not torch.equal(parameter, old)
        assert bool((average != 0).all())


def test_a_loaded_state_steps_on_bit_for_bit() -> None:
    generator = torch.Generator().manual_seed(3)
    lr, ok = torch.tensor(LR), torch.tensor(False)
    moved = torch.tensor([True, True, False])
    bank = _mlp_bank()
    optimizer = BankAdamW(HeadBanks([bank]))
    name = bank.shape.name

    def gradients() -> None:
        for parameter in bank.parameters():
            parameter.grad = torch.randn(parameter.shape, generator=generator)

    gradients()
    optimizer.step({name: moved}, lr, ok)
    saved_bank = copy.deepcopy(bank)
    saved = copy.deepcopy(optimizer.state_dict())
    gradients()
    grads = [p.grad.clone() for p in bank.parameters()]
    optimizer.step({name: moved}, lr, ok)

    # A fresh optimizer over the saved bank, loaded, takes the same step
    loaded = BankAdamW(HeadBanks([saved_bank]))
    loaded.load_state_dict(saved)
    for parameter, grad in zip(saved_bank.parameters(), grads, strict=True):
        parameter.grad = grad
    loaded.step({name: moved}, lr, ok)
    for one, other in zip(bank.parameters(), saved_bank.parameters(), strict=True):
        assert torch.equal(one, other)


def test_a_state_of_other_hyperparameters_is_refused() -> None:
    bank = _mlp_bank()
    saved = BankAdamW(HeadBanks([bank]), weight_decay=0.5).state_dict()
    with pytest.raises(ValueError, match="hyperparameters"):
        BankAdamW(HeadBanks([bank])).load_state_dict(saved)
