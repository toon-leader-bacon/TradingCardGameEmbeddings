"""BankAdamW against torch.optim.AdamW: a moved head steps as AdamW over
its row would, a head that did not move is untouched (no momentum, no
decay, no count), a failed step moves nothing, and reset_head clears one
row's state."""

import copy

import torch
from torch import nn

from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_shapes import HeadShape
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
    assert optimizer._steps[name].tolist() == [1.0, 0.0, 1.0]
    for state, old in zip(
        optimizer._averages[name], stepped._averages[name], strict=True
    ):
        assert bool((state[1] == 0).all())
        assert torch.equal(state[0], old[0])
