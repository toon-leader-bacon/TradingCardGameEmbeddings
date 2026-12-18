"""CardGroups: which cards of a batch attend to each other, as explicit
tensors.

Row i of a batch belongs to group group_ids[i]; rows with equal ids
attend to each other and no other rows do. copies[i] is how many copies
of its card row i stands for: a weighted deck has one row per distinct
card with copies n, a multiset deck one row per copy with copies 1. A
context stage adds log(copies) to a key's attention score, so one row
with copies n acts as n identical rows with copies 1.

Grouping is never inferred from nesting: the producer (training's
order composer, test helpers, the live path's singletons) builds it.
"""

from dataclasses import dataclass

import torch


# eq=False: a generated __eq__ would compare tensors elementwise, whose
# truth value is ambiguous; identity equality is what a batch part needs
@dataclass(frozen=True, eq=False)
class CardGroups:
    """The grouping of a batch of B cards (B may be 0, as a ChunkBatch's).

    group_ids: int32 [B]; equal ids share a group. Any values (they need
        not be contiguous or sorted).
    copies: float32 [B]; each >= 1 is the producer's contract, not
        checked (that would read the device). 0 on a lone row would make
        its attention row all -inf (NaN).
    """

    group_ids: torch.Tensor
    copies: torch.Tensor

    def __post_init__(self) -> None:
        """Refuse parts whose shapes, dtypes or devices disagree, from
        metadata only (no device read): group_ids must be 1-D int32,
        copies float32 of the same shape, both on one device.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming every disagreement.
        """
        group_ids, copies = self.group_ids, self.copies
        problems: list[str] = []
        if group_ids.dim() != 1 or group_ids.dtype != torch.int32:
            problems.append(f"group_ids are {group_ids.dtype} {tuple(group_ids.shape)}")
        if copies.dtype != torch.float32 or copies.shape != group_ids.shape:
            problems.append(f"copies are {copies.dtype} {tuple(copies.shape)}")
        if group_ids.device != copies.device:
            problems.append(f"parts are on {group_ids.device}, {copies.device}")
        if problems:
            raise ValueError(
                "CardGroups needs int32 group_ids [B] and float32 copies [B] on one "
                f"device: {'; '.join(problems)}"
            )

    @classmethod
    def singletons(cls, count: int, device: torch.device) -> "CardGroups":
        """Every card a group of its own, copies 1: the isolated view.

        Inputs: count (B, >= 0), device.
        Output: CardGroups with group_ids arange(count) and copies ones.
        Side effects: allocates two small tensors on device.
        Exceptions: ValueError if count < 0.

        Example:
            >>> CardGroups.singletons(3, torch.device("cpu")).group_ids
            tensor([0, 1, 2], dtype=torch.int32)
        """
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        return cls(
            torch.arange(count, dtype=torch.int32, device=device),
            torch.ones(count, dtype=torch.float32, device=device),
        )

    @property
    def card_count(self) -> int:
        """B. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.group_ids.shape[0])
