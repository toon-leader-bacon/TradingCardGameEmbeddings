"""What one training step trains (plans/archive/step_program.md, build step 5a).

A StepOrder is the trainer's request to a StepEngine: a DojoOrder (one
dojo, the round schedule's draw: every engine that does not mix) or a
MixOrder (the window's active dojos; the engine's composer picks the
step's mix). Shared by the trainer, the engines and the composers;
as_dojo_order and as_mix_order are the one narrowing of each kind;
dojos_of names an order's dojos.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DojoOrder:
    """A step of one dojo (the round schedule's draw)."""

    dojo: str


@dataclass(frozen=True)
class MixOrder:
    """A mixed step over active (the window's trained dojos the tracker
    has ACTIVE, less the quarantined; the tracker's order, which the
    diet sampler draws over; never empty)."""

    active: tuple[str, ...]

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for an empty active."""
        if not self.active:
            raise ValueError("a mixed step needs at least one active dojo")


# What one step trains (union: DojoOrder | MixOrder)
StepOrder = DojoOrder | MixOrder


def as_dojo_order(order: StepOrder) -> DojoOrder:
    """order as a DojoOrder.

    Inputs: order. Output: DojoOrder. Side effects: none.
    Exceptions: TypeError for a MixOrder (the taker does not mix).

    Example:
        >>> as_dojo_order(DojoOrder("rarity.mtg")).dojo
        'rarity.mtg'
    """
    if not isinstance(order, DojoOrder):
        raise TypeError(f"a one-dojo step was wanted, got {order!r}")
    return order


def as_mix_order(order: StepOrder) -> MixOrder:
    """order as a MixOrder.

    Inputs: order. Output: MixOrder. Side effects: none.
    Exceptions: TypeError for a DojoOrder (the taker mixes).

    Example:
        >>> as_mix_order(MixOrder(("rarity.mtg",))).active
        ('rarity.mtg',)
    """
    if not isinstance(order, MixOrder):
        raise TypeError(f"a mixed step was wanted, got {order!r}")
    return order


def dojos_of(order: StepOrder) -> tuple[str, ...]:
    """Every dojo order names (what a raising step's failure is charged to).

    Inputs: order. Output: tuple of dojo names (never empty).
    Side effects: none. Exceptions: none.

    Example:
        >>> dojos_of(DojoOrder("rarity.mtg"))
        ('rarity.mtg',)
    """
    if isinstance(order, DojoOrder):
        return (order.dojo,)
    return order.active
