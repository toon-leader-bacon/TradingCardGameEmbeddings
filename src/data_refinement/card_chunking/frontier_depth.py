"""FrontierDepth: how far down a card's chunk tree a reader's pointers
start (a base depth) or an expansion reaches. Parsed once from a config
int and shared by every depth knob.

A node's frontier at depth k is the nodes k levels below it, plus any
leaf reached sooner (a leaf is its own frontier at every depth). Config
spells AllLeaves, the frontier at full depth, as -1.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Levels:
    """The frontier count levels down (0: the node itself)."""

    count: int

    def __post_init__(self) -> None:
        """Refuse a negative count.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for count < 0.
        """
        if self.count < 0:
            raise ValueError(f"a depth is at least 0 levels, got {self.count}")


@dataclass(frozen=True)
class AllLeaves:
    """The frontier at full depth: every leaf below the node."""


FrontierDepth = Levels | AllLeaves

# The root (the whole card) and the top-level fields: the only base
# depths the device gathers until the step planner
ROOT_DEPTH = Levels(0)
FIELD_DEPTH = Levels(1)

# Config's spelling of AllLeaves
_ALL_LEAVES_VALUE = -1


def frontier_depth_of(value: int) -> FrontierDepth:
    """A config int as a FrontierDepth: k >= 0 is Levels(k), -1 is
    AllLeaves.

    Inputs: value. Output: FrontierDepth. Side effects: none.
    Exceptions: ValueError for any value below -1.

    Example:
        >>> frontier_depth_of(-1)
        AllLeaves()
    """
    if value == _ALL_LEAVES_VALUE:
        return AllLeaves()
    if value < _ALL_LEAVES_VALUE:
        raise ValueError(f"a depth is -1 (every leaf) or at least 0, got {value}")
    return Levels(value)


def depth_value_of(depth: FrontierDepth) -> int:
    """depth as its config int (frontier_depth_of's inverse).

    Inputs: depth. Output: int (-1 for AllLeaves). Side effects: none.
    Exceptions: none.

    Example:
        >>> depth_value_of(FIELD_DEPTH)
        1
    """
    if isinstance(depth, AllLeaves):
        return _ALL_LEAVES_VALUE
    return depth.count
