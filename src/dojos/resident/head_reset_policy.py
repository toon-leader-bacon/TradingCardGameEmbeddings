"""HeadResetPolicy (Strategy): when a dojo's head is reset, asked at
round end. A per-dojo setting from the dojo's config entry; a dojo
without a head takes NeverReset (the run's assembly refuses another)."""

from dataclasses import dataclass
from typing import Protocol


class HeadResetPolicy(Protocol):
    """Whether a dojo's head resets after a round."""

    def resets_now(self, round_index: int, newly_saturated: bool) -> bool:
        """Inputs: round_index (the round just ended, 0-based within its
            phase), newly_saturated (the dojo turned SATURATED this
            round).
        Output: bool. Side effects: none. Exceptions: none."""
        ...


@dataclass(frozen=True)
class NeverReset:
    """The head is never reset."""

    def resets_now(self, round_index: int, newly_saturated: bool) -> bool:
        """Always False. Inputs, side effects, exceptions: as
        HeadResetPolicy.

        Example:
            >>> NeverReset().resets_now(9, True)
            False
        """
        return False


@dataclass(frozen=True)
class ResetEveryRounds:
    """The head resets after every `every` rounds of a phase (rounds
    every - 1, 2 * every - 1, ...)."""

    every: int

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if every < 1."""
        if self.every < 1:
            raise ValueError(f"every must be >= 1, got {self.every}")

    def resets_now(self, round_index: int, newly_saturated: bool) -> bool:
        """True after every `every`-th round. Inputs, side effects,
        exceptions: as HeadResetPolicy.

        Example:
            >>> ResetEveryRounds(2).resets_now(1, False)
            True
        """
        return (round_index + 1) % self.every == 0


@dataclass(frozen=True)
class ResetOnSaturation:
    """The head resets on the round its dojo turns SATURATED (not again
    while it stays saturated)."""

    def resets_now(self, round_index: int, newly_saturated: bool) -> bool:
        """newly_saturated. Inputs, side effects, exceptions: as
        HeadResetPolicy.

        Example:
            >>> ResetOnSaturation().resets_now(3, True)
            True
        """
        return newly_saturated
