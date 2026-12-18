"""DietMember: what the diet reads of a dojo. Both the object Dojo
(src/dojos/dojo.py) and ResidentDojo (src/dojos/resident/) satisfy it,
so the samplers, round schedule and share plan serve both trainers."""

from typing import Protocol, TypeVar

from src.schema.splits import Split


class DietMember(Protocol):
    """A dojo the diet can draw: its name and example counts."""

    @property
    def name(self) -> str:
        """The dojo's unique run name. Inputs: none. Output: str.
        Side effects: none. Exceptions: none."""
        ...

    def example_count(self, split: Split) -> int:
        """Examples on split. Inputs: split. Output: int >= 0.
        Side effects: may read data. Exceptions: the dojo's."""
        ...


# A sampler hands back the member it was given, typed as given
MemberT = TypeVar("MemberT", bound=DietMember)
