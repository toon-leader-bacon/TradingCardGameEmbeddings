"""What the resident trainer records per round beside the object path's
RoundReport: the window, every unit's tier and the VRAM peak."""

from typing import Mapping, NamedTuple, Protocol, runtime_checkable

from src.dojos.resident.stage_tier import StageTier
from src.training.recording.run_listener import RunListener
from src.training.resident.stage_manager import StageUnit, StageWindow


class ResidentRoundRecord(NamedTuple):
    """One round's residency.

    phase, round_index: as the round's RoundReport.
    window: the dojos resident this round.
    tiers: every unit's tier.
    vram_peak_bytes: the device's peak allocation this round (0 off CUDA).
    """

    phase: str
    round_index: int
    window: StageWindow
    tiers: Mapping[StageUnit, StageTier]
    vram_peak_bytes: int


@runtime_checkable
class ResidentRunListener(RunListener, Protocol):
    """A RunListener that also takes the resident round record; the
    trainer picks such listeners out with isinstance."""

    def on_resident_round(self, record: ResidentRoundRecord) -> None:
        """Inputs: record. Output: none. Side effects: the listener's.
        Exceptions: any (the trainer logs and continues)."""
        ...
