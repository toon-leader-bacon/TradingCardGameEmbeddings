"""What the resident trainer records per round beside the object path's
RoundReport: the training windows, the sweep's report, every unit's tier,
the VRAM peak and the round scores."""

from typing import Mapping, NamedTuple, Protocol, runtime_checkable

from src.dojos.resident.stage_tier import StageTier
from src.training.recording.reports import RoundReport
from src.training.recording.run_listener import RunListener
from src.training.resident.stage_units import StageUnit
from src.training.resident.stage_windows import TrainingWindow


class ResidentRoundRecord(NamedTuple):
    """One round's residency.

    phase, round_index: as the round's RoundReport.
    windows: the training windows in force this round, in order (several
        when boundaries fell inside it; never the sweep's validation
        windows).
    sweep: the sweep's report on a swept round (every diet and held-out
        dojo scored at the same weights; the best checkpoint's report),
        None otherwise.
    tiers: every unit's tier at round end.
    vram_peak_bytes: the device's peak allocation this round (0 off CUDA).
    scores: the round scorers' scalars (empty unless swept with scorers).
    """

    phase: str
    round_index: int
    windows: tuple[TrainingWindow, ...]
    sweep: RoundReport | None
    tiers: Mapping[StageUnit, StageTier]
    vram_peak_bytes: int
    scores: Mapping[str, float] = {}


@runtime_checkable
class ResidentRunListener(RunListener, Protocol):
    """A RunListener that also takes the resident round record; the
    trainer picks such listeners out with isinstance."""

    def on_resident_round(self, record: ResidentRoundRecord) -> None:
        """Inputs: record. Output: none. Side effects: the listener's.
        Exceptions: any (the trainer logs and continues)."""
        ...
