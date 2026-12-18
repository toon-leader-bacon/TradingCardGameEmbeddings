"""Values the trainer emits: per-round reports, checkpoints, final result."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

from src.dojos.dojo import require_usable_baseline


class DojoStatus(Enum):
    """Whether a dojo is still in the diet (ACTIVE) or has stopped
    yielding learnable signal (SATURATED)."""

    ACTIVE = "active"
    SATURATED = "saturated"


@dataclass(frozen=True)
class SplitLoss:
    """One dojo's score on one split pass: its raw mean loss and the
    baseline it is judged against.

    loss: example-weighted mean loss, in the dojo's own units (regression
        dojos: standardized MSE, since their labels are z-scored).
    baseline_loss: example-weighted mean of the dojo's baseline_loss over
        the same batches; finite and > 0.
    normalized (derived, not stored): loss / baseline_loss; 1.0 = learned
        nothing, 0.0 = perfect. The number every cross-dojo decision uses
        (best checkpoint, saturation).
    """

    loss: float
    baseline_loss: float

    def __post_init__(self) -> None:
        """Side effects: none. Exceptions: ValueError if baseline_loss is
        not finite and > 0 (normalized would be undefined)."""
        require_usable_baseline(self.baseline_loss, "split loss")

    @property
    def normalized(self) -> float:
        """loss / baseline_loss. Side effects: none. Exceptions: none.

        Example:
            >>> SplitLoss(loss=0.3, baseline_loss=0.6).normalized
            0.5
        """
        return self.loss / self.baseline_loss


@dataclass(frozen=True)
class RoundReport:
    """State at the end of one round.

    per_dojo_validation_loss: VALIDATION SplitLoss (raw mean loss and baseline, so
        also normalized loss) of every registered dojo (diet or not,
        including held-out) that evaluated successfully this round; a dojo
        whose evaluation failed is omitted, not scored.
    statuses: ACTIVE/SATURATED for the current phase's dojos only.
    elapsed_seconds: monotonic wall-clock seconds from the start of
        Trainer.run() to this round's scoring, for loss-vs-time plots.
    held_out: the plan's held-out dojos. Their heads are never trained, so
        their VALIDATION loss is a random head's on the current encoder, not a
        learned score.
    """

    phase: str
    round_index: int
    step: int
    elapsed_seconds: float
    per_dojo_validation_loss: Mapping[str, SplitLoss]
    statuses: Mapping[str, DojoStatus]
    quarantined: frozenset[str]
    held_out: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CheckpointRecord:
    """Where a checkpoint landed. path: the checkpoint itself (the object
    trainer's state.pt, the resident trainer's checkpoint directory);
    encoder_path: its encoder-only weights; report: the round it saved."""

    path: Path
    encoder_path: Path
    report: RoundReport


@dataclass(frozen=True)
class TrainingResult:
    """final_report: the last completed round (None if none completed).
    best_checkpoint: the best round of the last phase that wrote a checkpoint
    (scores are only comparable within a phase); None if none was written.
    stopped_early_reason: why the run ended before finishing its plan (for
    example too many consecutive failures), else None."""

    final_report: RoundReport | None
    best_checkpoint: CheckpointRecord | None
    stopped_early_reason: str | None


def mean_normalized_validation_loss_over(
    report: RoundReport, dojo_names: tuple[str, ...]
) -> float:
    """The score used to pick a phase's best checkpoint (lower is better).

    Normalized (loss / baseline), so no dojo's loss scale decides it: 1.0
    for a dojo means it learned nothing.
    Inputs: report (RoundReport), dojo_names (the phase's diet dojos).
    Output: unweighted mean of those dojos' normalized VALIDATION losses.
    Side effects: none.
    Exceptions: none; named dojos missing from the report are ignored, and
        the score is +inf if none are present (never the best).

    Example:
        >>> mean_normalized_validation_loss_over(report, ("pick", "deck"))
        0.83
    """
    losses = [
        report.per_dojo_validation_loss[name].normalized
        for name in dojo_names
        if name in report.per_dojo_validation_loss
    ]
    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


def is_new_best(
    candidate: RoundReport, best: RoundReport | None, dojo_names: tuple[str, ...]
) -> bool:
    """Whether candidate becomes its phase's best checkpoint: it beats
    best (is_better_round), or there is no best yet and candidate scored
    at least one of dojo_names (a round scoring none is never the best).
    Both trainers' rule.

    Inputs: candidate, best (the phase's best round so far, or None),
        dojo_names (the phase's diet dojos).
    Output: bool. Side effects: none. Exceptions: none.

    Example:
        >>> is_new_best(report, None, ("pick", "deck"))
        True
    """
    if best is None:
        return mean_normalized_validation_loss_over(candidate, dojo_names) != float(
            "inf"
        )
    return is_better_round(candidate, best, dojo_names)


def is_better_round(
    candidate: RoundReport, incumbent: RoundReport, dojo_names: tuple[str, ...]
) -> bool:
    """Whether candidate beats incumbent, judged on the same dojos.

    Inputs: two reports and the phase's diet dojo names.
    Output: True if candidate's mean normalized VALIDATION loss is strictly lower,
        taken over only the dojos scored in BOTH reports (so a round where a
        hard dojo failed to evaluate cannot win by omission); False if they
        share none.
    Side effects: none. Exceptions: none.

    Example:
        >>> is_better_round(new_report, best_report, ("pick", "deck"))
        True
    """
    shared = tuple(
        name
        for name in dojo_names
        if name in candidate.per_dojo_validation_loss
        and name in incumbent.per_dojo_validation_loss
    )
    if not shared:
        return False
    return mean_normalized_validation_loss_over(
        candidate, shared
    ) < mean_normalized_validation_loss_over(incumbent, shared)
