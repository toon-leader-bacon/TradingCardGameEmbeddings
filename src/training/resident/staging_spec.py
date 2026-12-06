"""The `staging:` section's specs: which staging policy chooses a phase's
training windows, and when sweeps validate every dojo.

Resident-only (TrainingPlan is shared with the object trainer). Parsed by
config_parsing/staging_parsing.py; the StageManager receives the policy
spec, the trainer the sweep spec.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FixedWindowSpec:
    """One training window per phase: every diet and held-out dojo."""


@dataclass(frozen=True)
class ExhaustionRotationSpec:
    """Rotate dojos through windows that fit; a trained dojo leaves once it
    has drawn passes x its TRAIN examples since it entered.

    passes: > 0 (fractions allowed).
    """

    passes: float = 1.0

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if passes is not > 0."""
        if not self.passes > 0:
            raise ValueError(f"passes must be > 0, got {self.passes}")


StagingPolicySpec = FixedWindowSpec | ExhaustionRotationSpec


@dataclass(frozen=True)
class SweepSpec:
    """When sweeps run and how much of each dojo they score.

    every_rounds: >= 1, counted within a phase from its first round.
    examples_per_dojo: >= 1, or None for the whole VALIDATION tables.
    """

    every_rounds: int = 1
    examples_per_dojo: int | None = None

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the out-of-range field."""
        if self.every_rounds < 1:
            raise ValueError(f"every_rounds must be >= 1, got {self.every_rounds}")
        if self.examples_per_dojo is not None and self.examples_per_dojo < 1:
            raise ValueError(
                f"examples_per_dojo must be >= 1 or null, got {self.examples_per_dojo}"
            )


@dataclass(frozen=True)
class StagingSpec:
    """policy: to the StageManager. sweep: to the trainer."""

    policy: StagingPolicySpec = field(default_factory=FixedWindowSpec)
    sweep: SweepSpec = field(default_factory=SweepSpec)
