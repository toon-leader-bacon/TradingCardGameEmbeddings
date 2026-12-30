"""The `step:` section's types (plans/archive/step_program.md, build step 5a):
which StepComposer fills the step program's TRAIN steps.

    step:
      mode: eager                         # default; graph: TRAIN steps captured and replayed
      pad_head_banks: false               # default; true: fewer banks, padded (exact)
      composer: {kind: one_dojo}          # default: the round schedule's dojo a step
      # or
      composer:
        kind: reserved_shares             # every step a mix of the active dojos
        draws_per_step: 8                 # k diet draws, each B / k cards and P / k slots
        serve_limit: 128                  # lessons served from the step's cards per dojo (0: off)
        serve_per_card: 1
        lesson_slack: 1.5                 # lesson budgets' margin over the expected shares

Parsed by config_parsing/step_parsing.py; used with run: engine: program
only.
"""

from dataclasses import dataclass
from enum import Enum


class StepMode(Enum):
    """How the step program runs a TRAIN step: EAGER calls it; GRAPH
    replays one captured graph of it (every bank graded; scoring stays
    eager)."""

    EAGER = "eager"
    GRAPH = "graph"


@dataclass(frozen=True)
class DojoOrderSettings:
    """composer kind one_dojo: the round schedule's dojo fills each step
    (DojoOrderComposer); no knobs."""


@dataclass(frozen=True)
class ShareSettings:
    """ReservedShares' knobs (the `step.composer` config).

    draws_per_step: k diet draws a step (>= 1). serve_limit: lessons a
    serving dojo may be served a step (>= 0; 0 turns serving off).
    serve_per_card: lessons per distinct card (>= 1). lesson_slack: the
    lesson budgets' margin over the expected share (>= 1.0; run
    assembly's, program_assembly.py).
    """

    draws_per_step: int = 8
    serve_limit: int = 128
    serve_per_card: int = 1
    lesson_slack: float = 1.5

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for a value out of range."""
        if self.draws_per_step < 1:
            raise ValueError(f"draws_per_step is >= 1, got {self.draws_per_step}")
        if self.serve_limit < 0:
            raise ValueError(f"serve_limit is >= 0, got {self.serve_limit}")
        if self.serve_per_card < 1:
            raise ValueError(f"serve_per_card is >= 1, got {self.serve_per_card}")
        if self.lesson_slack < 1.0:
            raise ValueError(f"lesson_slack is >= 1.0, got {self.lesson_slack}")


# The `step.composer` variants (union, by kind)
ComposerSettings = DojoOrderSettings | ShareSettings


@dataclass(frozen=True)
class StepSettings:
    """The `step:` section. composer: which StepComposer fills the step
    program's TRAIN steps (default one_dojo). mode: eager (default) or
    graph. pad_head_banks: pad heads whose loss is one function up to a
    width into one bank each (class readouts; masked vectors with MSE
    regressions), every dojo's loss unchanged
    (src/dojos/resident/metric/padded_heads.py); default off."""

    composer: ComposerSettings = DojoOrderSettings()
    mode: StepMode = StepMode.EAGER
    pad_head_banks: bool = False
