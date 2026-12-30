"""Profile a resident run's mixed TRAIN steps by named range.

    PYTHONPATH=. python scripts/profile_step.py configs/run.yaml \
        [--set key.path=value ...] [--warmup 10] [--steps 5] [--out DIR]

Assembles the run as scripts/run_resident_training.py does (the same
config, overrides and assembly), in eager mode (step.mode=eager is
appended to the overrides: a replayed graph hides the per-kernel detail),
then trains under torch.profiler through the trainer itself: --warmup
steps unrecorded, one profiler warm-up step, then --steps recorded TRAIN
steps, after which the run stops (no validation, no checkpoint). The
profiler records CPU activity, and CUDA activity on a GPU device. Writes
into --out (default data/profiles/<config stem>): ranges.csv, top.csv,
steps.csv (step_profiles.py) and trace.json (a chrome trace); the ranges
table is logged too. On CPU the leaf-op counts stand in for kernel
counts. The run must use run.engine program (the ranges are the step
program's), and its first phase's round must hold every step taken
(else --set phases.0.steps_per_round=...).
"""

import argparse
import dataclasses
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import torch
from torch.profiler import ProfilerActivity

from src.dojos.resident.planned_dojo import DrafterView
from src.run_logging import (
    LoggingSettings,
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    script_log_path,
    script_logger,
)
from src.training.config_parsing.config_document import (
    apply_overrides,
    read_config_document,
)
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.plan import Phase
from src.training.resident.resident_run_config import (
    ResidentRunConfig,
    StepEngineKind,
    parse_resident_run_config,
)
from src.training.resident.resident_trainer import ResidentTrainer, TrainerSettings
from src.training.resident.run_assembly import assemble_resident_run
from src.training.resident.runway import RunwayCounts, StepRequest
from src.training.resident.scoring import SplitScorer
from src.training.resident.step_engines import LearningRates, StepEngine
from src.training.resident.step_ledger import StepLedger
from src.training.resident.step_orders import StepOrder
from src.training.resident.step_profiles import (
    formatted_ranges,
    step_profile_of,
    timed_events_of,
    write_step_profile,
)
from src.training.run_directory import require_device

_logger = script_logger(__file__)
_EAGER = "step.mode=eager"
_TRACE_NAME = "trace.json"
_DEFAULT_OUT_ROOT = Path("data/profiles")
# The trainer's step log interval: never inside the window (its log lines
# read the ledger, which would sync the device mid-profile)
_NO_STEP_LOGS = 10**9


class ProfileWindow(NamedTuple):
    """warmup (steps taken unrecorded, >= 0), steps (recorded, >= 1);
    one profiler warm-up step runs between them."""

    warmup: int
    steps: int

    @property
    def taken(self) -> int:
        """Every step the window takes: warmup, the profiler's warm-up
        step, steps. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return self.warmup + 1 + self.steps


class CommandLine(NamedTuple):
    """config, overrides (--set, in order; step.mode=eager follows them),
    window, out (None: data/profiles/<config stem>), logging."""

    config: Path
    overrides: tuple[str, ...]
    window: ProfileWindow
    out: Path | None
    logging: LoggingSettings


class ProfileComplete(BaseException):
    """The profiled window's last step was taken: the run stops here.
    A BaseException, so the trainer's per-step `except Exception` (a
    failed step counts as a dojo's failure) lets it through."""


class ProfiledEngine:
    """Decorator over a StepEngine: every call goes to the inner engine;
    each step take returns (one that added something) advances the
    profiler's schedule, and the window's last one stops the profiler and
    raises ProfileComplete. A take that raised or added nothing does not
    advance it: its time falls in the next step's window (the trainer
    logs a raising step)."""

    def __init__(
        self,
        inner: StepEngine,
        profiler: torch.profiler.profile,
        window: ProfileWindow,
    ) -> None:
        """Inputs: inner, profiler (started, scheduled over window),
            window. Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> engine = ProfiledEngine(parts.engine, profiler, window)
        """
        self._inner = inner
        self._profiler = profiler
        self._window = window
        self._taken = 0
        self._stopped = False

    def take(
        self, order: StepOrder, step: int, rates: LearningRates, ledger: StepLedger
    ) -> Mapping[str, int]:
        """See StepEngine; then the profiler's step, and after the
        window's last step the profiler stopped and ProfileComplete.

        Example:
            >>> engine.take(MixOrder(("a", "b")), 17, rates, ledger)
        """
        result = self._inner.take(order, step, rates, ledger)
        # A step that added nothing was not taken: the window counts taken steps
        if not result:
            return result
        self._taken += 1
        self._profiler.step()
        if self._taken == self._window.taken:
            self.stop_profiler()
            raise ProfileComplete()
        return result

    def stop_profiler(self) -> None:
        """Stop the profiler, once (later calls do nothing).

        Inputs: none. Output: none.
        Side effects: the profiler's stop (its trace export when the
            window's record ended). Exceptions: none.

        Example:
            >>> engine.stop_profiler()
        """
        if self._stopped:
            return
        self._stopped = True
        self._profiler.stop()

    # Everything else: the inner engine's
    @property
    def mixes(self) -> bool:
        """See StepEngine."""
        return self._inner.mixes

    @property
    def depth(self) -> int:
        """See StepEngine."""
        return self._inner.depth

    @property
    def scorer(self) -> SplitScorer:
        """See StepEngine."""
        return self._inner.scorer

    def open_phase(
        self, phase: Phase, phase_index: int, encoder: torch.optim.Optimizer | None
    ) -> None:
        """See StepEngine."""
        self._inner.open_phase(phase, phase_index, encoder)

    def has_head(self, dojo: str) -> bool:
        """See StepEngine."""
        return self._inner.has_head(dojo)

    def train_heads(self) -> None:
        """See StepEngine."""
        self._inner.train_heads()

    def head_state(self) -> Mapping[str, Any]:
        """See StepEngine."""
        return self._inner.head_state()

    def request(self, request: StepRequest) -> None:
        """See StepEngine."""
        self._inner.request(request)

    def clear_gradients(self) -> None:
        """See StepEngine."""
        self._inner.clear_gradients()

    def leave_window(self) -> None:
        """See StepEngine."""
        self._inner.leave_window()

    def enter_window(self, window: int, views: Mapping[str, DrafterView]) -> None:
        """See StepEngine."""
        self._inner.enter_window(window, views)

    def read_counts(self) -> RunwayCounts:
        """See StepEngine."""
        return self._inner.read_counts()

    def reset_head(self, dojo: str) -> bool:
        """See StepEngine."""
        return self._inner.reset_head(dojo)

    def stop(self) -> None:
        """See StepEngine."""
        self._inner.stop()


def parse_command_line(argv: Sequence[str] | None = None) -> CommandLine:
    """argv (sys.argv's when None) -> CommandLine.

    Inputs: argv. Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit (also for --warmup < 0 or --steps < 1).

    Example:
        >>> parse_command_line(["run.yaml", "--steps", "3"]).window.steps
        3
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML resident run config")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--warmup", type=int, default=10, help="steps taken before the profile"
    )
    parser.add_argument("--steps", type=int, default=5, help="steps profiled")
    parser.add_argument(
        "--out", type=Path, default=None, help="output directory (created)"
    )
    add_logging_arguments(parser)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.steps < 1:
        parser.error("--warmup must be >= 0 and --steps >= 1")
    return CommandLine(
        args.config,
        tuple(args.overrides),
        ProfileWindow(args.warmup, args.steps),
        args.out,
        logging_settings_from(args, script_log_path(__file__)),
    )


def require_profilable(config: ResidentRunConfig, window: ProfileWindow) -> None:
    """Refuse a run the profile cannot read: one not on the program
    engine, or whose first phase's round is shorter than the window's
    steps (round-end validation would land inside a profiled step).

    Inputs: config (parsed, overrides applied), window. Output: none.
    Side effects: none. Exceptions: ValueError.

    Example:
        >>> require_profilable(config, ProfileWindow(10, 5))
    """
    if config.run.engine is not StepEngineKind.PROGRAM:
        raise ValueError(
            "the step ranges are the step program's: --set run.engine=program"
        )
    first = config.plan.phases[0]
    if first.steps_per_round < window.taken:
        raise ValueError(
            f"phase {first.name!r} has {first.steps_per_round} steps a round, the"
            f" window takes {window.taken}: --set"
            f" phases.0.steps_per_round={window.taken} (or more)"
        )


def profiler_for(
    device: torch.device, window: ProfileWindow, trace: Path
) -> torch.profiler.profile:
    """A torch.profiler over window (wait warmup, warm up 1, record
    steps, once): CPU activity, CUDA's too on a CUDA device; the chrome
    trace exported to trace when the window's record ends.

    Inputs: device (the run's), window, trace (the JSON's path).
    Output: torch.profiler.profile (not started).
    Side effects: none. Exceptions: none.

    Example:
        >>> profiler = profiler_for(torch.device("cpu"), window, out / "trace.json")
    """
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(
            wait=window.warmup, warmup=1, active=window.steps, repeat=1
        ),
        on_trace_ready=lambda done: done.export_chrome_trace(str(trace)),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Profile one run's TRAIN steps; return an exit code.

    Output: 0 once the window's steps were profiled and written.
    Side effects: loads data; assembles the run; trains warmup + 1 +
        steps steps on the configured device; writes --out's files; logs.
    Exceptions: ValueError for a bad or unprofilable config; RuntimeError
        for an unavailable device, or a run that ended before the window
        did; whatever assembly raises.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line(argv)
    configure_logging(command_line.logging)

    # The run's config as run_resident_training reads it, in eager mode
    document = apply_overrides(
        read_config_document(command_line.config), (*command_line.overrides, _EAGER)
    )
    config = parse_resident_run_config(document)
    require_device(config.run.device)
    require_profilable(config, command_line.window)
    out = command_line.out or _DEFAULT_OUT_ROOT / command_line.config.stem
    out.mkdir(parents=True, exist_ok=True)

    # The run's parts, its engine behind the profiler's decorator
    assembled = assemble_resident_run(config, CardShelf())
    inner = assembled.parts.engine
    if inner is None:
        raise RuntimeError("run assembly built no program engine")
    profiler = profiler_for(config.run.device, command_line.window, out / _TRACE_NAME)
    engine = ProfiledEngine(inner, profiler, command_line.window)
    parts = dataclasses.replace(assembled.parts, engine=engine)
    settings = TrainerSettings(
        _NO_STEP_LOGS, config.staging.sweep, config.run.planner_runway
    )

    # Train until the window's last step stops the run
    profiler.start()
    try:
        ResidentTrainer(config.plan, parts, settings, None, []).run()
    except ProfileComplete:
        pass
    else:
        raise RuntimeError("the run ended before the profiled window did")
    finally:
        engine.stop_profiler()

    # The profile by range, written and logged
    profile = step_profile_of(timed_events_of(profiler.events()))
    write_step_profile(profile, out)
    _logger.info(
        "%d steps profiled into %s; per step:\n%s",
        profile.steps,
        out,
        formatted_ranges(profile),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
