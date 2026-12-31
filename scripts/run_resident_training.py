"""Run one resident training run end to end.

    PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml [--check]
    PYTHONPATH=. python scripts/run_resident_training.py <run_directory>/run_config.yaml --resume

Reads, overrides (--set key.path=value) and parses the config, assembles
the run (X, model, dojos, StageManager: everything is refused here that
can be, the VRAM probe's refusal included), then, unless --check,
creates the run directory (the config as run, run.log, rounds.csv,
checkpoints.csv, scores.csv (round scores of swept rounds),
vram_probe.json (the probe's reading, on CUDA), checkpoints) and trains.

--resume continues a run from its latest/ (warm resume:
src/training/resident/trainer_state.py), program engine only: the config
is the run directory's own run_config.yaml (--set refused), run.log is
appended to, the round CSVs are trimmed to latest/'s round, a best
latest/ does not name is deleted, and training goes on from the next
round. A run that gave up on step failures resumes from its last good
round (latest/ is not saved on that round: its weights may be corrupt);
a run that stopped with every dojo quarantined is refused.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import NamedTuple

from src.run_logging import (
    RUN_LOG_NAME,
    LoggingSettings,
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    mirror_log_into,
    script_log_path,
    script_logger,
)
from src.training.config_parsing.config_document import (
    apply_overrides,
    read_config_document,
)
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.plan import TrainingPlan
from src.training.recording.run_listener import (
    CsvRunListener,
    LoggingRunListener,
    RunListener,
    trim_round_rows,
)
from src.training.recording.run_summary import log_run_summary
from src.training.resident.resident_checkpointer import DirectoryResidentCheckpointer
from src.training.resident.resident_run_config import (
    ResidentRunConfig,
    StepEngineKind,
    parse_resident_run_config,
)
from src.training.resident.resident_trainer import ResidentTrainer, TrainerSettings
from src.training.resident.run_assembly import assemble_resident_run
from src.training.resident.score_listener import RoundScoresCsvListener
from src.training.resident.trainer_state import (
    LatestState,
    resume_position,
    unkept_bests,
)
from src.training.run_directory import (
    CONFIG_COPY_NAME,
    create_run_directory,
    require_device,
    require_new_run_directory,
)

_logger = script_logger(__file__)
_ROUNDS_CSV_NAME = "rounds.csv"
_CHECKPOINTS_CSV_NAME = "checkpoints.csv"
_SCORES_CSV_NAME = "scores.csv"
_VRAM_PROBE_NAME = "vram_probe.json"


class CommandLine(NamedTuple):
    """config, overrides (--set, in order), check_only (assemble, then
    stop), resume (continue the run of config, its run_config.yaml),
    logging."""

    config: Path
    overrides: tuple[str, ...]
    check_only: bool
    resume: bool
    logging: LoggingSettings


def parse_command_line() -> CommandLine:
    """sys.argv -> CommandLine.

    Inputs: none (reads sys.argv). Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit.

    Example:
        >>> parse_command_line().check_only
        False
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML resident run config")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument(
        "--check", action="store_true", help="assemble the run, then stop"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue the run whose run_config.yaml is config, from its latest/",
    )
    add_logging_arguments(parser)
    args = parser.parse_args()
    if args.resume and (args.overrides or args.check):
        parser.error("--resume runs the run's own config: no --set or --check")
    return CommandLine(
        args.config,
        tuple(args.overrides),
        args.check,
        args.resume,
        logging_settings_from(args, script_log_path(__file__)),
    )


def main() -> int:
    """Run (or check) one resident run; return an exit code.

    Output: 0 on a completed run (even one that stopped early: the reason
        is logged) or a passed --check.
    Side effects: loads data; creates the run directory and everything in
        it; trains on the configured device; logs.
    Exceptions: ValueError for a bad config or an existing run directory;
        RuntimeError for an unavailable device; StaleSnapshotError,
        FileNotFoundError; whatever a dojo's build raises.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line()
    configure_logging(command_line.logging)

    # Read, override, parse; refuse an unusable device or a used directory
    document = apply_overrides(
        read_config_document(command_line.config), command_line.overrides
    )
    config = parse_resident_run_config(document)
    run = config.run
    require_device(run.device)
    if command_line.resume:
        _require_resumable(command_line.config, config)
    elif not command_line.check_only:
        require_new_run_directory(run.run_directory)

    # Assemble (everything assembly refuses fails here, before any directory)
    assembled = assemble_resident_run(config, CardShelf())
    settings = TrainerSettings(run.log_every, config.staging.sweep, run.planner_runway)
    if command_line.check_only:
        # The trainer's constructor checks the plan against the parts
        ResidentTrainer(config.plan, assembled.parts, settings, None, [])
        _logger.info("Check passed; nothing trained.")
        return 0

    # The run directory (a resumed run's own), the trainer, the run
    dojo_games = {spec.name: frozenset(spec.games) for spec in config.dojos}
    checkpointer = DirectoryResidentCheckpointer(
        run.run_directory, config.model, dojo_games
    )
    latest = None
    if command_line.resume:
        mirror_log_into(run.run_directory / RUN_LOG_NAME, append=True)
        latest = _prepared_resume(run.run_directory, config.plan, checkpointer)
    else:
        create_run_directory(run.run_directory, document)
        mirror_log_into(run.run_directory / RUN_LOG_NAME)
        if assembled.vram_probe is not None:
            (run.run_directory / _VRAM_PROBE_NAME).write_text(
                json.dumps(assembled.vram_probe.as_record(), indent=2) + "\n"
            )
    listeners: list[RunListener] = [
        LoggingRunListener(),
        CsvRunListener(
            run.run_directory / _ROUNDS_CSV_NAME,
            run.run_directory / _CHECKPOINTS_CSV_NAME,
        ),
        RoundScoresCsvListener(run.run_directory / _SCORES_CSV_NAME),
    ]
    trainer = ResidentTrainer(
        config.plan, assembled.parts, settings, checkpointer, listeners
    )
    result = trainer.run(latest)
    log_run_summary(
        result, run.run_directory / _ROUNDS_CSV_NAME, run.run_directory / RUN_LOG_NAME
    )
    return 0


def _require_resumable(config_path: Path, config: ResidentRunConfig) -> None:
    """Refuse a resume the build cannot do, before assembly's work.

    Inputs: config_path (as given), config (parsed from it).
    Output: none. Side effects: none.
    Exceptions: ValueError when config_path is not its run directory's
        run_config.yaml or the run's engine is not the program engine.
    """
    run_directory = config.run.run_directory
    if config_path.resolve() != (run_directory / CONFIG_COPY_NAME).resolve():
        raise ValueError(
            f"--resume takes the run directory's own config "
            f"({run_directory / CONFIG_COPY_NAME}), got {config_path}"
        )
    if config.run.engine is not StepEngineKind.PROGRAM:
        raise ValueError("resume needs run.engine: program")


def _prepared_resume(
    run_directory: Path,
    plan: TrainingPlan,
    checkpointer: DirectoryResidentCheckpointer,
) -> LatestState:
    """latest/ loaded, the records cut back to its round: the round CSVs
    trimmed, the bests it does not name deleted, its phase's best adopted.

    Inputs: run_directory, plan, checkpointer (the run's).
    Output: LatestState. Side effects: rewrites CSVs; deletes stale best
        directories; logs. Exceptions: ValueError without a resumable
        latest/ (as load_latest, resume_position).
    """
    latest = checkpointer.load_latest()
    if latest is None:
        raise ValueError(f"{run_directory} has no latest/ to resume from")
    trainer = latest.trainer
    resume_position(trainer)
    phases = [phase.name for phase in plan.phases]
    phase = phases[trainer.phase_index]
    for name in (_ROUNDS_CSV_NAME, _CHECKPOINTS_CSV_NAME, _SCORES_CSV_NAME):
        dropped = trim_round_rows(
            run_directory / name, phases, phase, trainer.round_index
        )
        if dropped:
            _logger.info(
                "resume: dropped %d rows of %s past the saved round", dropped, name
            )
    for directory in unkept_bests(run_directory, phases, trainer):
        _logger.info("resume: deleting %s (a best latest/ does not name)", directory)
        shutil.rmtree(directory)
    if trainer.phase is not None and trainer.phase.best is not None:
        checkpointer.adopt_best(phase, trainer.phase.best.record)
    _logger.info(
        "resume: from %s, after round %d of phase %r",
        latest.directory,
        trainer.round_index,
        phase,
    )
    return latest


if __name__ == "__main__":
    raise SystemExit(main())
