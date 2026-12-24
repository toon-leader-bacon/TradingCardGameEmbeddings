"""Run one resident training run end to end.

    PYTHONPATH=. python scripts/run_resident_training.py configs/resident/run.yaml [--check]

Reads, overrides (--set key.path=value) and parses the config, assembles
the run (X, model, dojos, StageManager: everything is refused here that
can be, the VRAM probe's refusal included), then, unless --check,
creates the run directory (the config as run, run.log, rounds.csv,
checkpoints.csv, scores.csv (round scores of swept rounds),
vram_probe.json (the probe's reading, on CUDA), checkpoints) and trains.
"""

import argparse
import json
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
from src.training.recording.run_listener import (
    CsvRunListener,
    LoggingRunListener,
    RunListener,
)
from src.training.recording.run_summary import log_run_summary
from src.training.resident.resident_checkpointer import DirectoryResidentCheckpointer
from src.training.resident.resident_run_config import parse_resident_run_config
from src.training.resident.resident_trainer import ResidentTrainer, TrainerSettings
from src.training.resident.run_assembly import assemble_resident_run
from src.training.resident.score_listener import RoundScoresCsvListener
from src.training.run_directory import (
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
    stop), logging."""

    config: Path
    overrides: tuple[str, ...]
    check_only: bool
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
    add_logging_arguments(parser)
    args = parser.parse_args()
    return CommandLine(
        args.config,
        tuple(args.overrides),
        args.check,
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
    if not command_line.check_only:
        require_new_run_directory(run.run_directory)

    # Assemble (everything assembly refuses fails here, before any directory)
    assembled = assemble_resident_run(config, CardShelf())
    settings = TrainerSettings(run.log_every, config.staging.sweep, run.planner_runway)
    if command_line.check_only:
        # The trainer's constructor checks the plan against the parts
        ResidentTrainer(config.plan, assembled.parts, settings, None, [])
        _logger.info("Check passed; nothing trained.")
        return 0

    # The run directory, the trainer, the run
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
    dojo_games = {spec.name: frozenset(spec.games) for spec in config.dojos}
    checkpointer = DirectoryResidentCheckpointer(
        run.run_directory, config.model, dojo_games
    )
    trainer = ResidentTrainer(
        config.plan, assembled.parts, settings, checkpointer, listeners
    )
    result = trainer.run()
    log_run_summary(
        result, run.run_directory / _ROUNDS_CSV_NAME, run.run_directory / RUN_LOG_NAME
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
