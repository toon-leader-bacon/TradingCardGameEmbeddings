"""Fit a resident run's key statistics and save them.

Builds the run's X from its config (the same games, frozen stages and
holdout the run will use), fits each key's centre (and scale, with
--scale-floor) over the TRAIN-tier cards of the run's training games, and
saves them to --out: the file the config's
model.key_normalization.statistics then names. Run it before the run
itself; the run refuses statistics stamped for another run.

    PYTHONPATH=. python scripts/fit_key_statistics.py configs/resident/run.yaml \\
        --out data/key_statistics/run.pt --scale-floor 1e-3
"""

import argparse
from pathlib import Path
from typing import NamedTuple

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
from src.training.resident.resident_run_config import parse_resident_run_config
from src.training.resident.run_assembly import open_run_tables
from src.training.run_directory import require_device
from src.utils.chunk_inputs.key_statistics_fit import fit_key_statistics

_logger = script_logger(__file__)


class CommandLine(NamedTuple):
    """config: the resident run config. overrides: --set values, in order.
    out: where to save. scale_floor: None to centre only, else the floor
    of each key's standard deviation. logging: where and how to log."""

    config: Path
    overrides: tuple[str, ...]
    out: Path
    scale_floor: float | None
    logging: LoggingSettings


def parse_command_line() -> CommandLine:
    """sys.argv -> CommandLine.

    Inputs: none (reads sys.argv). Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit.

    Example:
        >>> parse_command_line().out
        PosixPath('data/key_statistics/run.pt')
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML resident run config")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE"
    )
    parser.add_argument("--out", type=Path, required=True, help="statistics file")
    parser.add_argument(
        "--scale-floor",
        type=float,
        default=None,
        help="also scale each key by its standard deviation, floored here "
        "(omit to centre only)",
    )
    add_logging_arguments(parser)
    args = parser.parse_args()
    return CommandLine(
        args.config,
        tuple(args.overrides),
        args.out,
        args.scale_floor,
        logging_settings_from(args, script_log_path(__file__)),
    )


def main() -> int:
    """Fit and save; return an exit code.

    Output: 0. Side effects: reads binders, snapshots and the text
        encoder; encodes chunk texts; writes --out (its directory created).
    Exceptions: ValueError for a bad config or unusable whitening stats;
        StaleSnapshotError; FileNotFoundError.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line()
    configure_logging(command_line.logging)

    # The config and its X, exactly as the run will build them
    document = apply_overrides(
        read_config_document(command_line.config), command_line.overrides
    )
    config = parse_resident_run_config(document)
    require_device(config.run.device)
    run_tables = open_run_tables(config, CardShelf())

    # The fit, then the file
    statistics = fit_key_statistics(
        run_tables.tables,
        run_tables.card_snapshots,
        config.plan.holdout,
        command_line.scale_floor,
    )
    command_line.out.parent.mkdir(parents=True, exist_ok=True)
    statistics.save(command_line.out)
    _logger.info(
        "saved key statistics for %d games to %s",
        len(run_tables.tables.games),
        command_line.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
