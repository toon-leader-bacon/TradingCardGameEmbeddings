"""The offline final check: score resident checkpoints on TEST, once
(src/training/resident/final_check.py; the YAML:
src/training/config_parsing/final_check_parsing.py).

Writes data/evaluations/<name>/settings.json, per_deck.csv, scores.csv
(deck AUC rows with 95% bootstrap intervals) and one run_<time>.log per
invocation; an entry (a checkpoint, or an untrained / frozen_mean
control built from one) already in scores.csv is skipped, and settings
that differ from the directory's are refused. With two or more entries,
give the config a feature_cache disk tier, or each re-encodes every
chunk text.

Usage (project root, ROCm venv):
    PYTHONPATH=. python scripts/score_encoders.py configs/evaluation/<x>.yaml
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from src.run_logging import (
    LoggingSettings,
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    mirror_log_into,
    script_log_path,
    script_logger,
)
from src.training.config_parsing.config_document import read_config_document
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.final_check_parsing import parse_final_check
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.resident.final_check import run_final_check
from src.training.run_directory import require_device

_logger = script_logger(__file__)
EVALUATION_ROOT = Path("data/evaluations")


class CommandLine(NamedTuple):
    """config (the YAML), logging."""

    config: Path
    logging: LoggingSettings


def parse_command_line() -> CommandLine:
    """sys.argv -> CommandLine.

    Inputs: none (reads sys.argv). Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit.

    Example:
        >>> parse_command_line().config
        PosixPath('configs/evaluation/final.yaml')
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML final check config")
    add_logging_arguments(parser)
    args = parser.parse_args()
    return CommandLine(args.config, logging_settings_from(args, script_log_path(__file__)))


def main() -> int:
    """Run the final check; return an exit code.

    Inputs: none (reads sys.argv).
    Output: 0 when every checkpoint is scored.
    Side effects: as run_final_check; logs, mirrored into the output
        directory's run.log.
    Exceptions: ValueError for a bad config; RuntimeError for an
        unavailable device; as run_final_check.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line()
    configure_logging(command_line.logging)

    # Parse; refuse an unusable device
    document = read_config_document(command_line.config)
    config = parse_final_check(ConfigSection(document, "final_check"))
    require_device(config.device)

    # Score, this invocation's log mirrored beside the scores (one per run,
    # so the log of the run that scored a checkpoint is kept)
    output_directory = EVALUATION_ROOT / config.name
    output_directory.mkdir(parents=True, exist_ok=True)
    mirror_log_into(output_directory / f"run_{datetime.now():%Y-%m-%d_%H%M%S}.log")
    output = run_final_check(config, CardShelf(), EVALUATION_ROOT)
    _logger.info("final check written to %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
