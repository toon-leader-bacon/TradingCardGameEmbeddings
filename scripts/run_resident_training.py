"""Train the embedding head on device-resident tensors from a resident
run config (src/training/resident_training/resident_config.py).

Reads the YAML, applies any --set overrides, builds the model, assembles
every source (structures and TEST scoring sets first, then X once per
game, the sources and the round scorer), constructs the ResidentTrainer,
then trains. Everything a run produces lands in its
run_directory, which must not exist yet:

    <run_directory>/
        resident_config.yaml  the config as run, its model block pointing at
                              the whitening stats copy
        whitening_stats.pt    the copy (token whitening only)
        rounds.csv            one row per (round, source)
        round_totals.csv      one row per round
        samples.csv           VRAM, RAM and feature cache every 10 s
        latest/               the last round's encoder files + manifest.json
        round<NNNN>/          each round's, with keep_round_encoders
        scores.csv            with an evaluation: block, every round's TEST
                              scores per game (and "mean")
        best/                 with an evaluation: block, the best round's
                              encoder files (its selection value highest)
        run.log               the full log

Usage (from the project root, in the ROCm venv for a GPU run):

    PYTHONPATH=. python scripts/run_resident_training.py configs/resident/x.yaml
    # Build everything (structures, X, the trainer), print the report,
    # write nothing, train nothing
    PYTHONPATH=. python scripts/run_resident_training.py configs/resident/x.yaml --check
"""

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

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
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_document import (
    ConfigDocument,
    apply_overrides,
    read_config_document,
)
from src.training.common.config_parsing.device_parsing import require_device
from src.training.common.config_parsing.model_parsing import with_model_block
from src.training.common.model_spec import ModelSpec
from src.training.common.model_building import (
    build_model,
    closing_feature_cache,
    copy_whitening_stats,
    require_whitening_fits_run,
    with_run_whitening_stats,
)
from src.training.common.run_directory import require_new_run_directory
from src.training.resident_training.assembly import (
    AssembledStructures,
    AssemblyContext,
    assemble_inputs,
    assemble_scoring_sets,
    assemble_structures,
    round_scorer_of,
    sources_on,
    structure_counts,
)
from src.training.resident_training.resident_config import (
    ResidentRunConfig,
    log_train_teacher_deck_splits,
    parse_resident_config,
)
from src.training.resident_training.resident_trainer import ResidentTrainer

_logger = script_logger(__file__)

# The config copy's name: distinct from the object trainer's
# run_config.yaml, so it is never parsed as one
CONFIG_COPY_NAME = "resident_config.yaml"


@dataclass(frozen=True)
class CommandLine:
    """config: the YAML. overrides: "dotted.key=value", in order.
    check_only: build everything, write nothing, train nothing.
    logging: where and how verbosely to log."""

    config: Path
    overrides: tuple[str, ...]
    check_only: bool
    logging: LoggingSettings


def parse_command_line() -> CommandLine:
    """sys.argv as a CommandLine.

    Inputs: none (reads sys.argv). Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit from argparse.

    Example:
        >>> parse_command_line().check_only
        False
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML resident run config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY.PATH=VALUE",
        help="override one config value (repeatable; later wins)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="build the structures, X and the trainer, report, then stop "
        "without writing or training",
    )
    add_logging_arguments(parser)
    args = parser.parse_args()
    return CommandLine(
        config=args.config,
        overrides=tuple(args.overrides),
        check_only=args.check,
        logging=logging_settings_from(args, script_log_path(__file__)),
    )


def main() -> int:
    """One resident run end to end (the plan's script steps 1-7).

    Inputs: none (the command line).
    Output: 0 on a finished run or a passed --check.
    Side effects: loads card data, may build teachers and split indexes,
        encodes X through the feature cache, creates the run directory
        and everything in it, trains, logs.
    Exceptions: ValueError for a bad config or a refused assembly;
        RuntimeError for an unavailable device; whatever loading raises.

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line()
    configure_logging(command_line.logging)

    # 1-2: config, device, run directory, whitening stats; fail before loading
    document = apply_overrides(
        read_config_document(command_line.config), command_line.overrides
    )
    config = parse_resident_config(document)
    log_train_teacher_deck_splits(config)
    require_device(config.device)
    if not command_line.check_only:
        require_new_run_directory(config.run_directory)
    require_whitening_fits_run(config.model, config.holdout)
    if config.model.feature_cache is None:
        _logger.warning(
            "model.feature_cache is absent: X is encoded live on every run"
        )

    # 3: the model, from the original stats path (same cache fingerprint)
    model = build_model(
        config.model, seed=config.seed, compute_precision=config.precision
    ).to(config.device)

    with closing_feature_cache(model):
        # 4: structures and TEST scoring sets (the --check report), then X,
        # the sources and the round scorer
        context = AssemblyContext(CardShelf(), config, model)
        structures = assemble_structures(context)
        log_structure_counts(structures)
        scoring_sets = assemble_scoring_sets(context, structures)
        inputs_by_game = assemble_inputs(context, structures)
        sources = sources_on(context, structures, inputs_by_game)
        scorer = round_scorer_of(scoring_sets, inputs_by_game, config.scoring)

        # 5: the trainer records the run directory's copy of the stats
        run_spec = with_run_whitening_stats(config.model, config.run_directory)
        trainer = ResidentTrainer(
            dataclasses.replace(config, model=run_spec), sources, model, scorer
        )

        # 6: --check stops here, having written nothing
        if command_line.check_only:
            _logger.info("--check passed: nothing written, nothing trained")
            return 0

        # 7: the run directory, the stats copy, the config as run, then train
        create_run_directory(config, run_spec, document)
        mirror_log_into(config.run_directory / RUN_LOG_NAME)
        trainer.train()
    return 0


def log_structure_counts(structures: AssembledStructures) -> None:
    """Log --check's report: each source's kept, dropped and largest group
    per split (structure_counts), before any X is built.

    Inputs: structures. Output: none. Side effects: logs one line per
    source and split. Exceptions: none.

    Example:
        >>> log_structure_counts(structures)
        mtg.decks train: 41200 kept, 312 dropped, largest 96
    """
    for count in structure_counts(structures):
        _logger.info(
            "%s %s: %d kept, %d dropped, largest %d",
            count.source,
            count.split.value,
            count.kept,
            count.dropped,
            count.max_cards_per_group,
        )


def create_run_directory(
    config: ResidentRunConfig, run_spec: ModelSpec, document: ConfigDocument
) -> None:
    """Create the run directory with its self-contained config: the stats
    copy (copy_whitening_stats from config.model, the ORIGINAL spec), and
    resident_config.yaml (with_model_block with run_spec, so its
    stats_path is the copy).

    Inputs: config (the original, stats_path as configured), run_spec
        (with_run_whitening_stats'), document (the config as run).
    Output: none.
    Side effects: creates the directory and its first files.
    Exceptions: OSError.

    Example:
        >>> create_run_directory(config, run_spec, document)
    """
    run_directory = config.run_directory
    run_directory.mkdir(parents=True)
    copy_whitening_stats(config.model, run_directory)
    recorded = with_model_block(document, run_spec)
    with (run_directory / CONFIG_COPY_NAME).open("w", encoding="utf-8") as copy_file:
        yaml.safe_dump(recorded, copy_file, sort_keys=False)



if __name__ == "__main__":
    raise SystemExit(main())
