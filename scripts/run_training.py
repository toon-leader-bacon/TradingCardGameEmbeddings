"""Train a card-embedding encoder from a run config file.

Reads a YAML config (see configs/training/), applies any --set overrides,
builds the model and the named dojos, checks every dojo once (preflight),
then calls Trainer.run(). Everything a run produces lands in its
run_directory, which must not exist yet:

    <run_directory>/
        run_config.yaml     the config as run (overrides applied)
        rounds.csv          one row per (round, dojo)
        checkpoints.csv     one row per best checkpoint written (only the
                            last best per phase is still on disk)
        diet_shares.csv     each phase's expected share of steps per dojo
        samples.csv         VRAM and feature cache stats every 10 s while
                            training (src/training/common/recording/run_sampler.py)
        <phase>_roundNNNN/  the phase's best checkpoint (state.pt, encoder.pt, ...)
        latest/             the most recent round, rewritten every round
        run.log             the full log, from the script's first line

The log also goes to logs/run_training/<timestamp>.log (or --log-file),
which is the only log for a --check.

Usage (from the project root, in the ROCm venv for a GPU run):

    PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml
    PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml \\
        --set run_directory=data/runs/smoke_2 --set phases.0.max_rounds=2

    # Build and preflight the dojos, build the model (may download it) and
    # validate the plan against both; write nothing, train nothing
    PYTHONPATH=. python scripts/run_training.py configs/training/gpu_smoke.yaml --check
"""

import argparse
import contextlib
import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import torch
import yaml

from src.dojos.dojo import BatchBudget, Dojo
from src.dojos.loss.regression_objective import RegressionObjective
from src.dojos.mods.mod import ModTally
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.feature_cache.frozen_feature_cache import FeatureCacheStats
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
from src.schema.card import GenericCard
from src.training.object_training.diet.diet_shares import (
    format_diet_shares,
    plan_diet_shares,
    write_diet_shares_csv,
)
from src.training.object_training.diet.prefetching_batch_streams import (
    BatchWarmer,
    build_model_warmer,
    NO_BATCH_WARMING,
)
from src.training.common.binder_mods import require_writable_save_directory
from src.training.object_training.dojo_catalog import DOJO_CATALOG, build_dojos
from src.training.common.card_shelf import CardShelf
from src.training.object_training.dojo_recipes.dojo_build_context import DojoBuildContext
from src.training.object_training.preflight import preflight_dojo
from src.training.object_training.recording.checkpointer import DirectoryCheckpointer
from src.training.object_training.recording.reports import TrainingResult
from src.training.common.recording.run_sampler import RunSampler, SampledSources
from src.training.object_training.recording.run_listener import (
    CsvRunListener,
    LoggingRunListener,
    RunListener,
)
from src.training.common.config_parsing.device_parsing import require_device
from src.training.common.config_parsing.model_parsing import with_model_block
from src.training.common.model_building import (
    build_model,
    copy_whitening_stats,
    require_whitening_fits_run,
    with_run_whitening_stats,
)
from src.training.common.run_directory import require_new_run_directory
from src.training.object_training.run_config import RunConfig, parse_run_config
from src.training.common.config_parsing.config_document import ConfigDocument, apply_overrides, read_config_document
from src.training.object_training.plan import HardwareLimits
from src.training.object_training.trainer import Trainer

_CONFIG_COPY_NAME = "run_config.yaml"
_ROUNDS_CSV_NAME = "rounds.csv"
_CHECKPOINTS_CSV_NAME = "checkpoints.csv"
_DIET_SHARES_CSV_NAME = "diet_shares.csv"
_SAMPLES_CSV_NAME = "samples.csv"
# Added to plan.seed for torch's global RNG, so dojo heads draw a
# different stream from the model's (seeded with plan.seed itself)
_DOJO_SEED_OFFSET = 1

_logger = script_logger(__file__)


def card_cost(card: GenericCard) -> int:
    """One card's share of HardwareLimits.max_batch_cost: 1, so the budget
    counts cards. Preflight and training both batch by it.

    Inputs: card. Output: 1. Side effects: none. Exceptions: none.

    Example:
        >>> card_cost(card)
        1
    """
    return 1


@dataclass(frozen=True)
class CommandLine:
    """The parsed command line.

    config: the YAML run config. overrides: "dotted.key=value" strings, in
    order. check_only: build and preflight the dojos, build the model and
    validate the plan with a Trainer, then stop without training.
    logging: where and how verbosely to log.
    """

    config: Path
    overrides: tuple[str, ...]
    check_only: bool
    logging: LoggingSettings


def parse_command_line() -> CommandLine:
    """Parse sys.argv into a CommandLine.

    Inputs: none (reads sys.argv). Output: CommandLine.
    Side effects: argparse prints usage and exits on bad arguments.
    Exceptions: SystemExit from argparse.

    Example:
        >>> parse_command_line().config
        PosixPath('configs/training/gpu_smoke.yaml')
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="YAML run config")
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
        help="build and preflight the dojos, build the model and validate "
        "the plan, then stop without training",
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
    """Run one training run end to end; return a process exit code.

    Output: 0 on a completed run (even one that stopped early: the reason
        is logged) or a passed --check (preflight, model build and plan
        validation), 1 if preflight failed.
    Side effects: loads card data, may write split files, creates the run
        directory and everything in it, trains on the configured device,
        logs progress.
    Exceptions: ValueError for a bad config (including an unknown dojo)
        or an existing run directory; RuntimeError if the configured
        device is unavailable; FileNotFoundError for missing card data,
        and whatever else dojo construction raises (a stale metric).

    Example:
        >>> raise SystemExit(main())
    """
    command_line = parse_command_line()
    configure_logging(command_line.logging)

    # Read, override and parse the config; fail fast before loading anything
    document = apply_overrides(
        read_config_document(command_line.config), command_line.overrides
    )
    config = parse_run_config(document, tuple(DOJO_CATALOG))
    require_device(config.device)
    require_whitening_fits_run(config.model, config.plan.holdout)
    if not command_line.check_only:
        require_new_run_directory(config.run_directory)
    # A bad save path fails here, before any binder is loaded or modded
    if config.binder_mods is not None:
        require_writable_save_directory(config.binder_mods)
    # Dojo heads and dropout draw from torch's global RNG; the model's own
    # initial weights are seeded separately, by build_model with plan.seed.
    # The offset keeps the first dojo head from replaying the model's stream
    torch.manual_seed(config.plan.seed + _DOJO_SEED_OFFSET)
    # Before any tensor work: see HardwareLimits.torch_cpu_threads
    torch.set_num_threads(config.limits.torch_cpu_threads)

    # Build the dojos and check each one before committing to a run
    context = DojoBuildContext(
        shelf=CardShelf(binder_mods=config.binder_mods),
        holdout=config.plan.holdout,
        card_embedding_size=config.model.card_embedding_size,
        rng_seed=config.plan.seed,
        mod_overrides=config.mod_overrides,
        staple_thresholds=config.staple_thresholds,
        regression_objective=RegressionObjective.for_kind(config.regression_loss),
        default_augmentation=config.default_augmentation,
        teacher=config.teacher,
        student=config.student,
    )
    dojos = build_dojos(config.dojo_names, context)
    if not preflight_passes(dojos, config):
        return 1
    # Each phase's expected diet, checked by eye before any GPU time
    shares = plan_diet_shares(config.plan, dojos)
    for line in format_diet_shares(shares):
        _logger.info("%s", line)
    model = build_model(
        config.model, seed=config.plan.seed, compute_precision=config.limits.precision
    ).to(config.device)
    _logger.info(
        "Model: %s trainable parameters", f"{trainable_parameter_count(model):,}"
    )
    with closing_feature_cache(model):
        if command_line.check_only:
            # Constructing a Trainer validates the plan against the model and
            # dojos (e.g. a phase with nothing trainable) without training
            Trainer(
                model, dojos, config.plan, config.limits, None, [], cost_of=card_cost
            )
            _logger.info("Check passed; nothing trained.")
            return 0

        # Train, recording into a fresh run directory. The run's spec names
        # the run directory's copy of the whitening stats, so the config copy
        # and every checkpoint stay self-contained
        run_spec = with_run_whitening_stats(config.model, config.run_directory)
        recorded = with_model_block(_with_expanded_dojos(document, config), run_spec)
        _create_run_directory(config.run_directory, recorded)
        mirror_log_into(config.run_directory / RUN_LOG_NAME)
        copy_whitening_stats(config.model, config.run_directory)
        write_diet_shares_csv(shares, config.run_directory / _DIET_SHARES_CSV_NAME)
        # Fill the feature cache before any step, once run.log records it
        warm_feature_cache(model, config, context.shelf)
        result = train(model, dojos, dataclasses.replace(config, model=run_spec))
        log_summary(result, config.run_directory)
        _log_feature_cache_stats(model.feature_cache_stats(), "after training")
    return 0


@contextlib.contextmanager
def closing_feature_cache(model: CardEncoderModel) -> Iterator[CardEncoderModel]:
    """Close the model's feature cache (its database connection) when the
    body ends, however it ends; nothing without a cache.

    Inputs: model. Output: a context manager yielding model.
    Side effects: closes the cache on exit. Exceptions: whatever the body
        raises (the cache is still closed).

    Example:
        >>> with closing_feature_cache(build_model(spec)) as model:
        ...     model.warm(cards, "fp32")
    """
    try:
        yield model
    finally:
        model.close_feature_cache()


def warm_feature_cache(
    model: CardEncoderModel, config: RunConfig, shelf: CardShelf
) -> None:
    """Encode every card of each game in config.warm_feature_cache into the
    model's feature cache, at the run's precision, and log the totals.
    Does nothing when there are no games to warm.

    Inputs: model (already on config.device), config, shelf (the run's,
        so binders the dojos loaded are reused).
    Output: none.
    Side effects: loads card binders; runs the frozen stages on the
        model's device; logs the cache's totals.
    Exceptions: FileNotFoundError for a missing binder; whatever
        CardEncoderModel.warm raises.

    Example:
        >>> warm_feature_cache(model, config, context.shelf)
    """
    if not config.warm_feature_cache:
        return

    # Warm one game at a time, logging as each finishes
    for game in config.warm_feature_cache:
        cards = list(shelf.card_binder(game).all_cards(game))
        _logger.info(
            "Warming the feature cache with %d %s cards", len(cards), game.value
        )
        model.warm(cards, config.limits.precision)
    _log_feature_cache_stats(model.feature_cache_stats(), "after warming")


def _log_feature_cache_stats(stats: FeatureCacheStats | None, when: str) -> None:
    """Log one line of feature cache totals; nothing without a cache.

    Private helper - consumers are warm_feature_cache and main.
    Inputs: stats (None: the model has no cache), when (e.g. "after
        warming"). Output: none. Side effects: one INFO log line.
    Exceptions: none.
    """
    if stats is None:
        return
    # Totals run from the start, so a warmed run's count includes the warm-up
    tiers = "; ".join(
        f"{tier.name} {tier.hits:,} hits, {tier.rows_used:,} / {tier.capacity_rows:,} rows"
        for tier in stats.tiers
    )
    _logger.info(
        "Feature cache %s (since start): %s texts, %s encoded (%.1f%% avoided), "
        "%s admitted, %s uncacheable | %s",
        when,
        f"{stats.texts:,}",
        f"{stats.encoded:,}",
        100 * stats.avoided_fraction,
        f"{stats.admitted:,}",
        f"{stats.uncacheable:,}",
        tiers,
    )


def trainable_parameter_count(model: torch.nn.Module) -> int:
    """How many parameters training updates (the frozen text encoder's are
    not counted), for comparing model sizes across runs.

    Inputs: model. Output: int. Side effects: none. Exceptions: none.

    Example:
        >>> trainable_parameter_count(torch.nn.Linear(2, 3))
        9
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def preflight_passes(dojos: list[Dojo], config: RunConfig) -> bool:
    """Run preflight_dojo on every dojo and log one line each.

    Inputs: dojos (built dojos), config (for the batch budget and card_embedding_size).
    Output: True if every dojo passed.
    Side effects: logs a report; reads one TRAIN batch per dojo.
    Exceptions: none (a failing dojo is reported, not raised).

    Example:
        >>> preflight_passes(dojos, config)
        True
    """
    budget = BatchBudget(config.limits.max_batch_cost, card_cost)
    _logger.info("Preflight: %d dojos", len(dojos))
    passed = 0
    for dojo in dojos:
        check = preflight_dojo(dojo, budget, config.model.card_embedding_size)
        if check.ok:
            passed += 1
            _logger.info(
                "[ OK ] %s: train=%d test=%d sample loss=%.4g baseline=%.4g",
                check.dojo_name,
                check.train_count,
                check.test_count,
                check.sample_loss,
                check.sample_baseline_loss,
            )
        else:
            _logger.error("[FAIL] %s: %s", check.dojo_name, check.error)
        log_mod_tallies(check.mod_tallies)
    _logger.info("%d/%d dojos passed preflight", passed, len(dojos))
    return passed == len(dojos)


def log_mod_tallies(tallies: Mapping[str, ModTally]) -> None:
    """One indented line per augmentation mod: cards seen, changed and
    failed over the preflight batch, with a WARNING on a mod that changed
    nothing (e.g. its keys no longer match the data) or failed on any card
    (with its first error). Informational: never fails preflight.

    Inputs: tallies (a PreflightResult's snapshot). Output: none.
    Side effects: logs one line per mod, at WARNING for a suspect mod.
        Exceptions: none.

    Example:
        >>> log_mod_tallies(check.mod_tallies)
               0:ShuffleKeysMod: changed 30/32, failed 0
    """
    for label, tally in tallies.items():
        line = (
            f"       {label}: changed {tally.cards_changed}/{tally.cards_seen}, "
            f"failed {tally.cards_failed}"
        )
        if tally.cards_failed:
            _logger.warning("%s  first failure %s", line, tally.first_failure)
        elif tally.cards_seen and not tally.cards_changed:
            _logger.warning(
                "%s  changed no card (do its fields still match the data?)", line
            )
        else:
            _logger.info("%s", line)


def train(
    model: CardEncoderModel, dojos: list[Dojo], config: RunConfig
) -> TrainingResult:
    """Construct the Trainer with a checkpointer and the logging and CSV
    listeners pointed at config.run_directory, and run it, with a
    RunSampler writing samples.csv beside them for the length of training.

    Inputs: model (already on config.device), dojos, config (its model
        spec already with_run_whitening_stats, as checkpoints record it).
    Output: TrainingResult.
    Side effects: trains model and dojo heads; writes checkpoints and CSVs;
        runs the sampler thread and stops it however training ends.
    Exceptions: ValueError from the Trainer constructor for a plan/dojo
        mismatch; KeyboardInterrupt propagates.

    Example:
        >>> result = train(model, dojos, config)
    """
    run_directory = config.run_directory
    listeners: list[RunListener] = [
        LoggingRunListener(),
        CsvRunListener(
            run_directory / _ROUNDS_CSV_NAME, run_directory / _CHECKPOINTS_CSV_NAME
        ),
    ]
    trainer = Trainer(
        model=model,
        dojos=dojos,
        plan=config.plan,
        limits=config.limits,
        checkpointer=DirectoryCheckpointer(
            run_directory,
            config.model,
            keep_round_encoders=config.keep_round_encoders,
        ),
        listeners=listeners,
        cost_of=card_cost,
        batch_warmer=batch_warmer_for(model, config.limits),
    )

    # Sample VRAM and the cache while training runs; t counts from here
    started = time.monotonic()
    sampler = RunSampler(
        run_directory / _SAMPLES_CSV_NAME,
        SampledSources(
            seconds_since_open=lambda: time.monotonic() - started,
            cache_stats=model.feature_cache_stats,
            steps_attempted=lambda: trainer.steps_attempted,
        ),
    )
    try:
        sampler.start()
    except Exception:  # sampling must never stop a run
        _logger.warning("run sampler did not start; training without it", exc_info=True)
    try:
        return trainer.run()
    finally:
        sampler.stop()


def batch_warmer_for(model: CardEncoderModel, limits: HardwareLimits) -> BatchWarmer:
    """How the prefetch worker reserves each built batch's cards: pinned
    and warmed in model's feature cache, or nothing when the model has no
    cache or the run does not prefetch.

    Inputs: model (on its training device), limits (precision, prefetch_depth).
    Output: BatchWarmer.
    Side effects: none.
    Exceptions: ValueError from build_model_warmer if the cache was built
        for another precision.

    Example:
        >>> Trainer(..., batch_warmer=batch_warmer_for(model, config.limits))
    """
    if limits.prefetch_depth == 0 or model.card_pipeline.feature_cache is None:
        return NO_BATCH_WARMING
    return build_model_warmer(model, limits.precision)


def log_summary(result: TrainingResult, run_directory: Path) -> None:
    """Log why the run ended, its final per-dojo TEST loss and where the
    best checkpoint and logs are.

    Inputs: result (TrainingResult), run_directory (Path). Output: none.
    Side effects: logs. Exceptions: none.

    Example:
        >>> log_summary(train(model, dojos, config), config.run_directory)
    """
    _logger.info("stopped early: %s", result.stopped_early_reason or "no")
    if result.final_report is not None:
        _logger.info("final round %d TEST loss:", result.final_report.round_index)
        for name, split_loss in sorted(result.final_report.per_dojo_test_loss.items()):
            _logger.info(
                "  %s: %.4g (%.3fx baseline)",
                name,
                split_loss.loss,
                split_loss.normalized,
            )
    if result.best_checkpoint is not None:
        _logger.info("best checkpoint: %s", result.best_checkpoint.path)
    _logger.info("rounds: %s", run_directory / _ROUNDS_CSV_NAME)
    _logger.info("log: %s", run_directory / RUN_LOG_NAME)


def _with_expanded_dojos(document: ConfigDocument, config: RunConfig) -> ConfigDocument:
    """document with "dojos" and "held_out_dojos" replaced by the names
    their patterns expanded to, so the run's config copy still names the
    same dojos after the catalog grows.

    Inputs: document (not modified), config (parsed from it).
    Output: a shallow copy of document. Side effects: none. Exceptions: none.
    """
    held_out = config.plan.held_out_dojos
    result = dict(document)
    result["dojos"] = list(config.dojo_names)
    result["held_out_dojos"] = [name for name in config.dojo_names if name in held_out]
    return result


def _create_run_directory(run_directory: Path, document: ConfigDocument) -> None:
    """Create run_directory and write document into it as run_config.yaml.

    Inputs: run_directory, document (the config as run). Output: none.
    Side effects: creates directories and one file.
    Exceptions: OSError from the filesystem.
    """
    run_directory.mkdir(parents=True)
    with (run_directory / _CONFIG_COPY_NAME).open("w", encoding="utf-8") as copy_file:
        yaml.safe_dump(document, copy_file, sort_keys=False)


if __name__ == "__main__":
    raise SystemExit(main())
