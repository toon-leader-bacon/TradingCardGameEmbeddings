"""End-to-end smoke test of the actual training loop (Trainer.run()),
against real data - the first time this project's Trainer has been run
against anything other than fake dojos/a fake encoder.

Unlike smoke_test.py (which only proves ingestion -> metric -> dojo
batches wiring, echoing data to stdout with no model), this script
builds a real model and calls Trainer.run() on it: encoder -> dojo
heads -> loss -> optimizer step -> checkpoint, exactly what a real run
does, just tiny (few steps, few rounds, frozen encoder, CPU-sized
batches) and pointed at a throwaway run directory.

Uses two already-ingested, already-scanned gwent_one dojos
(ColorMaskDojo, FactionMaskDojo, picked because they needed no
regeneration) against a frozen LinearProjectionCardModel
(ModernBERT-base + a linear head). No holdout, since this only checks
that the loop runs, not that the model learns anything.

Usage (from the project root):

    PYTHONPATH=. python3 scripts/smoke_test_training_loop.py
"""

import argparse
from pathlib import Path

from src.data_refinement.card_binder.card_binder import CardBinder
from src.dojos.gwent_one.masked_field_dojos import ColorMaskDojo, FactionMaskDojo
from src.encoder_model.reference_card_pipelines import DEFAULT_PRETRAINED_CHECKPOINT
from src.encoder_model.reference_singlecard_models import LinearProjectionCardModel
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.object_training.plan import (
    FaultPolicy,
    HardwareLimits,
    Phase,
    SaturationSpec,
    TrainingPlan,
    Uniform,
)
from src.training.common.model_spec import EmbeddingHeadKind, ModelSpec
from src.training.object_training.recording.checkpointer import DirectoryCheckpointer
from src.training.object_training.recording.run_listener import LoggingRunListener
from src.training.object_training.trainer import Trainer
from src.run_logging import (
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    script_log_path,
    script_logger,
)

_logger = script_logger(__file__)

_DEFAULT_BINDER_PATH = Path("data/final/cards/gwent.jsonl")
_DEFAULT_RUN_DIRECTORY = Path("data/tmp/smoke_test/runs/training_loop")
_EMBED_DIM = 32


def build_plan(dojo_names: tuple[str, ...], holdout: HoldoutSpec) -> TrainingPlan:
    """A single tiny, frozen-encoder phase over dojo_names.

    Inputs: dojo_names (must match the constructed dojos' own .name),
        holdout (must match every dojo's own .holdout).
    Output: a TrainingPlan with one Phase: 5 steps/round, 3 rounds,
        never saturating early (patience_rounds exceeds max_rounds) -
        this smoke test only needs the loop to run its full course,
        not to demonstrate convergence.
    Side effects: none. Exceptions: whatever TrainingPlan/Phase's own
        validation raises for a malformed input.
    """
    phase = Phase(
        name="smoke",
        dojo_names=dojo_names,
        diet_rule=Uniform(),
        encoder_trainable=False,
        encoder_lr=0.0,
        head_lr=1e-3,
        steps_per_round=5,
        max_rounds=3,
        saturation=SaturationSpec(
            epsilon=0.0,
            patience_rounds=10,
            reactivation_delta=0.0,
            target_saturated_fraction=1.0,
        ),
    )
    return TrainingPlan(
        phases=(phase,),
        holdout=holdout,
        held_out_dojos=frozenset(),
        eval_examples_per_dojo=32,
        seed=0,
        faults=FaultPolicy(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--binder-path", type=Path, default=_DEFAULT_BINDER_PATH)
    parser.add_argument("--run-directory", type=Path, default=_DEFAULT_RUN_DIRECTORY)
    add_logging_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(logging_settings_from(args, script_log_path(__file__)))

    _logger.info("[1/3] Loading gwent CardBinder from %s", args.binder_path)
    card_binder = CardBinder.load([args.binder_path])
    _logger.info(
        "      %s cards loaded", len(list(card_binder.all_cards(GameId.GWENT)))
    )

    _logger.info("[2/3] Building dojos (color_mask, faction_mask) and the model")
    holdout = HoldoutSpec.no_holdout()
    dojos = [
        ColorMaskDojo(card_binder, holdout, _EMBED_DIM, rng_seed=0),
        FactionMaskDojo(card_binder, holdout, _EMBED_DIM, rng_seed=0),
    ]
    model = LinearProjectionCardModel(card_embedding_size=_EMBED_DIM)
    # The same architecture as a ModelSpec, recorded in each checkpoint
    spec = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION, DEFAULT_PRETRAINED_CHECKPOINT, _EMBED_DIM
    )
    plan = build_plan(tuple(dojo.name for dojo in dojos), holdout)

    _logger.info("[3/3] Running Trainer.run()")
    result = Trainer(
        model=model,
        dojos=dojos,
        plan=plan,
        limits=HardwareLimits(max_batch_cost=8),
        checkpointer=DirectoryCheckpointer(args.run_directory, spec),
        listeners=[LoggingRunListener()],
    ).run()

    _logger.info("stopped_early_reason: %s", result.stopped_early_reason)
    if result.final_report is not None:
        _logger.info(
            "final round per-dojo test loss: %s",
            result.final_report.per_dojo_test_loss,
        )
    if result.best_checkpoint is not None:
        _logger.info("best checkpoint: %s", result.best_checkpoint.path)
    _logger.info("Smoke test complete.")


if __name__ == "__main__":
    main()
