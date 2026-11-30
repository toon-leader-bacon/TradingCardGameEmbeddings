"""One Q5 run (NOTEBOOK.md, Method, "Q5"): the resident trainer over a
granularity arm. Proof of concept, experiment-local: the trainer, the
sources and their samplers and losses are the project's, built as
scripts/run_resident_training.py builds them. For a set arm, each
source's gather is swapped for a unit gather (granular_arms.GameUnits:
[B, U, 769]) and the model's head for a SetHead around the same residual
MLP (same initial weights as the control). Card arms run unchanged.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/granular_training.py \
        experiments/2026-11-27_card_granularity/configs/field_attn.yaml --arm field_attn
"""

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import torch

from granular_arms import ARMS, UnitBuilder, Units, set_head
from granular_scoring import raw_by_row, scorer
from granular_units import FrozenStages, TokenCounter, saved_table
from scripts.run_resident_training import create_run_directory, log_structure_counts
from src.run_logging import (
    RUN_LOG_NAME,
    add_logging_arguments,
    configure_logging,
    logging_settings_from,
    mirror_log_into,
    script_log_path,
)
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_document import apply_overrides, read_config_document
from src.training.common.config_parsing.device_parsing import require_device
from src.training.common.model_building import (
    build_model,
    closing_feature_cache,
    require_whitening_fits_run,
    with_run_whitening_stats,
)
from src.training.common.run_directory import require_new_run_directory
from src.training.resident_training.assembly import (
    AssemblyContext,
    assemble_inputs,
    assemble_structures,
    sources_on,
)
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.resident_trainer import ResidentTrainer

_logger = logging.getLogger("granular_training")
working_set_gib = scorer.working_set_gib
# Units whose padded batches are mostly padding: gathered ragged (pilots:
# hybrid 3.1x faster ragged; field 1.4x and token 1.8x faster padded)
RAGGED_UNITS = frozenset({Units.HYBRID})
# The attention query's init stream, apart from the head's
QUERY_SEED_OFFSET = 1000
TABLES_FOR = {
    Units.FIELD: ("field",),
    Units.VALUE_KEY: ("value", "key"),
    Units.SENTENCE: ("field", "sentence"),
    Units.HYBRID: ("field",),
    Units.TOKEN: (),
    Units.CARD: ("card",),
}


class UnitSource:
    """Satisfies BatchSource: the inner GroupSource with its gather
    swapped for its game's unit gather."""

    def __init__(self, inner, units, ragged: bool) -> None:
        self._inner = inner
        self._units = units
        self._ragged = ragged

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def weight(self) -> float:
        return self._inner.weight

    def draw(self, split, generator):
        return self._inner.draw(split, generator)

    def features_of(self, batch) -> torch.Tensor:
        # Both gathers pool identically (smoke_units.py); the faster one per
        # arm: ragged only where padding dominates (Log, pilots)
        if self._ragged:
            return self._units.ragged(batch.rows)
        return self._units.packed(batch.rows)

    def loss(self, embeddings, batch):
        return self._inner.loss(embeddings, batch)


def unit_builder(arm, model, device) -> UnitBuilder:
    """The arm's builder: its saved tables, and the run model's own frozen
    stages for token states."""
    tables = {name: saved_table(name) for name in TABLES_FOR[arm.units]}
    stages = None
    if arm.units in (Units.TOKEN, Units.HYBRID):
        stages = FrozenStages(pipeline=model.card_pipeline)
    return UnitBuilder(arm, tables, stages, TokenCounter(), device)


def unit_sources(sources, inputs_by_game, builder: UnitBuilder, shelf) -> tuple[list, dict]:
    """Every source wrapped; each game's units built once, all sharing one
    values tensor. Returns (sources, per-game unit stats)."""
    games = list(inputs_by_game)
    raws = [raw_by_row(inputs_by_game[g].rows, shelf) for g in games]
    stores = dict(zip(games, builder.build_many(raws, games=[g.value for g in games])))
    stats = {
        g.value: {"rows": int(s.index.shape[0]), "max_units": s.max_units,
                  "mean_units": float((s.weight > 0).sum(1).float().mean())}
        for g, s in stores.items()
    }
    values = next(iter(stores.values())).values
    stats["values_rows"] = int(values.shape[0])
    stats["values_gib"] = values.numel() * 2 / 2**30
    ragged = builder.arm.units in RAGGED_UNITS
    stats["gather"] = "ragged" if ragged else "padded"
    wrapped = [UnitSource(s, stores[_game_of(s, inputs_by_game)], ragged) for s in sources]
    return wrapped, stats


def _game_of(source, inputs_by_game):
    game = source.tensors.inputs.rows.game
    if game not in inputs_by_game:
        raise ValueError(f"{source.name}: no X for {game.value}")
    return game


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--pilot", action="store_true", help="allow a run_directory of any name")
    add_logging_arguments(parser)
    args = parser.parse_args()
    configure_logging(logging_settings_from(args, script_log_path(__file__)))
    arm = ARMS[args.arm]
    document = apply_overrides(read_config_document(args.config), args.overrides)
    config = parse_resident_config(document)
    if not config.run_directory.name.startswith(arm.name) and not args.pilot:
        raise SystemExit(f"run_directory {config.run_directory.name!r} does not name arm {arm.name!r}")
    require_device(config.device)
    require_new_run_directory(config.run_directory)
    require_whitening_fits_run(config.model, config.holdout)
    started = time.perf_counter()
    model = build_model(config.model, seed=config.seed, compute_precision=config.precision).to(config.device)
    with closing_feature_cache(model):
        context = AssemblyContext(CardShelf(), config, model)
        structures = assemble_structures(context)
        log_structure_counts(structures)
        inputs_by_game = assemble_inputs(context, structures)
        sources = sources_on(context, structures, inputs_by_game)
        unit_stats = {}
        if arm.units != Units.CARD:
            model.eval()
            builder = unit_builder(arm, model, torch.device(config.device))
            sources, unit_stats = unit_sources(sources, inputs_by_game, builder, context.shelf)
            del builder
            torch.cuda.empty_cache()
            torch.manual_seed(config.seed + QUERY_SEED_OFFSET)
            mlp = model.card_pipeline.embedding_head
            model.card_pipeline.embedding_head = set_head(arm, mlp).to(config.device)
            _logger.info("units: %s", json.dumps(unit_stats))
        run_spec = with_run_whitening_stats(config.model, config.run_directory)
        trainer = ResidentTrainer(dataclasses.replace(config, model=run_spec), sources, model, None)
        create_run_directory(config, run_spec, document)
        (config.run_directory / "arm.json").write_text(json.dumps({
            "arm": arm.name, "units": arm.units.value, "pool": arm.pool.value, "xf_layers": arm.xf_layers,
            "head_parameters": sum(p.numel() for p in model.card_pipeline.embedding_head.parameters()),
            "unit_stats": unit_stats, "setup_seconds": time.perf_counter() - started,
            "overrides": args.overrides, "argv": sys.argv,
        }, indent=1))
        mirror_log_into(config.run_directory / RUN_LOG_NAME)
        torch.cuda.reset_peak_memory_stats()
        trainer.train()
        peak = torch.cuda.max_memory_allocated() / 2**30
        _, peak_ram = working_set_gib()
        _logger.info("peak VRAM allocated during training: %.2f GiB; process peak working set %.2f GiB",
                     peak, peak_ram)
        (config.run_directory / "peak_vram.json").write_text(json.dumps(
            {"peak_allocated_gib": peak, "peak_working_set_gib": peak_ram,
             "train_seconds": time.perf_counter() - started}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
