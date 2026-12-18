"""A resident run with an anchor term added to every source's loss
(NOTEBOOK.md, arm A). Proof of concept, experiment-local: the trainer,
the sources and the round scorer are the project's, built as
scripts/run_resident_training.py builds them; only each source's
BatchLoss is wrapped.

Two anchors, both toward the card's canonical frozen X (slot 0), whatever
slot the head was fed (so a masked input is anchored to its full card):

- recon: a linear decoder (D -> 768, registered on the head as
  `anchor_decoder`, so the trainer's optimizer trains it and the
  checkpoint carries it; scorers drop it) reconstructs canonical X;
  term = mean squared error / mean squared norm of the batch's centred X
  (about 1 - R^2). The masked-field analogue of a metric dojo.
- relational: KL from the softmax of canonical X's in-batch cosines to
  the softmax of the head's, at the run's temperature, over other cards
  (TeacherKlLoss's arithmetic, with frozen X as the teacher).

loss = contrastive + beta * anchor. The baseline is the contrastive one,
so logged normalized losses include the anchor term.

    PYTHONPATH=. python experiments/2026-11-27_transfer_levers/analysis/anchored_training.py \
        experiments/2026-11-27_transfer_levers/configs/anchor_recon_b1.yaml \
        --anchor recon --beta 1.0
"""

import argparse
import dataclasses
import json
import logging
import sys
from enum import StrEnum
from pathlib import Path

import torch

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
from src.training.common.config_parsing.config_document import (
    apply_overrides,
    read_config_document,
)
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
    assemble_scoring_sets,
    assemble_structures,
    round_scorer_of,
    sources_on,
)
from src.training.resident_training.batch_source import GroupSource
from src.training.resident_training.losses import (
    BatchLoss,
    LossValue,
    _masked_log_softmax,
    _mean_kl,
    _mean_kl_from_uniform,
)
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.resident_trainer import ResidentTrainer
from src.training.resident_training.sampling import TrainingBatch

_logger = logging.getLogger("anchored_training")
CANONICAL_SLOT = 0
DECODER_NAME = "anchor_decoder"


class AnchorKind(StrEnum):
    """Which anchor term."""

    RECON = "recon"
    RELATIONAL = "relational"


class AnchorTracker:
    """Device sums of the anchor term (and, for relational, the teacher's
    KL from uniform: near 0 means the frozen teacher is flat at this
    temperature) per split, shared by every wrapped source; every
    LOG_EVERY calls on TRAIN it reads them once, logs and appends a row to
    anchor_log.csv in the run directory, then resets."""

    LOG_EVERY = 2000

    def __init__(self, path: Path) -> None:
        self._path = path
        self._sums: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}
        self._train_calls = 0

    def add(self, split: str, anchor: torch.Tensor, flatness: torch.Tensor) -> None:
        pair = torch.stack([anchor.detach(), flatness.detach()])
        self._sums[split] = self._sums.get(split, torch.zeros_like(pair)) + pair
        self._counts[split] = self._counts.get(split, 0) + 1
        if split == "train":
            self._train_calls += 1
            if self._train_calls % self.LOG_EVERY == 0:
                self.flush()

    def flush(self) -> None:
        new = not self._path.exists()
        with self._path.open("a", encoding="utf-8") as handle:
            if new:
                handle.write("train_calls,split,calls,anchor,teacher_kl_from_uniform\n")
            for split, total in self._sums.items():
                anchor, flatness = (total / self._counts[split]).tolist()
                _logger.info(
                    "anchor %s: %.4f (teacher KL from uniform %.4f) over %d calls",
                    split,
                    anchor,
                    flatness,
                    self._counts[split],
                )
                handle.write(
                    f"{self._train_calls},{split},{self._counts[split]},"
                    f"{anchor:.6f},{flatness:.6f}\n"
                )
        self._sums, self._counts = {}, {}


class AnchoredLoss:
    """Satisfies BatchLoss: inner's loss plus beta times an anchor toward
    canonical X. Bound to whatever inner is bound to."""

    def __init__(
        self,
        inner: BatchLoss,
        features: torch.Tensor,
        kind: AnchorKind,
        beta: float,
        temperature: float,
        decoder: torch.nn.Module | None,
        tracker: AnchorTracker,
    ) -> None:
        """Inputs: inner, features (the game's X [n, V, 768]), kind, beta
        (>= 0), temperature (relational), decoder (recon only), tracker.
        Output: none. Side effects: none. Exceptions: ValueError for a
        recon anchor without a decoder."""
        if kind == AnchorKind.RECON and decoder is None:
            raise ValueError("a recon anchor needs a decoder")
        self._inner = inner
        self._features = features
        self._kind = kind
        self._beta = beta
        self._temperature = temperature
        self._decoder = decoder
        self._tracker = tracker

    @property
    def rows(self):
        """See BatchLoss: inner's."""
        return self._inner.rows

    @property
    def device(self) -> torch.device:
        """See BatchLoss: X's device."""
        return self._features.device

    def __call__(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """See BatchLoss."""
        value = self._inner(embeddings, batch)
        target = self._features[batch.rows, CANONICAL_SLOT].float()
        if self._kind == AnchorKind.RECON:
            assert self._decoder is not None
            centred = target - target.mean(dim=0, keepdim=True)
            error = self._decoder(embeddings) - target
            anchor = (error**2).sum(dim=1).mean() / (centred**2).sum(dim=1).mean()
            flatness = torch.zeros_like(anchor)
        else:
            compared = batch.rows.unsqueeze(1) != batch.rows.unsqueeze(0)
            teacher = _masked_log_softmax(_cosines(target, self._temperature), compared)
            anchor = _mean_kl(
                teacher,
                _masked_log_softmax(_cosines(embeddings, self._temperature), compared),
                compared,
            )
            flatness = _mean_kl_from_uniform(teacher, compared)
        self._tracker.add(batch.split.value, anchor, flatness)
        return LossValue(value.loss + self._beta * anchor, value.baseline)


def _cosines(units: torch.Tensor, temperature: float) -> torch.Tensor:
    normalized = torch.nn.functional.normalize(units, dim=1)
    return normalized @ normalized.T / temperature


def anchored_sources(
    sources: list,
    kind: AnchorKind,
    beta: float,
    temperature: float,
    head,
    tracker: AnchorTracker,
) -> list:
    """Every source with its loss wrapped (one decoder shared by all)."""
    decoder = None
    if kind == AnchorKind.RECON:
        sample = sources[0].tensors.inputs.features
        decoder = torch.nn.Linear(head.output_dim, sample.shape[-1]).to(sample.device)
        head.add_module(DECODER_NAME, decoder)
    return [
        dataclasses.replace(
            source,
            batch_loss=AnchoredLoss(
                source.batch_loss,
                source.tensors.inputs.features,
                kind,
                beta,
                temperature,
                decoder,
                tracker,
            ),
        )
        for source in sources
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--anchor", choices=[k.value for k in AnchorKind], required=True
    )
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument(
        "--pilot", action="store_true", help="allow a run_directory of any name"
    )
    add_logging_arguments(parser)
    args = parser.parse_args()
    configure_logging(logging_settings_from(args, script_log_path(__file__)))
    document = apply_overrides(read_config_document(args.config), args.overrides)
    config = parse_resident_config(document)
    expected = f"anchor_{args.anchor}_b{args.beta:g}"
    if config.run_directory.name != expected and not args.pilot:
        raise SystemExit(
            f"run_directory {config.run_directory.name!r} does not name the "
            f"anchor flags ({expected!r}); pass --pilot for a pilot"
        )
    require_device(config.device)
    require_new_run_directory(config.run_directory)
    require_whitening_fits_run(config.model, config.holdout)
    model = build_model(
        config.model, seed=config.seed, compute_precision=config.precision
    ).to(config.device)
    with closing_feature_cache(model):
        context = AssemblyContext(CardShelf(), config, model)
        structures = assemble_structures(context)
        log_structure_counts(structures)
        scoring_sets = assemble_scoring_sets(context, structures)
        inputs_by_game = assemble_inputs(context, structures)
        sources = sources_on(context, structures, inputs_by_game)
        if not all(isinstance(s, GroupSource) for s in sources):
            raise SystemExit("every source must be a GroupSource to wrap")
        head = model.card_pipeline.embedding_head
        sources = anchored_sources(
            sources,
            AnchorKind(args.anchor),
            args.beta,
            config.loss.temperature,
            head,
            AnchorTracker(config.run_directory / "anchor_log.csv"),
        )
        scorer = round_scorer_of(scoring_sets, inputs_by_game, config.scoring)
        run_spec = with_run_whitening_stats(config.model, config.run_directory)
        trainer = ResidentTrainer(
            dataclasses.replace(config, model=run_spec), sources, model, scorer
        )
        create_run_directory(config, run_spec, document)
        (config.run_directory / "anchor.json").write_text(
            json.dumps(
                {
                    "anchor": args.anchor,
                    "beta": args.beta,
                    "overrides": args.overrides,
                    "argv": sys.argv,
                }
            )
        )
        mirror_log_into(config.run_directory / RUN_LOG_NAME)
        trainer.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
