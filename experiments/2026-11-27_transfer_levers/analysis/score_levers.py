"""Score this experiment's encoders on the TEST pass, with the parent's
scorer (2026-11-26_transfer_metrics/analysis/score_population.py: the
same games, decks, probes and measures), into
data/runs/2026-11-27_transfer_levers/scores/scores.csv (same columns).

Encoders (NOTEBOOK.md, Method):
- controls: the frozen mean; the knob-sweeps base_s0..s4 heads;
- arm A and arm G: every run under data/runs/2026-11-27_transfer_levers/
  with a latest/ checkpoint (an anchor decoder in it is dropped);
- arm W: blends of the frozen mean and a head, cosine = a cos_X +
  (1 - a) cos_head (unit halves weighted sqrt(a), sqrt(1 - a)).

TEST data only. Resumable, like the parent's scorer.

    PYTHONPATH=. python experiments/2026-11-27_transfer_levers/analysis/score_levers.py
"""

import argparse
import logging
import re
import sys
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
import yaml

PARENT = Path("experiments/2026-11-26_transfer_metrics/analysis").resolve()
sys.path.insert(0, str(PARENT))

import score_population as scorer  # noqa: E402
from encoder_population import (  # noqa: E402
    POOLED_WIDTH,
    SWEEPS,
    _digest_of,
    enrichment_digest,
)

from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead  # noqa: E402

_logger = logging.getLogger("score_levers")
RUNS = Path("data/runs/2026-11-27_transfer_levers")
OUTPUT = RUNS / "scores"
HEAD_PREFIX = "card_pipeline.embedding_head."
DROPPED_PREFIX = HEAD_PREFIX + "anchor_decoder."
BASE_SEEDS = tuple(f"batch0/base_s{s}" for s in range(5))
BLEND_HEADS = {
    "batch0/base_s0": SWEEPS / "batch0/base_s0",
    "batch2/depth12": SWEEPS / "batch2/depth12",
    "batch4/width1024_depth12": SWEEPS / "batch4/width1024_depth12",
    "games10_d0": RUNS / "games10_d0",
    # the 3-seed frontier (conclusion review, 2026-11-27)
    "games10_d0_s1": RUNS / "games10_d0_s1",
    "games10_d0_s2": RUNS / "games10_d0_s2",
}
BLEND_WEIGHTS = (0.1, 0.25, 0.75)
# the pool control's blends trace the arm-W frontier HA is judged against
FRONTIER_HEAD = "games10_d0"
FRONTIER_WEIGHTS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.75)


class LeverKind(StrEnum):
    """What a row is (the scores CSV's kind column)."""

    FROZEN = "frozen"
    CONTROL = "checkpoint"
    ANCHOR = "anchor"
    GAMES = "games"
    BLEND = "blend"


@dataclass(frozen=True)
class LeverSpec:
    """One encoder: label (unique), config (seed-free recipe), kind,
    checkpoint (a latest/ directory; None for the frozen mean), frozen_weight
    (BLEND only)."""

    label: str
    config: str
    kind: LeverKind
    checkpoint: Path | None = None
    frozen_weight: float | None = None


@dataclass(frozen=True, eq=False)
class LeverEncoder:
    """A spec and its head (None: frozen mean)."""

    spec: LeverSpec
    head: ResidualMlpEmbeddingHead | None


def lever_specs() -> list[LeverSpec]:
    """Controls, then the new runs, then the blends."""
    specs = [LeverSpec("frozen_mean", "frozen_mean", LeverKind.FROZEN)]
    specs += [
        LeverSpec(run, "base", LeverKind.CONTROL, SWEEPS / run / "latest")
        for run in BASE_SEEDS
    ]
    for path in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if not (path / "latest" / "encoder.pt").exists():
            continue
        kind = LeverKind.ANCHOR if path.name.startswith("anchor") else LeverKind.GAMES
        config = re.sub(r"_s\d+$", "", path.name)
        specs.append(LeverSpec(path.name, config, kind, path / "latest"))
    for run, directory in BLEND_HEADS.items():
        if not (directory / "latest" / "encoder.pt").exists():
            continue
        for weight in (
            FRONTIER_WEIGHTS if run.startswith(FRONTIER_HEAD) else BLEND_WEIGHTS
        ):
            label = f"blend{weight:g}:{run}"
            specs.append(
                LeverSpec(label, label, LeverKind.BLEND, directory / "latest", weight)
            )
    return specs


def load(spec: LeverSpec, reference: str, device: torch.device) -> LeverEncoder:
    """spec's head on device in eval mode, its enrichment checked."""
    if spec.checkpoint is None:
        return LeverEncoder(spec, None)
    model = yaml.safe_load((spec.checkpoint / "model_spec.yaml").read_text())["model"]
    state = torch.load(
        spec.checkpoint / "encoder.pt", map_location="cpu", weights_only=True
    )
    if _digest_of(state) != reference:
        raise ValueError(f"{spec.checkpoint}: enrichment differs from the reference")
    head = ResidualMlpEmbeddingHead(
        POOLED_WIDTH,
        int(model["card_embedding_size"]),
        hidden_dim=int(model["mlp_hidden_dim"]),
        num_blocks=int(model["mlp_num_blocks"]),
    )
    head.load_state_dict(
        {
            key[len(HEAD_PREFIX) :]: value
            for key, value in state.items()
            if key.startswith(HEAD_PREFIX) and not key.startswith(DROPPED_PREFIX)
        }
    )
    return LeverEncoder(spec, head.to(device).eval())


@torch.no_grad()
def embed(encoder: LeverEncoder, x: torch.Tensor) -> torch.Tensor:
    """Embeddings of canonical X rows (the parent scorer calls this)."""
    if encoder.head is None:
        return x
    output = encoder.head(x)
    if encoder.spec.kind != LeverKind.BLEND:
        return output
    weight = encoder.spec.frozen_weight
    assert weight is not None
    return torch.cat(
        [
            weight**0.5 * torch.nn.functional.normalize(x, dim=1),
            (1 - weight) ** 0.5 * torch.nn.functional.normalize(output, dim=1),
        ],
        dim=1,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", help="substring of the labels to score")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(OUTPUT / "run.log", encoding="utf-8"),
        ],
    )
    scorer.embed = embed  # the parent's score_encoder embeds through this
    done = scorer.scored_labels(OUTPUT / "scores.csv")
    specs = [
        s
        for s in lever_specs()
        if s.label not in done and (args.match is None or args.match in s.label)
    ]
    _logger.info("%d encoders to score (%d done)", len(specs), len(done))
    if not specs:
        return 0
    device = torch.device("cuda")
    holdout = scorer.load_checkpoint_holdout(scorer.REFERENCE)
    reference = enrichment_digest(scorer.REFERENCE)
    shelf = scorer.CardShelf()
    started = time.perf_counter()
    x_model = scorer.load_checkpoint_model(
        scorer.REFERENCE, device, "fp16", keep_feature_cache=True
    )
    test = scorer.ScoringPass.TEST
    with scorer.closing_feature_cache(x_model):
        plans = [
            scorer.build_plan(game, role, test, x_model, shelf, holdout)
            for game, role in scorer.game_roles(test).items()
        ]
    del x_model
    torch.cuda.empty_cache()
    _logger.info("games built in %.0f s", time.perf_counter() - started)
    for spec in specs:
        began = time.perf_counter()
        encoder = load(spec, reference, device)
        rows = scorer.score_encoder(encoder, plans)
        del encoder
        scorer.append_rows(
            OUTPUT / "scores.csv",
            scorer.HEADER,
            [
                (spec.label, spec.config, spec.kind.value, test.value)
                + (r.tier, r.game, r.family, r.task, r.scalar, r.value)
                for r in rows
            ],
        )
        _, peak = scorer.working_set_gib()
        _logger.info(
            "%s: %.1f s, peak working set %.1f GiB",
            spec.label,
            time.perf_counter() - began,
            peak,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
