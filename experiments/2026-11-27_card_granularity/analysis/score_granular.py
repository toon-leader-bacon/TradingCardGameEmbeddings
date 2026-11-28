"""Score Q5's heads on the parent's TEST pass (granular_scoring), into
data/runs/2026-11-27_card_granularity/q5/scores.csv (the parent's long
format; encoder = run name, config = arm). Resumable; at most --limit
heads per invocation (the parent scorer tripped the memory check with
more than 3-4).

Each game's cards are embedded in blocks through the run's arm: the same
UnitBuilder the run trained on (tables, or token states encoded per
block), then the head. The sentinel row gets a zero embedding.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/score_granular.py [--match field] [--limit 3]
"""

import argparse
import json
import logging
import time

import torch
import yaml

import granular_scoring as gs
from granular_arms import ARMS, UnitBuilder, Units, set_head
from granular_training import TABLES_FOR
from granular_units import RUNS, FrozenStages, TokenCounter, saved_table
from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead
from src.training.common.card_shelf import CardShelf

_logger = logging.getLogger("score_granular")
OUTPUT = RUNS / "q5"
HEAD_PREFIX = "card_pipeline.embedding_head."
DEVICE = torch.device("cuda")
TABLE_BLOCK = 4096
TOKEN_BLOCK = 512
FROZEN = "frozen_mean"


def load_head(run) -> tuple[torch.nn.Module, object]:
    arm = ARMS[json.loads((run / "arm.json").read_text())["arm"]]
    spec = yaml.safe_load((run / "latest" / "model_spec.yaml").read_text())["model"]
    mlp = ResidualMlpEmbeddingHead(768, int(spec["card_embedding_size"]),
                                   hidden_dim=int(spec["mlp_hidden_dim"]),
                                   num_blocks=int(spec["mlp_num_blocks"]))
    head = mlp if arm.units == Units.CARD else set_head(arm, mlp)
    state = torch.load(run / "latest" / "encoder.pt", map_location="cpu", weights_only=True)
    head.load_state_dict({k[len(HEAD_PREFIX):]: v for k, v in state.items() if k.startswith(HEAD_PREFIX)})
    return head.to(DEVICE).eval(), arm


class ArmEmbedder:
    """Embeds rows' raw_content through one arm and head."""

    def __init__(self, arm, head, stages: FrozenStages | None, counter: TokenCounter) -> None:
        self._arm = arm
        self._head = head
        self._stages = stages
        self._counter = counter
        self._tables = {name: saved_table(name) for name in TABLES_FOR[arm.units]}
        self._builder = self._new_builder()

    def _new_builder(self) -> UnitBuilder:
        return UnitBuilder(self._arm, self._tables, self._stages, self._counter, DEVICE)

    @torch.no_grad()
    def embed(self, raws: list, game: str) -> torch.Tensor:
        token_arm = self._arm.units in (Units.TOKEN, Units.HYBRID)
        block = TOKEN_BLOCK if token_arm else TABLE_BLOCK
        out = None
        for start in range(0, len(raws), block):
            part = raws[start : start + block]
            builder = self._new_builder() if token_arm else self._builder
            units = builder.build_many([part], games=[game])[0]
            rows = torch.arange(len(part), device=DEVICE)
            # Q5's heads score ragged (as before); Q6's pools are padded only
            packed = units.ragged(rows) if self._head.supports_ragged else units.packed(rows).float()
            result = self._head(packed)
            empty = torch.tensor([r is None for r in part], device=DEVICE)
            result[empty] = 0
            if out is None:
                out = torch.zeros((len(raws), result.shape[1]), device=DEVICE)
            out[start : start + len(part)] = result
            if token_arm:
                del builder, units, packed
                torch.cuda.empty_cache()
        return out


@torch.no_grad()
def _card_embeddings(head, plan) -> torch.Tensor:
    """A card arm's head over the plan's X (the project's rows), in blocks;
    zero at the sentinel."""
    out = torch.cat([head(plan.x[i : i + TABLE_BLOCK].float()) for i in range(0, plan.x.shape[0], TABLE_BLOCK)])
    out[plan.rows.unknown_row] = 0
    return out


def runs_to_score(done: set[str], match: str | None) -> list:
    found = []
    for path in sorted(RUNS.iterdir()):
        if (path / "latest" / "encoder.pt").exists() and (path / "arm.json").exists():
            if path.name not in done and (match is None or match in path.name):
                found.append(path)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--frozen", action="store_true", help="score the frozen mean (no head) only")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUTPUT / "run.log", encoding="utf-8")])
    done = gs.scored_labels(OUTPUT / "scores.csv")
    if args.frozen:
        if FROZEN in done:
            return 0
        plans = gs.build_plans()
        # today's X itself (the cache's rows; zeros at the sentinel)
        gs.append(OUTPUT / "scores.csv", FROZEN, FROZEN, "frozen",
                  gs.score_embeddings(lambda plan: plan.x.float(), plans))
        return 0
    runs = runs_to_score(done, args.match)[: args.limit]
    _logger.info("%d heads to score: %s", len(runs), [r.name for r in runs])
    if not runs:
        return 0
    plans = gs.build_plans()
    shelf = CardShelf()
    raws = {plan.game: gs.raw_by_row(plan.rows, shelf) for plan in plans}
    counter = TokenCounter()
    stages = None
    for run in runs:
        began = time.perf_counter()
        head, arm = load_head(run)
        if arm.units in (Units.TOKEN, Units.HYBRID) and stages is None:
            stages = FrozenStages()
        embedder = ArmEmbedder(arm, head, stages, counter)
        if arm.units == Units.CARD:
            # card arms trained on the project's X (the cache's rows): score on it too
            embeddings = {plan.game: _card_embeddings(head, plan) for plan in plans}
        else:
            embeddings = {plan.game: embedder.embed(raws[plan.game], plan.game.value) for plan in plans}
        rows = gs.score_embeddings(lambda plan: embeddings[plan.game], plans)
        gs.append(OUTPUT / "scores.csv", run.name, arm.name, "granular", rows)
        del embedder, embeddings, head
        torch.cuda.empty_cache()
        _logger.info("%s: scored in %.0f s", run.name, time.perf_counter() - began)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
