"""Round-end scoring of resident dojos: deterministic draws and one
split's example-weighted loss.

Every round scores the same inputs: a dojo's scoring draws come from
(run seed, dojo name, split) through a stable hash, not Python's hash,
which is salted per process.
"""

import hashlib
from typing import Any

import numpy as np
import torch

from src.dojos.resident.orders import StepDraws
from src.dojos.resident.resident_dojo import ResidentDojo
from src.schema.splits import Split
from src.training.recording.reports import SplitLoss
from src.training.resident.order_composition import OrderRunner

# The bits of a digest a torch generator seed keeps
_TORCH_SEED_MASK = 2**63 - 1


def scoring_draws(
    seed: int, dojo: str, split: Split, device: torch.device
) -> StepDraws:
    """The fixed draws a dojo's split is scored with: a numpy generator and
    a torch generator on device, both seeded from a blake2b digest of
    (seed, dojo, split).

    Inputs: seed (the run's), dojo, split, device.
    Output: StepDraws, fresh each call (the same values every call).
    Side effects: none. Exceptions: none.

    Example:
        >>> draws = scoring_draws(0, "decks.mtg", Split.VALIDATION, device)
    """
    key = f"{seed}|{dojo}|{split.value}".encode("utf-8")
    digest = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    host = np.random.default_rng(digest)
    generator = torch.Generator(device=device)
    # torch seeds must fit in a signed 64-bit integer
    generator.manual_seed(digest & _TORCH_SEED_MASK)
    return StepDraws(host, generator)


class SplitScorer:
    """Scores dojos on a split for one run, through the run's
    OrderRunner (what a training step uses, less the generators)."""

    def __init__(self, runner: OrderRunner, baseline_floor: float) -> None:
        """Inputs: runner (the run's model, composer and budget),
            baseline_floor (> 0; the scored baseline is clamped to it).
        Output: none (constructor). Side effects: none.
        Exceptions: ValueError for baseline_floor <= 0.

        Example:
            >>> scorer = SplitScorer(runner, baseline_floor_of(plan.loss_weighting))
        """
        if not baseline_floor > 0:
            raise ValueError(f"baseline_floor must be > 0, got {baseline_floor}")
        self._runner = runner
        self._baseline_floor = baseline_floor

    def scored(
        self,
        dojo: ResidentDojo[Any],
        split: Split,
        max_examples: int,
        draws: StepDraws,
    ) -> SplitLoss | None:
        """dojo's example-weighted mean loss and baseline over its scoring
        orders on split, the baseline clamped to the floor (SplitLoss
        refuses one <= 0). Run under torch.no_grad; the caller sets the
        model and head to eval mode. Sums stay on the device until one
        read at the end.

        Inputs: dojo, split (not TRAIN), max_examples (>= 1), draws
            (scoring_draws').
        Output: SplitLoss, or None when the split has no examples.
        Side effects: advances draws; one device read.
        Exceptions: ValueError if an order does not fill the budget;
            whatever the dojo, composer or model raises.

        Example:
            >>> scorer.scored(dojo, Split.VALIDATION, 2000, draws)
        """
        loss_sum: torch.Tensor | None = None
        baseline_sum: torch.Tensor | None = None
        examples = 0

        # Each order's loss and baseline, weighted by its examples, summed on the device
        with torch.no_grad():
            budget = self._runner.budget
            for order in dojo.scoring_orders(split, budget, max_examples, draws):
                loss = self._runner.loss_of(dojo, order, draws.device)
                weighted_loss = loss.value.float() * order.examples
                weighted_baseline = loss.baseline.float() * order.examples
                loss_sum = (
                    weighted_loss if loss_sum is None else loss_sum + weighted_loss
                )
                baseline_sum = (
                    weighted_baseline
                    if baseline_sum is None
                    else baseline_sum + weighted_baseline
                )
                examples += order.examples
        if loss_sum is None or baseline_sum is None or examples == 0:
            return None

        # The one read: means, the baseline floored
        mean_loss, mean_baseline = (
            torch.stack([loss_sum, baseline_sum]) / examples
        ).tolist()
        return SplitLoss(mean_loss, max(mean_baseline, self._baseline_floor))
