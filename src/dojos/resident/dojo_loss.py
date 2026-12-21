"""DojoLoss: what a dojo's task loss hands the trainer for one step."""

from typing import NamedTuple

import torch


class DojoLoss(NamedTuple):
    """value: scalar on the device, differentiable. baseline: scalar on
    the device, detached, >= 0 (an input-ignoring predictor's loss on the
    same examples; 0 when the step has nothing to compare, and the
    trainer floors it)."""

    value: torch.Tensor
    baseline: torch.Tensor
