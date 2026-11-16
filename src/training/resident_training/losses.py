"""Losses: a batch's student embeddings -> a LossValue (the loss and its
constant-logit baseline), on the device, with no host read (rule 1).

Both losses L2-normalise the student embeddings S [B, D] and score the
logits S S^T / tau. A row's comparison set is every other row that is
not the same card; InfoNCE further splits it by the batch's positive and
negative masks, while KL grades every pair in it by teacher similarity.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import torch

from src.dojos.contrastive.contrastive_loss import (
    constant_logit_baseline_on_device,
    cosine_logits,
    info_nce_on_device,
)
from src.schema.splits import Split
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.sampling import TrainingBatch
from src.training.resident_training.target_table import TargetTables

# The splits a resident loss scores (TeacherKlLoss needs a table for each)
_SCORED_SPLITS = (Split.TRAIN, Split.TEST)


@dataclass(frozen=True, eq=False)
class LossValue:
    """One batch's loss and baseline: device scalars, read only at log and
    round boundaries.

    loss: with grad during training.
    baseline: the same loss for a student with constant logits (InfoNCE)
        or a uniform distribution (KL); no grad.
    """

    loss: torch.Tensor
    baseline: torch.Tensor


class BatchLoss(Protocol):
    """Strategy: how one source scores its batches."""

    @property
    def rows(self) -> CardRows | None:
        """The one game this loss is bound to, or None if it works on any
        game's batches. Inputs: none. Output: CardRows or None.
        Side effects: none. Exceptions: none."""
        ...

    @property
    def device(self) -> torch.device | None:
        """Where the loss's own tensors are (its batches must be there
        too), or None if it holds none. Inputs: none.
        Output: torch.device or None. Side effects: none.
        Exceptions: none."""
        ...

    def __call__(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """Score one batch.

        Inputs: embeddings (float [B, D], the head's output for batch's
            rows, in batch order), batch.
        Output: LossValue on embeddings' device.
        Side effects: none beyond autograd. Exceptions: none (no checks
            per step; rule 2).
        """
        ...


class InfoNceLoss:
    """Satisfies BatchLoss: the object path's per-positive InfoNCE, each
    (anchor, positive) pair scored against the anchor's negatives only,
    averaged over the anchor's positives, then over anchors with one.
    Game-agnostic (rows is None)."""

    def __init__(self, temperature: float) -> None:
        """Inputs: temperature (> 0, finite). Output: none.
        Side effects: none. Exceptions: ValueError for any other
            temperature."""
        _require_temperature(temperature)
        self._temperature = temperature

    @property
    def rows(self) -> CardRows | None:
        """See BatchLoss: None. Inputs: none. Output: None.
        Side effects: none. Exceptions: none."""
        return None

    @property
    def device(self) -> torch.device | None:
        """See BatchLoss: None (no tensors of its own). Inputs: none.
        Output: None. Side effects: none. Exceptions: none."""
        return None

    def __call__(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """See BatchLoss.

        Example:
            >>> InfoNceLoss(0.07)(head(x), batch).loss
            tensor(5.81, device='cuda:0', grad_fn=...)
        """
        logits = cosine_logits(embeddings, self._temperature)
        return LossValue(
            loss=info_nce_on_device(logits, batch.positives, batch.negatives),
            baseline=constant_logit_baseline_on_device(
                batch.positives, batch.negatives
            ),
        )


class TeacherKlLoss:
    """Satisfies BatchLoss: each row's target is the softmax, at the same
    tau, of the teacher's cosines to the row's comparison set (other rows,
    other cards); the loss is KL(target || student softmax over the same
    set), averaged over rows. Bound to one game: it holds that game's
    TRAIN and TEST TargetTables and reads the batch split's."""

    def __init__(
        self, temperature: float, targets: TargetTables, rows: CardRows
    ) -> None:
        """Bind the loss to one game's targets, checked here (rule 2).

        Inputs: temperature (> 0, finite), targets (TRAIN and TEST tables),
            rows (the game's row space).
        Output: none. Side effects: none.
        Exceptions: ValueError for a bad temperature, a missing TRAIN or
            TEST table, a table filed under another split than its own, a
            table built against another row space than rows, or the two
            tables on different devices.

        Example:
            >>> TeacherKlLoss(0.07, {Split.TRAIN: train, Split.TEST: test}, rows)
        """
        _require_temperature(temperature)
        _require_split_targets(targets, rows)
        self._temperature = temperature
        self._targets = targets
        self._rows = rows

    @property
    def rows(self) -> CardRows | None:
        """See BatchLoss: the game's rows. Inputs: none. Output: CardRows.
        Side effects: none. Exceptions: none."""
        return self._rows

    @property
    def device(self) -> torch.device:
        """See BatchLoss: the target tables' device. Inputs: none.
        Output: torch.device. Side effects: none. Exceptions: none."""
        return self._targets[Split.TRAIN].device

    def __call__(self, embeddings: torch.Tensor, batch: TrainingBatch) -> LossValue:
        """See BatchLoss.

        Example:
            >>> kl(head(x), batch).baseline
            tensor(0.42, device='cuda:0')
        """
        targets = self._targets[batch.split].vectors[batch.rows]

        # Each row's comparison set: the other cards in the batch
        compared = batch.rows.unsqueeze(1) != batch.rows.unsqueeze(0)

        # Teacher and student distributions over that set
        teacher_log_p = _masked_log_softmax(
            cosine_logits(targets, self._temperature), compared
        )
        student_log_p = _masked_log_softmax(
            cosine_logits(embeddings, self._temperature), compared
        )
        return LossValue(
            loss=_mean_kl(teacher_log_p, student_log_p, compared),
            baseline=_mean_kl_from_uniform(teacher_log_p, compared).detach(),
        )


def _masked_log_softmax(logits: torch.Tensor, compared: torch.Tensor) -> torch.Tensor:
    """Private helper - consumer is TeacherKlLoss.__call__. Log softmax of
    each row over its compared entries; other entries hold 0 (via
    torch.where, never -inf times 0), and a row with nothing compared is
    all zeros, so no NaN reaches the gradient.

    Inputs: logits, compared (bool) [B, B]. Output: [B, B].
    Side effects: none beyond autograd. Exceptions: none.
    """
    masked = logits.masked_fill(~compared, float("-inf"))
    # A row with nothing compared reduces over zeros, never over all -inf
    has_any = compared.any(dim=1, keepdim=True)
    finite = torch.where(has_any, masked, torch.zeros_like(logits))
    log_p = finite - torch.logsumexp(finite, dim=1, keepdim=True)
    return torch.where(compared, log_p, torch.zeros_like(log_p))


def _mean_kl(
    teacher_log_p: torch.Tensor, student_log_p: torch.Tensor, compared: torch.Tensor
) -> torch.Tensor:
    """Private helper - single consumer is TeacherKlLoss.__call__.

    Inputs: teacher_log_p, student_log_p, compared [B, B].
    Output: scalar: the mean, over rows with something compared, of
        sum_j p_t (log p_t - log p_s) over compared j.
    Side effects: none beyond autograd. Exceptions: none.
    """
    teacher_p = _compared_probabilities(teacher_log_p, compared)
    per_row = (teacher_p * (teacher_log_p - student_log_p)).sum(dim=1)
    return _mean_over_rows_with_comparisons(per_row, compared)


def _mean_kl_from_uniform(
    teacher_log_p: torch.Tensor, compared: torch.Tensor
) -> torch.Tensor:
    """Private helper - single consumer is TeacherKlLoss.__call__. The KL
    a uniform student would score: sum_j p_t log p_t + ln |compared row|,
    averaged as _mean_kl.

    Inputs: teacher_log_p, compared [B, B]. Output: scalar (the caller
        detaches it).
    Side effects: none. Exceptions: none.
    """
    teacher_p = _compared_probabilities(teacher_log_p, compared)
    counts = compared.sum(dim=1).clamp(min=1).to(teacher_log_p.dtype)
    per_row = (teacher_p * teacher_log_p).sum(dim=1) + torch.log(counts)
    return _mean_over_rows_with_comparisons(per_row, compared)


def _compared_probabilities(
    log_p: torch.Tensor, compared: torch.Tensor
) -> torch.Tensor:
    """Private helper - consumers are _mean_kl and _mean_kl_from_uniform.

    Inputs: log_p (_masked_log_softmax's), compared [B, B].
    Output: exp(log_p) where compared, exactly 0 elsewhere.
    Side effects: none beyond autograd. Exceptions: none.
    """
    return torch.where(compared, log_p.exp(), torch.zeros_like(log_p))


def _mean_over_rows_with_comparisons(
    per_row: torch.Tensor, compared: torch.Tensor
) -> torch.Tensor:
    """Private helper - consumers are _mean_kl and _mean_kl_from_uniform.
    The mean of per_row over rows with something compared, the count
    clamped on the device (no sync).

    Inputs: per_row [B], compared bool [B, B]. Output: scalar.
    Side effects: none beyond autograd. Exceptions: none.
    """
    has_any = compared.any(dim=1)
    total = torch.where(has_any, per_row, torch.zeros_like(per_row)).sum()
    return total / has_any.sum().clamp(min=1)


def _require_temperature(temperature: float) -> None:
    """Private helper - consumers are InfoNceLoss and TeacherKlLoss.

    Inputs: temperature. Output: none. Side effects: none.
    Exceptions: ValueError unless 0 < temperature < inf.
    """
    if not 0 < temperature < math.inf:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")


def _require_split_targets(targets: TargetTables, rows: CardRows) -> None:
    """Private helper - single consumer is TeacherKlLoss.__init__.

    Inputs: targets, rows. Output: none. Side effects: none.
    Exceptions: ValueError for a missing TRAIN or TEST table, a table
        whose split is not its key, rows.require_same_rows's, or tables on
        different devices.
    """
    for split in _SCORED_SPLITS:
        table = targets.get(split)
        if table is None:
            raise ValueError(f"TeacherKlLoss needs a {split} target table")
        if table.split is not split:
            raise ValueError(f"the {split} target table was built for {table.split}")
        rows.require_same_rows(table.rows, f"the {split} target table")
    train_device = targets[Split.TRAIN].device
    if targets[Split.TEST].device != train_device:
        raise ValueError(
            f"the TRAIN target table is on {train_device}, the TEST one on "
            f"{targets[Split.TEST].device}"
        )
