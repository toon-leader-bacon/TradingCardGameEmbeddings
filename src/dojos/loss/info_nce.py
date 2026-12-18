"""The InfoNCE core and its constant-logit baseline: device masks in,
device scalars out, no host read. Shared by the resident contrastive
dojos (src/dojos/resident/contrastive/) and the object path's
info_nce_loss (src/dojos/contrastive/contrastive_loss.py), which keeps
its host checks and hands its math here.

Logits are cosine similarities (L2 normalisation inside the core) over a
temperature. Anchor i's negatives are the rows that are neither ignored
nor positive for it, never i itself. Each (anchor, positive) pair is
scored against the anchor's negatives only; the loss is the weighted
mean over each anchor's positives, then the mean over the anchors that
have one. An anchor with no negative contributes 0 with a zero gradient;
there is no degenerate-batch error on the device (the resident trainer
floors a near-zero baseline).
"""

import math

import torch
from torch import Tensor


def require_temperature(temperature: float) -> None:
    """Raise unless temperature is > 0 and finite.

    Inputs: temperature. Output: none. Side effects: none.
    Exceptions: ValueError naming the value.

    Example:
        >>> require_temperature(0.07)
    """
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be > 0 and finite, got {temperature}")


def info_nce(
    embeddings: Tensor,
    positives: Tensor,
    ignored: Tensor,
    temperature: float | Tensor,
) -> Tensor:
    """Mean per-positive InfoNCE over the anchors with a positive.

    Inputs: embeddings (float [n, D]), positives (float [n, n]: 0 for
        no positive, else the pair's weight; 1 for plain positives),
        ignored (bool [n, n]: pairs that are neither positive nor
        negative), temperature (> 0: a float, or a 0-dim tensor such as a
        learned ContrastiveTemperature's, which then gets the gradient),
        all on one device.
    Output: scalar Tensor (differentiable; 0 when no anchor has a
        positive).
    Side effects: none beyond autograd. Exceptions: none (no checks per
        step).

    Example:
        >>> info_nce(embeddings, masks.positives, masks.ignored, 0.07)
        tensor(5.81, device='cuda:0', grad_fn=...)
    """
    # Scaled cosine logits, and each anchor's negatives
    logits = cosine_logits(embeddings, temperature)
    negatives = _negatives(positives, ignored)

    # Each anchor's log-sum-exp over its negatives (finite), then every
    # (anchor, candidate) term; anchors without negatives give exactly 0
    negative_lse = _negative_log_sum_exp(logits, negatives)
    pair_losses = _pair_losses(logits, negative_lse, negatives.any(dim=1))

    # Weighted mean over each anchor's positives, then over anchors
    return _mean_over_anchors(pair_losses, positives)


def constant_logit_baseline(positives: Tensor, ignored: Tensor) -> Tensor:
    """What info_nce gives when every logit is equal: each positive term
    is ln(1 + the anchor's negatives), so the baseline is the mean of
    that over the anchors with a positive (weights cancel). Counted from
    the same masks, so duplicates and absent rows count as in the loss.

    Inputs: positives (float [n, n]), ignored (bool [n, n]), on one
        device.
    Output: detached float32 scalar Tensor >= 0 (0 when no anchor has
        both a positive and a negative).
    Side effects: none. Exceptions: none.

    Example:
        >>> constant_logit_baseline(masks.positives, masks.ignored)
        tensor(6.9305, device='cuda:0')
    """
    with torch.no_grad():
        negative_counts = _negatives(positives, ignored).sum(dim=1)
        is_anchor = (positives > 0).any(dim=1)
        terms = torch.log1p(negative_counts.to(torch.float32))
        total = torch.where(is_anchor, terms, torch.zeros_like(terms)).sum()
        return total / is_anchor.sum().clamp(min=1)


def cosine_logits(vectors: Tensor, temperature: float | Tensor) -> Tensor:
    """Every pair's cosine similarity over the temperature (an all-zero
    row has cosine 0 with everything). Shared by info_nce and the
    teacher-KL core (teacher_kl.py).

    Inputs: vectors (float [n, D]), temperature (> 0, a float or a 0-dim
        tensor).
    Output: [n, n]. Side effects: none beyond autograd. Exceptions: none.

    Example:
        >>> cosine_logits(torch.eye(2), 0.5)
        tensor([[2., 0.], [0., 2.]])
    """
    normalized = torch.nn.functional.normalize(vectors, dim=1)
    return (normalized @ normalized.T) / temperature


def _negatives(positives: Tensor, ignored: Tensor) -> Tensor:
    """Each anchor's negatives: not ignored, not positive, not itself.

    Private helper - callers are info_nce and constant_logit_baseline.
    Inputs: positives (float [n, n]), ignored (bool [n, n]).
    Output: bool [n, n]. Side effects: none. Exceptions: none.
    """
    count = positives.shape[0]
    itself = torch.eye(count, dtype=torch.bool, device=positives.device)
    return ~ignored & (positives == 0) & ~itself


def _negative_log_sum_exp(logits: Tensor, negatives: Tensor) -> Tensor:
    """Each anchor's logsumexp over its negatives; a row with none holds
    a finite placeholder (never a logsumexp over an all -inf row, whose
    gradient is NaN); _pair_losses selects those rows away.

    Private helper - single caller is info_nce.
    Inputs: logits [n, n], negatives bool [n, n]. Output: [n].
    Side effects: none beyond autograd. Exceptions: none.
    """
    has_negative = negatives.any(dim=1, keepdim=True)
    masked = logits.masked_fill(~negatives, float("-inf"))
    finite = torch.where(has_negative, masked, torch.zeros_like(logits))
    return torch.logsumexp(finite, dim=1)


def _pair_losses(logits: Tensor, negative_lse: Tensor, has_negative: Tensor) -> Tensor:
    """Every (anchor, candidate) term logaddexp(l[i, j], lse[i]) -
    l[i, j], exactly 0 (torch.where, zero gradient) for an anchor with
    no negative. Only positive pairs are read later.

    Private helper - single caller is info_nce.
    Inputs: logits [n, n], negative_lse [n], has_negative bool [n].
    Output: [n, n]. Side effects: none beyond autograd. Exceptions: none.
    """
    terms = torch.logaddexp(logits, negative_lse.unsqueeze(1)) - logits
    return torch.where(has_negative.unsqueeze(1), terms, torch.zeros_like(terms))


def _mean_over_anchors(pair_losses: Tensor, positives: Tensor) -> Tensor:
    """Weighted mean over each anchor's positives, then the mean over the
    anchors with a positive weight. Non-positive pairs are excluded with
    torch.where (not multiplication alone), so their values cannot leak
    NaN; counts are clamped on the device (no sync).

    Private helper - single caller is info_nce.
    Inputs: pair_losses [n, n], positives float [n, n]. Output: scalar.
    Side effects: none beyond autograd. Exceptions: none.
    """
    # Each anchor's weighted mean over its positives
    is_positive = positives > 0
    weighted = torch.where(
        is_positive, pair_losses * positives, torch.zeros_like(pair_losses)
    )
    weight_sums = positives.sum(dim=1)
    anchor_means = weighted.sum(dim=1) / weight_sums.clamp(min=1e-12)

    # Mean over the anchors that have a positive
    is_anchor = is_positive.any(dim=1)
    anchor_total = torch.where(
        is_anchor, anchor_means, torch.zeros_like(anchor_means)
    ).sum()
    return anchor_total / is_anchor.sum().clamp(min=1)
