"""The teacher-KL core and its uniform baseline: device tensors in, device
scalars out, no host read. Used by the resident teacher neighbour dojos
(src/dojos/resident/contrastive/pair_objectives.py).

Each row's target distribution is the softmax, at the temperature, of
its teacher vector's cosines to the rows in its comparison set; the
student's is the same over its embeddings. The loss is KL(target ||
student), the mean over the rows that compare with at least one row. A
row with an empty comparison set contributes nothing (no NaN reaches
the gradient: masked entries are selected with torch.where, never
multiplied by -inf).
"""

import torch
from torch import Tensor

from src.dojos.loss.info_nce import cosine_logits


def teacher_kl(
    embeddings: Tensor, targets: Tensor, compared: Tensor, temperature: float
) -> Tensor:
    """Mean KL(teacher softmax || student softmax) over the rows with a
    comparison.

    Inputs: embeddings (float [n, D]), targets (float32 [n, D_t], the
        teacher vectors), compared (bool [n, n], False on the diagonal),
        temperature (> 0), all on one device.
    Output: scalar Tensor (differentiable; 0 when no row compares).
    Side effects: none beyond autograd. Exceptions: none.

    Example:
        >>> teacher_kl(embeddings, task.targets, task.compared, 0.07)
        tensor(0.31, device='cuda:0', grad_fn=...)
    """
    per_row = teacher_kl_terms(embeddings, targets, compared, temperature)
    return _mean_over_comparing_rows(per_row, compared)


def teacher_kl_terms(
    embeddings: Tensor, targets: Tensor, compared: Tensor, temperature: float | Tensor
) -> Tensor:
    """Each row's KL(teacher || student) over its comparison set (0 for a
    row comparing with nothing): teacher_kl's per row.

    Inputs: as teacher_kl, except temperature may be float [n, 1] (each
        row's own). Output: float [n]. Side effects: none beyond
        autograd. Exceptions: none.

    Example:
        >>> teacher_kl_terms(embeddings, targets, compared, 0.07).shape
        torch.Size([1024])
    """
    # Teacher and student log-distributions over each row's set
    teacher_log_p = _masked_log_softmax(cosine_logits(targets, temperature), compared)
    student_log_p = _masked_log_softmax(
        cosine_logits(embeddings, temperature), compared
    )

    # Each row's KL (rows comparing with nothing hold 0)
    teacher_p = _compared_probabilities(teacher_log_p, compared)
    return (teacher_p * (teacher_log_p - student_log_p)).sum(dim=1)


def uniform_kl_baseline(
    targets: Tensor, compared: Tensor, temperature: float
) -> Tensor:
    """What teacher_kl gives for a uniform student: sum_j p_t log p_t +
    ln |set|, averaged as teacher_kl.

    Inputs: targets (float32 [n, D_t]), compared (bool [n, n]),
        temperature (> 0), on one device.
    Output: detached float32 scalar Tensor >= 0.
    Side effects: none. Exceptions: none.

    Example:
        >>> uniform_kl_baseline(task.targets, task.compared, 0.07)
        tensor(0.42, device='cuda:0')
    """
    per_row = uniform_kl_terms(targets, compared, temperature)
    return _mean_over_comparing_rows(per_row, compared)


def uniform_kl_terms(
    targets: Tensor, compared: Tensor, temperature: float | Tensor
) -> Tensor:
    """Each row's uniform-student KL (0 for a row comparing with
    nothing): uniform_kl_baseline's per row.

    Inputs: as uniform_kl_baseline, temperature also float [n, 1].
    Output: detached float [n]. Side effects: none. Exceptions: none.

    Example:
        >>> uniform_kl_terms(targets, compared, 0.07).shape
        torch.Size([1024])
    """
    with torch.no_grad():
        teacher_log_p = _masked_log_softmax(
            cosine_logits(targets, temperature), compared
        )
        teacher_p = _compared_probabilities(teacher_log_p, compared)
        counts = compared.sum(dim=1).clamp(min=1).to(teacher_log_p.dtype)
        per_row = (teacher_p * teacher_log_p).sum(dim=1) + torch.log(counts)
        return torch.where(compared.any(dim=1), per_row, 0.0)


def _masked_log_softmax(logits: Tensor, compared: Tensor) -> Tensor:
    """Log softmax of each row over its compared entries; other entries
    hold 0, and a row with nothing compared is all zeros.

    Private helper - callers are teacher_kl and uniform_kl_baseline.
    Inputs: logits [n, n], compared bool [n, n]. Output: [n, n].
    Side effects: none beyond autograd. Exceptions: none.
    """
    masked = logits.masked_fill(~compared, float("-inf"))
    # A row with nothing compared reduces over zeros, never over all -inf
    has_any = compared.any(dim=1, keepdim=True)
    finite = torch.where(has_any, masked, torch.zeros_like(logits))
    log_p = finite - torch.logsumexp(finite, dim=1, keepdim=True)
    return torch.where(compared, log_p, torch.zeros_like(log_p))


def _compared_probabilities(log_p: Tensor, compared: Tensor) -> Tensor:
    """exp(log_p) where compared, exactly 0 elsewhere.

    Private helper - callers are teacher_kl and uniform_kl_baseline.
    Inputs: log_p, compared [n, n]. Output: [n, n].
    Side effects: none beyond autograd. Exceptions: none.
    """
    return torch.where(compared, log_p.exp(), torch.zeros_like(log_p))


def _mean_over_comparing_rows(per_row: Tensor, compared: Tensor) -> Tensor:
    """The mean of per_row over rows with something compared, the count
    clamped on the device (no sync).

    Private helper - callers are teacher_kl and uniform_kl_baseline.
    Inputs: per_row [n], compared bool [n, n]. Output: scalar.
    Side effects: none beyond autograd. Exceptions: none.
    """
    has_any = compared.any(dim=1)
    total = torch.where(has_any, per_row, torch.zeros_like(per_row)).sum()
    return total / has_any.sum().clamp(min=1)
