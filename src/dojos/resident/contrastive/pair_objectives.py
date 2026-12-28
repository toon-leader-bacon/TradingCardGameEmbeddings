"""PairObjective: what the single card style scores a laid-out order with
(a Strategy, so a style lays out once and the loss is a knob).

Two objectives:
- InfoNceObjective: the layout's masks into the InfoNCE core
  (src/dojos/loss/info_nce.py) with its constant-logit baseline.
- TeacherKlObjective (teacher-KL): each row's target is the softmax, at
  the same temperature, of its teacher vector's cosines to the row's
  comparison set (every other present row holding another card); the
  loss is KL(target || student softmax over the same set), its baseline
  a uniform student's (src/dojos/loss/teacher_kl.py).

The task data each builds is its own (PairMasks, KlTask), built from the
style's LaidOutRows at order time, so the loss reads only the order.
"""

from typing import NamedTuple, Protocol

from torch import Tensor

from src.dojos.loss.info_nce import constant_logit_baseline, info_nce
from src.dojos.resident.contrastive.contrastive_lessons import (
    SingleCardLessons,
    TeacherKlLessons,
)
from src.dojos.resident.contrastive.contrastive_style import HostTargets, LessonPlan
from src.dojos.resident.contrastive.positive_source import PositiveLayout
from src.dojos.loss.teacher_kl import teacher_kl, uniform_kl_baseline
from src.dojos.resident.dojo_loss import DojoLoss
from src.dojos.resident.planned_dojo import TaskT


class PairMasks(NamedTuple):
    """The InfoNCE task data, on the device.

    positives: float32 [n, n], 0 for no positive, else the pair's weight.
    ignored: bool [n, n], pairs neither positive nor negative.
    """

    positives: Tensor
    ignored: Tensor


class KlTask(NamedTuple):
    """The teacher-KL task data, on the device.

    targets: float32 [n, D], each row's teacher vector (zeros on padding).
    compared: bool [n, n], each row's comparison set.
    """

    targets: Tensor
    compared: Tensor


class LaidOutRows(NamedTuple):
    """What the style hands an objective for one order.

    rows: int64 [n], the order's card rows (padding included).
    present: bool [n], False for padding rows.
    masks: the layout's PairMasks (weights applied).
    targets: float32 [n, D] (zeros on padding) when the draw carried
        teacher vectors, else None.
    """

    rows: Tensor
    present: Tensor
    masks: PairMasks
    targets: Tensor | None


class PairObjective(Protocol[TaskT]):
    """Strategy: an order's task data and its loss."""

    @property
    def needs_targets(self) -> bool:
        """True when its draws must carry teacher vectors. Inputs: none.
        Output: bool. Side effects: none. Exceptions: none.

        Example:
            >>> TeacherKlObjective().needs_targets
            True
        """
        ...

    def lesson_plan(
        self, per_group: int, positives: PositiveLayout, targets: HostTargets
    ) -> LessonPlan:
        """The single card style's lesson half under this objective.

        Inputs: per_group (k), positives (the source's layout), targets
            (the source's host vectors: teacher-KL's answers).
        Output: LessonPlan. Side effects: none.
        Exceptions: ValueError when needs_targets and the source has none.

        Example:
            >>> InfoNceObjective().lesson_plan(2, PositiveLayout.CLIQUE, source)
            SingleCardLessons(grader='InfoNceObjective', per_group=2, ...)
        """
        ...

    def task_of(self, laid: LaidOutRows) -> TaskT:
        """The order's task data.

        Inputs: laid (targets set when needs_targets).
        Output: TaskT. Side effects: device work only.
        Exceptions: ValueError when needs_targets and laid has none (a
            source and objective that do not belong together).

        Example:
            >>> InfoNceObjective().task_of(laid) is laid.masks
            True
        """
        ...

    def loss(self, embeddings: Tensor, task: TaskT, temperature: float) -> DojoLoss:
        """The loss and its baseline.

        Inputs: embeddings (float [n, D]), task (task_of's), temperature.
        Output: DojoLoss. Side effects: none beyond autograd.
        Exceptions: none.

        Example:
            >>> objective.loss(embeddings, task, 0.07).value.shape
            torch.Size([])
        """
        ...


class InfoNceObjective:
    """Satisfies PairObjective[PairMasks]."""

    @property
    def needs_targets(self) -> bool:
        """See PairObjective: False.

        Example:
            >>> InfoNceObjective().needs_targets
            False
        """
        return False

    def lesson_plan(
        self, per_group: int, positives: PositiveLayout, targets: HostTargets
    ) -> SingleCardLessons:
        """See PairObjective: read weights as answers (targets unused)."""
        return SingleCardLessons(type(self).__name__, per_group, positives)

    def task_of(self, laid: LaidOutRows) -> PairMasks:
        """See PairObjective: the layout's masks.

        Example:
            >>> InfoNceObjective().task_of(laid) is laid.masks
            True
        """
        return laid.masks

    def loss(self, embeddings: Tensor, task: PairMasks, temperature: float) -> DojoLoss:
        """See PairObjective: info_nce and constant_logit_baseline.

        Example:
            >>> InfoNceObjective().loss(embeddings, masks, 0.07).baseline
            tensor(6.93, device='cuda:0')
        """
        return DojoLoss(
            info_nce(embeddings, task.positives, task.ignored, temperature),
            constant_logit_baseline(task.positives, task.ignored),
        )


class TeacherKlObjective:
    """Satisfies PairObjective[KlTask]."""

    @property
    def needs_targets(self) -> bool:
        """See PairObjective: True.

        Example:
            >>> TeacherKlObjective().needs_targets
            True
        """
        return True

    def lesson_plan(
        self, per_group: int, positives: PositiveLayout, targets: HostTargets
    ) -> TeacherKlLessons:
        """See PairObjective: teacher vectors as answers (refused when
        the source has none; the positives layout is not read: its
        comparison set is every other card in scope)."""
        return TeacherKlLessons(type(self).__name__, per_group, targets)

    def task_of(self, laid: LaidOutRows) -> KlTask:
        """See PairObjective: the draw's targets, and each present row
        compared with every other present row of another card.

        Example:
            >>> TeacherKlObjective().task_of(laid).compared.shape
            torch.Size([1024, 1024])
        """
        if laid.targets is None:
            raise ValueError("teacher-KL needs draws carrying teacher targets")
        present = laid.present.unsqueeze(1) & laid.present.unsqueeze(0)
        other_card = laid.rows.unsqueeze(1) != laid.rows.unsqueeze(0)
        return KlTask(laid.targets, present & other_card)

    def loss(self, embeddings: Tensor, task: KlTask, temperature: float) -> DojoLoss:
        """See PairObjective: teacher_kl and uniform_kl_baseline.

        Example:
            >>> TeacherKlObjective().loss(embeddings, task, 0.07).baseline
            tensor(0.42, device='cuda:0')
        """
        return DojoLoss(
            teacher_kl(embeddings, task.targets, task.compared, temperature),
            uniform_kl_baseline(task.targets, task.compared, temperature),
        )
