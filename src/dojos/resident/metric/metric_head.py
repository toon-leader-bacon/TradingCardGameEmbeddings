"""MetricHead: a metric dojo's head, its shape's reduction and its
readout as one module, trained, moved and reset together (a learned
pooler is part of the head)."""

from typing import Generic

from torch import Tensor, nn

from src.dojos.resident.metric.metric_reductions import InputsT, Reduction
from src.dojos.resident.metric.metric_task import LabelTensors, MetricTask
from src.dojos.resident.metric.readouts import Readout
from src.dojos.resident.dojo_loss import DojoLoss


class MetricHead(nn.Module, Generic[InputsT]):
    """reduction + readout over the same InputsT."""

    def __init__(
        self, reduction: Reduction[InputsT], readout: Readout[InputsT]
    ) -> None:
        """Inputs: reduction, readout. Output: none. Side effects: none.
        Exceptions: none.

        Example:
            >>> head = MetricHead(PooledReduction(768, PoolingKind.MEAN), readout)
        """
        super().__init__()
        self.reduction = reduction
        self.readout = readout

    def loss(
        self, embeddings: Tensor, task: MetricTask, labels: LabelTensors
    ) -> DojoLoss:
        """The order's loss: reduce, then read out.

        Inputs: embeddings (float [order size, D]), task, labels (in the
            task's example order).
        Output: DojoLoss. Side effects: none. Exceptions: none.

        Example:
            >>> head.loss(embeddings, task, labels).baseline.item() >= 0
            True
        """
        return self.readout.loss(self.reduction.reduced(embeddings, task), labels)

    def reset_parameters(self) -> None:
        """Reinitialize every parameter in place (the same Parameter
        objects): each submodule's own reset_parameters (nn.Linear's, the
        pools' placeholders and queries, a skip vector).

        Inputs: none. Output: none. Side effects: overwrites the weights.
        Exceptions: none.

        Example:
            >>> head.reset_parameters()
        """
        for module in self.modules():
            reset = getattr(module, "reset_parameters", None)
            if module is not self and callable(reset):
                reset()

    def parameter_count(self) -> int:
        """Its parameters' element count. Inputs: none. Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> head.parameter_count()
            197377
        """
        return sum(parameter.numel() for parameter in self.parameters())
