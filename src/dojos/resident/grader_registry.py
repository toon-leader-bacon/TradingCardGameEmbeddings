"""grader_of: a head shape's grader, from its grader and reduction class
names (the one place they are matched; plans/step_program.md, the
contract manifest's HeadBanks). The contrastive objectives join with
build step 3's second slice.
"""

from typing import Callable

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.graders import Grader
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.metric_graders import (
    ClassLoss,
    DistributionLoss,
    FirstUnit,
    InputRead,
    JoinedPair,
    LessonLoss,
    MaskedVectorLoss,
    MetricGrader,
    MultiLabelLoss,
    OptionChoiceGrader,
    RegressionLoss,
)
from src.dojos.resident.metric.metric_reductions import (
    CardReduction,
    OptionsReduction,
    PairReduction,
    PooledReduction,
)
from src.dojos.resident.metric.readouts import (
    ClassReadout,
    DistributionReadout,
    MaskedVectorReadout,
    MultiLabelReadout,
    OptionChoiceReadout,
    RegressionReadout,
)

# Each example reduction's input read, by class name
_INPUT_READS: dict[str, InputRead] = {
    CardReduction.__name__: FirstUnit(),
    PooledReduction.__name__: FirstUnit(),
    PairReduction.__name__: JoinedPair(),
}

# Each example readout's lesson loss, by class name, from the shape
_LESSON_LOSSES: dict[str, Callable[[HeadShape], LessonLoss]] = {
    RegressionReadout.__name__: lambda shape: RegressionLoss(_is_huber(shape)),
    ClassReadout.__name__: lambda shape: ClassLoss(),
    DistributionReadout.__name__: lambda shape: DistributionLoss(),
    MultiLabelReadout.__name__: lambda shape: MultiLabelLoss(),
    MaskedVectorReadout.__name__: lambda shape: MaskedVectorLoss(),
}


class UnknownGrader(KeyError):
    """A head shape whose grader or reduction no grader handles."""


def grader_of(shape: HeadShape) -> Grader:
    """shape's grader.

    Inputs: shape. Output: Grader. Side effects: none.
    Exceptions: UnknownGrader naming the grader and reduction.

    Example:
        >>> grader_of(dojo.head_shape())
        <MetricGrader ...>
    """
    # Option choice: its own grader (context and skip read off the bank)
    if shape.grader == OptionChoiceReadout.__name__:
        if shape.reduction != OptionsReduction.__name__:
            raise UnknownGrader(f"option choice over {shape.reduction} ({shape.name})")
        return OptionChoiceGrader()

    # Metric readouts: the input read by reduction, the loss by readout
    read = _INPUT_READS.get(shape.reduction)
    loss = _LESSON_LOSSES.get(shape.grader)
    if read is None or loss is None:
        raise UnknownGrader(
            f"no grader for {shape.grader} over {shape.reduction} ({shape.name})"
        )
    return MetricGrader(read, loss(shape))


def _is_huber(shape: HeadShape) -> bool:
    """A regression shape's loss setting, strictly (RegressionReadout's
    settings: RegressionLossKind's values).

    Private helper - single consumer is _LESSON_LOSSES.
    Inputs: shape. Output: bool. Side effects: none.
    Exceptions: UnknownGrader for a missing or unknown loss.
    """
    setting = dict(shape.settings).get("loss", "")
    try:
        kind = RegressionLossKind(setting)
    except ValueError as error:
        raise UnknownGrader(f"a regression loss {setting!r} ({shape.name})") from error
    return kind is RegressionLossKind.HUBER
