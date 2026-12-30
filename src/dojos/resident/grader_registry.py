"""grader_of: a head shape's grader, from its grader and reduction class
names (the one place they are matched; plans/archive/step_program.md, the
contract manifest's HeadBanks): the metric readouts' and the
contrastive objectives'.
"""

from typing import Callable

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.contrastive.contrastive_graders import (
    CardPairs,
    InfoNceGrader,
    MissingCardPairs,
    OddOneOutGrader,
    PartPairs,
    TeacherKlGrader,
)
from src.dojos.resident.contrastive.contrastive_lessons import (
    INFO_NCE_GRADER,
    SINGLE_CARD_REDUCTION,
)
from src.dojos.resident.contrastive.group_layouts import (
    CardInContextsLayout,
    CrossSliceCardLayout,
    MissingCardLayout,
    SliceMatchLayout,
)
from src.dojos.resident.contrastive.odd_one_out_style import OddOneOutStyle
from src.dojos.resident.contrastive.pair_objectives import TeacherKlObjective
from src.dojos.resident.contrastive.positive_source import PositiveLayout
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
    PADDED_SETTING,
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
    ClassReadout.__name__: lambda shape: ClassLoss(PADDED_SETTING in shape.settings),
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
    # Contrastive objectives: headless, by objective and layout
    contrastive = _contrastive_grader(shape)
    if contrastive is not None:
        return contrastive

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


def _contrastive_grader(shape: HeadShape) -> Grader | None:
    """shape's contrastive grader, None for a shape that is no
    contrastive objective's.

    Private helper - single consumer is grader_of.
    Inputs: shape. Output: Grader or None. Side effects: none.
    Exceptions: UnknownGrader for an InfoNCE shape over an unknown
        layout.
    """
    if shape.grader == OddOneOutStyle.__name__:
        return OddOneOutGrader()
    if shape.grader == TeacherKlObjective.__name__:
        return TeacherKlGrader()
    if shape.grader != INFO_NCE_GRADER:
        return None
    if shape.reduction == SINGLE_CARD_REDUCTION:
        setting = dict(shape.settings).get("positives", "")
        try:
            layout = PositiveLayout(setting)
        except ValueError as error:
            raise UnknownGrader(
                f"a positives layout {setting!r} ({shape.name})"
            ) from error
        return InfoNceGrader(CardPairs(layout))
    if shape.reduction == MissingCardLayout.__name__:
        return InfoNceGrader(MissingCardPairs())
    if shape.reduction == CrossSliceCardLayout.__name__:
        return InfoNceGrader(PartPairs(shape.answer_shape[0] // 2, keyed=False))
    if shape.reduction in (SliceMatchLayout.__name__, CardInContextsLayout.__name__):
        keyed = shape.reduction == SliceMatchLayout.__name__
        return InfoNceGrader(PartPairs(1, keyed=keyed))
    raise UnknownGrader(f"no InfoNCE grader over {shape.reduction} ({shape.name})")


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
