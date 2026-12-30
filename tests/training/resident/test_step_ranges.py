"""step_ranges: labels read back from their trace names (a bank's shape
name may hold the separator), one level of nesting, and ranges that
exist only while a profiler records."""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from src.training.resident.step_ranges import (
    ROOT_LABEL,
    RangeLabel,
    StepRange,
    bank_range,
    range_label_of,
    step_range,
)

BANK = "MaskReadout|PooledReduction|pool.empty:768|x/y=1|"


@pytest.mark.parametrize(
    "label",
    [RangeLabel(part) for part in StepRange] + [RangeLabel(StepRange.GRADE, BANK)],
)
def test_a_label_reads_back_from_its_text(label: RangeLabel) -> None:
    assert range_label_of(label.text) == label


def test_a_bank_nests_under_grade_and_a_part_under_the_step() -> None:
    bank = RangeLabel(StepRange.GRADE, BANK)
    assert bank.text == f"step/grade/{BANK}"
    assert bank.parent == RangeLabel(StepRange.GRADE)
    assert RangeLabel(StepRange.BACKWARD).parent == ROOT_LABEL
    assert ROOT_LABEL.parent is None


@pytest.mark.parametrize(
    "name",
    [
        "step",
        "ProfilerStep#3",
        "aten::mm",
        "step/unknown",
        "step/loss/x",
        "step/grade/",
    ],
)
def test_other_names_are_no_label(name: str) -> None:
    assert range_label_of(name) is None


@pytest.mark.parametrize("part", [None, StepRange.LOSS])
def test_a_bank_outside_grade_is_refused(part: StepRange | None) -> None:
    with pytest.raises(ValueError, match="bank range"):
        RangeLabel(part, BANK)


def test_ranges_are_null_without_a_profiler() -> None:
    assert step_range(StepRange.LOSS) is step_range(StepRange.CLIP)
    assert bank_range(BANK) is step_range(StepRange.LOSS)


def test_ranges_are_recorded_under_a_profiler() -> None:
    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        with step_range(StepRange.LOSS):
            torch.ones(2).sum()
        with bank_range(BANK):
            torch.ones(2).sum()
    names = {event.name for event in profiler.events()}
    assert {"step/loss", f"step/grade/{BANK}"} <= names
