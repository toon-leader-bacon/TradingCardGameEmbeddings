"""Tests for the head reset policies."""

import pytest

from src.dojos.resident.head_reset_policy import (
    NeverReset,
    ResetEveryRounds,
    ResetOnSaturation,
)


class TestHeadResetPolicies:
    def test_never(self) -> None:
        assert not NeverReset().resets_now(0, True)

    def test_every_n_rounds(self) -> None:
        policy = ResetEveryRounds(3)
        assert [policy.resets_now(i, False) for i in range(6)] == [
            False,
            False,
            True,
            False,
            False,
            True,
        ]

    def test_every_needs_a_positive_period(self) -> None:
        with pytest.raises(ValueError, match="every"):
            ResetEveryRounds(0)

    def test_on_saturation_is_the_transition(self) -> None:
        policy = ResetOnSaturation()
        assert policy.resets_now(4, True)
        assert not policy.resets_now(5, False)
