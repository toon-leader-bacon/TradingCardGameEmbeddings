import pytest

from src.training.common.learning_rate_schedule import LearningRateSchedule
from src.training.object_training.loss_weighting import LossWeighting
from src.training.object_training.plan import FaultPolicy, HardwareLimits, Temperature
from tests.training.fakes import make_phase, make_plan, saturation_spec


def test_temperature_rejects_negative_alpha() -> None:
    with pytest.raises(ValueError):
        Temperature(alpha=-1)


@pytest.mark.parametrize("fraction", [-0.1, 1.1])
def test_saturation_spec_rejects_fraction_outside_unit_interval(
    fraction: float,
) -> None:
    with pytest.raises(ValueError):
        saturation_spec(target_saturated_fraction=fraction)


def test_saturation_spec_rejects_zero_patience() -> None:
    with pytest.raises(ValueError):
        saturation_spec(patience_rounds=0)


@pytest.mark.parametrize("field", ["steps_per_round", "max_rounds"])
def test_phase_rejects_non_positive_counts(field: str) -> None:
    with pytest.raises(ValueError):
        make_phase(("a",), **{field: 0})


def test_phase_needs_a_dojo() -> None:
    with pytest.raises(ValueError):
        make_phase(())


def test_plan_needs_a_phase() -> None:
    with pytest.raises(ValueError):
        make_plan(())


def test_plan_rejects_a_held_out_dojo_in_a_diet() -> None:
    with pytest.raises(ValueError):
        make_plan((make_phase(("a", "b")),), held_out_dojos=frozenset({"b"}))


def test_limits_and_fault_policy_reject_non_positive_values() -> None:
    with pytest.raises(ValueError):
        HardwareLimits(max_batch_cost=0)
    with pytest.raises(ValueError):
        HardwareLimits(max_batch_cost=1, precision="fp8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prefetch_depth"):
        HardwareLimits(max_batch_cost=1, prefetch_depth=-1)
    with pytest.raises(ValueError, match="torch_cpu_threads"):
        HardwareLimits(max_batch_cost=1, torch_cpu_threads=0)
    with pytest.raises(ValueError):
        FaultPolicy(max_consecutive_dojo_failures=0)


def test_phase_rejects_bad_learning_rates_and_grad_norm() -> None:
    bad = ({"encoder_lr": -1.0}, {"head_lr": float("nan")}, {"max_grad_norm": 0.0})
    for overrides in bad:
        with pytest.raises(ValueError):
            make_phase(("a",), **overrides)


def test_phase_rejects_duplicate_dojos_and_unsafe_names() -> None:
    with pytest.raises(ValueError):
        make_phase(("a", "a"))
    with pytest.raises(ValueError):
        make_phase(("a",), name="bad name/1")


def test_plan_rejects_duplicate_phase_names_and_no_eval_examples() -> None:
    with pytest.raises(ValueError):
        make_plan((make_phase(("a",)), make_phase(("a",))))
    with pytest.raises(ValueError):
        make_plan((make_phase(("a",)),), eval_examples_per_dojo=0)


def test_plan_rejects_phase_names_differing_only_by_case() -> None:
    with pytest.raises(ValueError):
        make_plan((make_phase(("a",), name="A"), make_phase(("a",), name="a")))


class TestLossWeighting:
    def test_defaults_to_the_raw_loss(self) -> None:
        assert make_plan((make_phase(("a",)),)).loss_weighting is None

    def test_accepts_weights_for_dojos_in_a_diet(self) -> None:
        weighting = LossWeighting({"a": 2.0})
        plan = make_plan((make_phase(("a",)),), loss_weighting=weighting)
        assert plan.loss_weighting is weighting

    def test_rejects_a_weight_for_a_dojo_in_no_phase(self) -> None:
        with pytest.raises(ValueError, match="loss_weights names"):
            make_plan(
                (make_phase(("a",)),), loss_weighting=LossWeighting({"typo": 2.0})
            )


@pytest.mark.parametrize("warmup_steps", [12, 50])
def test_a_warmup_as_long_as_the_phase_is_refused(warmup_steps: int) -> None:
    with pytest.raises(ValueError, match="warmup_steps"):
        make_phase(
            ("a",),
            steps_per_round=4,
            max_rounds=3,
            lr_schedule=LearningRateSchedule(warmup_steps=warmup_steps),
        )
