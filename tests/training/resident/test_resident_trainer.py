"""Tests for ResidentTrainer over real small parts and fake dojos: a run
trains, scores, checkpoints and notifies; sweeps run on schedule and
alone choose the best (by the diet loss or a round scalar); a rotating
policy changes windows mid-round and dojos waiting outside it stay idle;
failing dojos are quarantined; heads reset by policy after the round is
saved; bad parts are refused."""

import dataclasses
import logging
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from src.dojos.resident.head_reset_policy import (
    HeadResetPolicy,
    NeverReset,
    ResetEveryRounds,
    ResetOnSaturation,
)
from src.dojos.resident.stage_tier import DojoPart, StageTier
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.evaluation.device_scoring.game_scores import SelectionScalar
from src.schema.holdout import HoldoutSpec
from src.training.learning_rate_schedule import LearningRateSchedule
from src.training.plan import FaultPolicy, Phase, SaturationSpec, TrainingPlan
from src.training.recording.reports import CheckpointRecord, DojoStatus, RoundReport
from src.training.recording.run_listener import RunListener
from src.training.resident.checkpoint_selection import ScalarSelection
from src.training.resident.head_optimizers import HeadOptimizers
from src.training.resident.resident_records import ResidentRoundRecord
from src.training.resident.resident_trainer import (
    ResidentTrainer,
    TrainerParts,
    TrainerSettings,
)
from src.training.resident.round_scoring import RoundScoring
from src.training.resident.stage_manager import StageManager
from src.training.resident.stage_units import DojoUnit
from src.training.resident.stage_windows import TrainingWindow
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingPolicySpec,
    SweepSpec,
)
from tests.training.resident.resident_fakes import (
    HOLDOUT,
    FakeDojo,
    chunked_model,
    planning_of,
    phase,
    run_tables,
    typed,
)

from src.training.resident.trainer_state import LatestState, TrainerState  # noqa: E402

SETTINGS = TrainerSettings(log_every=2, sweep=SweepSpec())

# B, cards per step
BUDGET = 4
# Each dojo's fixed VALIDATION subset (eval_examples_per_dojo)
SUBSET = 4


class _Checkpointer:
    """Records saves: (kind, phase, round, head resets of every dojo at save time)."""

    def __init__(self, dojos: Mapping[str, FakeDojo]) -> None:
        self._dojos = dojos
        self.saves: list[tuple[str, str, int, dict[str, int]]] = []
        self.trainer_states: list[TrainerState] = []

    def _record(self, kind: str, report: RoundReport) -> CheckpointRecord:
        resets = {name: dojo.resets for name, dojo in self._dojos.items()}
        self.saves.append((kind, report.phase, report.round_index, resets))
        path = Path(f"{kind}{report.round_index}")
        return CheckpointRecord(path, path / "encoder.pt", report)

    def save(
        self,
        model: ChunkedCardModel,
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
    ) -> CheckpointRecord:
        return self._record("best", report)

    def save_latest(
        self,
        model: ChunkedCardModel,
        head_state: Mapping[str, Any],
        optimizer: torch.optim.Optimizer | None,
        plan: TrainingPlan,
        report: RoundReport,
        trainer: TrainerState,
    ) -> CheckpointRecord:
        self.trainer_states.append(trainer)
        return self._record("latest", report)

    def load_latest(self) -> LatestState | None:
        return None

    def adopt_best(self, phase: str, record: CheckpointRecord) -> None:
        pass


class _Listener:
    def __init__(self) -> None:
        self.reports: list[RoundReport] = []
        self.checkpoints: list[CheckpointRecord] = []
        self.records: list[ResidentRoundRecord] = []

    def on_round_end(self, report: RoundReport) -> None:
        self.reports.append(report)

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        self.checkpoints.append(record)

    def on_resident_round(self, record: ResidentRoundRecord) -> None:
        self.records.append(record)


class _Run:
    """A trainer over fake dojos named in dojos; the plan's phases given."""

    def __init__(
        self,
        tmp_path: Path,
        phases: tuple[Phase, ...],
        dojos: dict[str, FakeDojo] | None = None,
        resets: dict[str, HeadResetPolicy] | None = None,
        held_out: frozenset[str] = frozenset(),
        faults: FaultPolicy = FaultPolicy(),
        staging: StagingPolicySpec = FixedWindowSpec(),
        sweep: SweepSpec = SweepSpec(),
        one_dojo_at_a_time: bool = False,
    ) -> None:
        tables = run_tables(tmp_path)
        self.model = chunked_model(tables)
        width = self.model.output_dim
        self.dojos = dojos if dojos is not None else {"a": FakeDojo("a", width)}
        heads = HeadOptimizers()
        for name, dojo in self.dojos.items():
            heads.register(name, dojo.head())
        policies = {name: NeverReset() for name in self.dojos}
        policies.update(resets or {})
        stage = StageManager(10**9, 0, typed(self.dojos), heads, {}, staging, SUBSET)
        if one_dojo_at_a_time:
            # Room for the largest dojo's training units, never two dojos'
            budget = max(
                stage.planned_bytes(TrainingWindow(frozenset({name}), held_out))
                for name in self.dojos
                if name not in held_out
            )
            stage = StageManager(
                budget, 0, typed(self.dojos), heads, {}, staging, SUBSET
            )
        self.settings = SETTINGS._replace(sweep=sweep)
        self.parts = TrainerParts(
            model=self.model,
            dojos=typed(self.dojos),
            planning=planning_of(tmp_path, tables, typed(self.dojos), BUDGET),
            stage=stage,
            heads=heads,
            head_resets=policies,
        )
        self.plan = TrainingPlan(
            phases=phases,
            holdout=HOLDOUT,
            held_out_dojos=held_out,
            eval_examples_per_dojo=SUBSET,
            seed=0,
            faults=faults,
        )
        self.checkpointer = _Checkpointer(self.dojos)
        self.listener = _Listener()

    def trainer(self) -> ResidentTrainer:
        listeners: list[RunListener] = [self.listener]
        return ResidentTrainer(
            self.plan, self.parts, self.settings, self.checkpointer, listeners
        )

    def save_kinds(self) -> list[tuple[str, int]]:
        """Each save's kind and round."""
        return [
            (kind, round_index) for kind, _, round_index, _ in self.checkpointer.saves
        ]


class TestRun:
    def test_a_round_trains_scores_saves_and_notifies(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a"),))
        before = [p.detach().clone() for p in run.model.parameters()]

        result = run.trainer().run()

        assert result.stopped_early_reason is None
        assert result.final_report is not None
        assert set(result.final_report.per_dojo_validation_loss) == {"a"}
        assert result.final_report.step == 3
        assert result.best_checkpoint is not None
        assert [kind for kind, *_ in run.checkpointer.saves] == ["best", "latest"]
        assert len(run.listener.reports) == 1
        assert run.listener.checkpoints == [result.best_checkpoint]
        record = run.listener.records[0]
        assert record.windows == (TrainingWindow(frozenset({"a"}), frozenset()),)
        # The default sweeps every round; the best is stored under its report
        assert record.sweep is not None
        assert result.best_checkpoint.report == record.sweep
        after = list(run.model.parameters())
        assert any(not torch.equal(b, a) for b, a in zip(before, after))

    def test_a_held_out_dojo_is_scored_never_trained(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4), "held": FakeDojo("held", 4)}
        run = _Run(tmp_path, (phase("a"),), dojos, held_out=frozenset({"held"}))
        head = dojos["held"].head()
        assert head is not None
        before = [p.detach().clone() for p in head.parameters()]

        result = run.trainer().run()

        assert result.final_report is not None
        assert "held" in result.final_report.per_dojo_validation_loss
        assert all(torch.equal(b, a) for b, a in zip(before, head.parameters()))

    def test_a_frozen_phase_leaves_the_encoder_alone(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a", encoder_trainable=False),))
        before = [p.detach().clone() for p in run.model.parameters()]

        run.trainer().run()

        assert all(torch.equal(b, a) for b, a in zip(before, run.model.parameters()))

    def test_a_dojo_that_always_fails_is_quarantined(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4), "bad": FakeDojo("bad", 4, raising=True)}
        faults = FaultPolicy(
            max_consecutive_dojo_failures=1,
            max_consecutive_failures=100,
            max_total_dojo_failures=100,
        )
        steps = phase("a", "bad", steps_per_round=8, max_rounds=2)
        run = _Run(tmp_path, (steps,), dojos, faults=faults)

        result = run.trainer().run()

        assert result.stopped_early_reason is None
        assert run.listener.reports[0].quarantined == frozenset({"bad"})

    def test_every_dojo_failing_gives_up_without_saving(self, tmp_path: Path) -> None:
        dojos = {"bad": FakeDojo("bad", 4, non_finite=True)}
        faults = FaultPolicy(
            max_consecutive_dojo_failures=100,
            max_consecutive_failures=2,
            max_total_dojo_failures=100,
        )
        run = _Run(tmp_path, (phase("bad"),), dojos, faults=faults)

        result = run.trainer().run()

        assert result.stopped_early_reason is not None
        assert "too many failures" in result.stopped_early_reason
        assert run.checkpointer.saves == []

    def test_heads_reset_after_the_round_is_saved(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4)}
        run = _Run(
            tmp_path,
            (phase("a", max_rounds=2),),
            dojos,
            resets={"a": ResetEveryRounds(1)},
        )

        run.trainer().run()

        assert dojos["a"].resets == 2
        # A best holds the heads its round scored; latest/ is saved after
        # the round's resets (a resume starts the next round as it would)
        for kind, _, round_index, resets in run.checkpointer.saves:
            expected = round_index if kind == "best" else round_index + 1
            assert resets["a"] == expected, (kind, round_index)
        assert any(kind == "best" for kind, *_ in run.checkpointer.saves)

    def test_learning_rates_follow_the_schedule_per_step(self, tmp_path: Path) -> None:
        schedule = LearningRateSchedule(warmup_steps=4)
        steps = phase("a", steps_per_round=3, max_rounds=2, lr_schedule=schedule)
        run = _Run(tmp_path, (steps,))
        trainer = run.trainer()
        state = trainer._opened_phase(steps, 0)

        trainer._train_round(state)

        # The third step (attempt 2) set the rates last
        multiplier = schedule.multiplier(2, steps.max_steps)
        head = run.parts.heads.optimizer_of("a")
        assert head is not None and state.encoder is not None
        assert head.param_groups[0]["lr"] == pytest.approx(steps.head_lr * multiplier)
        encoder_lr = state.encoder.param_groups[0]["lr"]
        assert encoder_lr == pytest.approx(steps.encoder_lr * multiplier)
        assert multiplier < 1.0

    def test_an_on_saturation_head_resets_once_when_it_saturates(
        self, tmp_path: Path
    ) -> None:
        dojos = {"a": FakeDojo("a", 4)}
        run = _Run(tmp_path, (phase("a"),), dojos, resets={"a": ResetOnSaturation()})
        trainer = run.trainer()
        state = trainer._opened_phase(run.plan.phases[0], 0)

        for round_index, status in enumerate(
            [DojoStatus.ACTIVE, DojoStatus.SATURATED, DojoStatus.SATURATED]
        ):
            report = RoundReport(
                "p", round_index, 0, 0.0, {}, {"a": status}, frozenset()
            )
            trainer._reset_heads(state, report, round_index)

        assert dojos["a"].resets == 1


# Never improving, never reactivating: a dojo saturates after its second loss
_STALLING = SaturationSpec(10.0, 1, 100.0, 1.0)


class TestSweeps:
    def test_sweeps_every_k_rounds_and_after_the_last(self, tmp_path: Path) -> None:
        patient = SaturationSpec(0.0, 100, 1.0, 1.0)
        steps = phase("a", max_rounds=5, saturation=patient)
        run = _Run(tmp_path, (steps,), sweep=SweepSpec(every_rounds=2))

        run.trainer().run()

        swept = [r.round_index for r in run.listener.records if r.sweep is not None]
        assert swept == [1, 3, 4]

    def test_the_best_is_judged_on_sweeps_only(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a", max_rounds=2),), sweep=SweepSpec(2))

        result = run.trainer().run()

        assert run.save_kinds() == [("latest", 0), ("best", 1), ("latest", 1)]
        assert result.best_checkpoint is not None
        assert result.best_checkpoint.report == run.listener.records[1].sweep

    def test_a_phase_ending_on_saturation_is_swept(self, tmp_path: Path) -> None:
        steps = phase("a", max_rounds=10, saturation=_STALLING)
        run = _Run(tmp_path, (steps,), sweep=SweepSpec(every_rounds=5))

        run.trainer().run()

        assert [r.sweep is not None for r in run.listener.records] == [False, True]

    @pytest.mark.parametrize(
        "cap, sweep_passes",
        [
            # The whole table (12) in two ranges: the subset (4), the rest
            (None, [4, 8]),
            # Both caps cover the same 4 examples: one range serves both
            (4, [4]),
        ],
    )
    def test_an_idle_dojo_is_scored_on_its_subset_too(
        self, tmp_path: Path, cap: int | None, sweep_passes: list[int]
    ) -> None:
        dojos = {"a": FakeDojo("a", 4), "b": FakeDojo("b", 4)}
        run = _Run(
            tmp_path,
            (phase("a", "b"),),
            dojos,
            staging=ExhaustionRotationSpec(passes=100.0),
            sweep=SweepSpec(1, cap),
            one_dojo_at_a_time=True,
        )

        run.trainer().run()

        # a: resident validation's subset, then the sweep's ranges; b, idle,
        # the sweep's ranges only (its subset loss is the first range's)
        assert [n for _, n in dojos["a"].scorings] == [4, *sweep_passes]
        assert [n for _, n in dojos["b"].scorings] == sweep_passes


_RANK = "mean.effective_rank"
_BY_RANK = ScalarSelection(SelectionScalar(None, "effective_rank"))


class _Scripted:
    """A round scorer giving _RANK from a script, one value per call (None:
    the scalar left out)."""

    def __init__(self, values: list[float | None]) -> None:
        self._values = list(values)
        self.calls = 0

    @property
    def scalar_names(self) -> frozenset[str]:
        return frozenset({_RANK})

    @property
    def device_bytes(self) -> int:
        return 0

    def working_bytes(self, width: int) -> int:
        return 0

    def scalars(self, model: ChunkedCardModel) -> Mapping[str, float]:
        value = self._values[self.calls]
        self.calls += 1
        return {} if value is None else {_RANK: value}


def _scored(run: _Run, scorer: _Scripted) -> None:
    """run's parts with scorer and selection by _RANK."""
    run.parts = dataclasses.replace(
        run.parts, scoring=RoundScoring([scorer]), selection=_BY_RANK
    )


class TestRoundScoring:
    def test_a_round_scalar_chooses_the_best(self, tmp_path: Path) -> None:
        patient = SaturationSpec(0.0, 100, 1.0, 1.0)
        run = _Run(tmp_path, (phase("a", max_rounds=3, saturation=patient),))
        _scored(run, _Scripted([0.5, 0.9, 0.7]))

        result = run.trainer().run()

        assert [kind for kind, _ in run.save_kinds()].count("best") == 2
        assert result.best_checkpoint is not None
        assert result.best_checkpoint.report.round_index == 1
        assert [r.scores for r in run.listener.records] == [
            {_RANK: 0.5},
            {_RANK: 0.9},
            {_RANK: 0.7},
        ]

    def test_unswept_rounds_are_not_scored(self, tmp_path: Path) -> None:
        scorer = _Scripted([0.5])
        run = _Run(tmp_path, (phase("a", max_rounds=2),), sweep=SweepSpec(2))
        _scored(run, scorer)

        run.trainer().run()

        assert scorer.calls == 1
        assert [dict(r.scores) for r in run.listener.records] == [{}, {_RANK: 0.5}]

    def test_a_phase_without_the_scalar_saves_no_best(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run(tmp_path, (phase("a", max_rounds=1),))
        _scored(run, _Scripted([None]))

        with caplog.at_level(logging.WARNING):
            result = run.trainer().run()

        assert result.best_checkpoint is None
        assert "saved no best" in caplog.text

    def test_a_log_window_reports_each_dojos_slot_use(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run(tmp_path, (phase("a", max_rounds=1),))

        with caplog.at_level(logging.INFO):
            run.trainer().run()

        assert "of P laid out" in caplog.text
        assert "expansions refused" in caplog.text

    def test_a_selection_no_scorer_gives_is_refused(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a"),))
        run.parts = dataclasses.replace(run.parts, selection=_BY_RANK)
        with pytest.raises(ValueError, match="round scorers"):
            run.trainer()


class TestRotation:
    def test_an_exhausted_dojo_hands_over_mid_round(self, tmp_path: Path) -> None:
        # 12 TRAIN examples and 4 per step: a dojo is exhausted after 3 steps
        dojos = {"a": FakeDojo("a", 4), "b": FakeDojo("b", 4)}
        steps = phase("a", "b", steps_per_round=8)
        run = _Run(
            tmp_path,
            (steps,),
            dojos,
            staging=ExhaustionRotationSpec(),
            one_dojo_at_a_time=True,
        )

        result = run.trainer().run()

        record = run.listener.records[0]
        assert [sorted(w.trained) for w in record.windows] == [["a"], ["b"], ["a"]]
        assert result.final_report is not None
        # Resident validation scores the window at round end; the sweep, both
        assert set(result.final_report.per_dojo_validation_loss) == {"a"}
        assert record.sweep is not None
        assert set(record.sweep.per_dojo_validation_loss) == {"a", "b"}
        # The sweep went through b's scoring parts, then back to a's window
        assert record.tiers[DojoUnit("a", DojoPart.TRAIN_TABLES)] is StageTier.DEVICE
        assert record.tiers[DojoUnit("b", DojoPart.TRAIN_TABLES)] is StageTier.PINNED

    def test_a_waiting_dojo_is_idle_until_it_trains(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4), "b": FakeDojo("b", 4)}
        steps = phase("a", "b", max_rounds=3, saturation=_STALLING)
        run = _Run(
            tmp_path,
            (steps,),
            dojos,
            staging=ExhaustionRotationSpec(passes=100.0),
            one_dojo_at_a_time=True,
        )

        run.trainer().run()

        reports, records = run.listener.reports, run.listener.records
        # a saturates after its second loss; b, idle meanwhile, does not
        assert reports[1].statuses == {
            "a": DojoStatus.SATURATED,
            "b": DojoStatus.ACTIVE,
        }
        # The saturated a leaves the candidates, so b trains next
        assert records[2].windows == (TrainingWindow(frozenset({"b"}), frozenset()),)
        assert reports[2].statuses["b"] is DojoStatus.ACTIVE


class TestRefuses:
    def test_head_resets_for_other_dojos(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a"),))
        parts = dataclasses.replace(run.parts, head_resets={"b": NeverReset()})
        with pytest.raises(ValueError, match="head_resets"):
            ResidentTrainer(run.plan, parts, SETTINGS, None, [])

    def _trainer(self, run: _Run) -> None:
        run.trainer()

    def test_a_dojo_built_under_another_holdout(self, tmp_path: Path) -> None:
        other = HoldoutSpec(4, (8, 1, 1), frozenset())
        run = _Run(tmp_path, (phase("a"),), {"a": FakeDojo("a", 4, holdout=other)})
        with pytest.raises(ValueError, match="holdout"):
            self._trainer(run)

    def test_a_phase_naming_no_dojo(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a", "ghost"),))
        with pytest.raises(ValueError, match="ghost"):
            self._trainer(run)

    def test_a_head_reset_on_a_headless_dojo(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4, headless=True)}
        run = _Run(tmp_path, (phase("a"),), dojos, resets={"a": ResetEveryRounds(1)})
        with pytest.raises(ValueError, match="no head"):
            self._trainer(run)

    def test_a_frozen_phase_with_a_headless_dojo(self, tmp_path: Path) -> None:
        dojos = {"a": FakeDojo("a", 4, headless=True)}
        run = _Run(tmp_path, (phase("a", encoder_trainable=False),), dojos)
        with pytest.raises(ValueError, match="train nothing"):
            self._trainer(run)

    def test_settings_out_of_range(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, (phase("a"),))
        with pytest.raises(ValueError, match="log_every"):
            ResidentTrainer(
                run.plan, run.parts, TrainerSettings(0, SweepSpec()), None, []
            )
