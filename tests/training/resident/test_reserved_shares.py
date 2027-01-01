"""ReservedShares (mixed steps' composer), its settings, and the lesson
budgets fixed from the diet (plans/archive/step_program.md, build step 5a).

Fake feeds record what each draw and serve was allowed; the composer
reads only the builder's limits.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.schema.splits import Split
from src.training.diet.diet_sampler import TemperatureDietSampler
from src.training.plan import Proportional, TrainingPlan, Uniform
from src.training.resident.lesson_budgets import MIN_LESSONS, lesson_budgets_of_shares
from src.training.resident.step_composers import ReservedShares, _part
from src.training.resident.step_orders import DojoOrder, MixOrder
from src.training.resident.step_spec import ShareSettings
from src.utils.step_planning.step_builder import StepLimits
from tests.training.resident.resident_fakes import phase

LIMITS = StepLimits(max_cards=100, max_slots=1000)


@dataclass
class _Builder:
    """The composer reads only limits and room() (lessons left by block)."""

    lessons: dict[str, int] = field(default_factory=lambda: {"card": 64})
    cards: int = 0
    limits: StepLimits = LIMITS

    def room(self) -> Any:
        return SimpleNamespace(cards=self.cards, lessons=self.lessons, quotas={})


BUILDER: Any = _Builder()


@dataclass(frozen=True)
class _Member:
    name: str
    count: int = 100

    def example_count(self, split: Split) -> int:
        return self.count if split is Split.TRAIN else 0


@dataclass
class _Feed:
    """Records each draw's ceiling and each serve; adds what it is allowed."""

    serving: bool = False
    ceilings: list[StepLimits] = field(default_factory=list)
    served: list[tuple[int, int]] = field(default_factory=list)

    def draw(
        self, dojo: str, builder: Any, count: int, seeds: Any, ceiling: Any
    ) -> int:
        self.ceilings.append(ceiling)
        return int(ceiling.max_cards)

    def serves(self, dojo: str) -> bool:
        return self.serving

    def serve_from_step(
        self, dojo: str, builder: Any, limit: int, per_card: int, seeds: Any
    ) -> int:
        self.served.append((limit, per_card))
        return limit


def _composer(
    names: list[str], settings: ShareSettings, serving: frozenset[str] = frozenset()
) -> tuple[ReservedShares, dict[str, Any]]:
    feeds: dict[str, Any] = {name: _Feed(name in serving) for name in names}
    members = {name: _Member(name) for name in names}
    composer = ReservedShares(feeds, members, names, settings)
    composer.open_phase(TemperatureDietSampler(0.0))
    return composer, feeds


class TestCompose:
    def test_the_draws_share_the_step_and_none_passes_its_part(self) -> None:
        settings = ShareSettings(draws_per_step=8, serve_limit=0)
        composer, feeds = _composer(["a", "b", "c"], settings)

        added = composer.compose(
            MixOrder(("a", "b", "c")), BUILDER, np.random.SeedSequence(0)
        )

        ceilings = [c for feed in feeds.values() for c in feed.ceilings]
        assert added == LIMITS.max_cards
        assert sum(c.max_cards for c in ceilings) == LIMITS.max_cards
        assert sum(c.max_slots for c in ceilings) == LIMITS.max_slots
        # A dojo drawn more than once draws once, its parts summed
        assert all(len(feed.ceilings) <= 1 for feed in feeds.values())

    def test_one_draw_is_the_whole_step(self) -> None:
        composer, feeds = _composer(["a"], ShareSettings(draws_per_step=1))
        composer.compose(MixOrder(("a",)), BUILDER, np.random.SeedSequence(0))
        assert feeds["a"].ceilings == [LIMITS]

    def test_only_active_dojos_draw(self) -> None:
        composer, feeds = _composer(["a", "b"], ShareSettings(serve_limit=0))
        composer.compose(MixOrder(("b",)), BUILDER, np.random.SeedSequence(0))
        assert feeds["a"].ceilings == []
        assert feeds["b"].ceilings == [LIMITS]

    def test_serving_dojos_serve_after_the_draws(self) -> None:
        settings = ShareSettings(serve_limit=7, serve_per_card=2)
        composer, feeds = _composer(["a", "b"], settings, frozenset({"b"}))

        added = composer.compose(
            MixOrder(("a", "b")), BUILDER, np.random.SeedSequence(0)
        )

        assert feeds["a"].served == []
        assert feeds["b"].served == [(7, 2)]
        assert added == LIMITS.max_cards + 7

    def test_serve_limit_zero_serves_nothing(self) -> None:
        composer, feeds = _composer(
            ["a"], ShareSettings(serve_limit=0), frozenset({"a"})
        )
        composer.compose(MixOrder(("a",)), BUILDER, np.random.SeedSequence(0))
        assert feeds["a"].served == []

    def test_the_same_seeds_compose_the_same_step(self) -> None:
        runs = []
        for _ in range(2):
            composer, feeds = _composer(["a", "b", "c"], ShareSettings())
            composer.compose(
                MixOrder(("a", "b", "c")), BUILDER, np.random.SeedSequence(5)
            )
            runs.append({n: f.ceilings for n, f in feeds.items()})
        assert runs[0] == runs[1]

    def test_refusals(self) -> None:
        composer, _ = _composer(["a"], ShareSettings())
        with pytest.raises(TypeError, match="mixed step"):
            composer.compose(DojoOrder("a"), BUILDER, np.random.SeedSequence(0))
        closed = ReservedShares(
            {"a": _Feed()}, {"a": _Member("a")}, ["a"], ShareSettings()
        )
        with pytest.raises(RuntimeError, match="open phase"):
            closed.compose(MixOrder(("a",)), BUILDER, np.random.SeedSequence(0))
        with pytest.raises(ValueError, match="other dojos"):
            ReservedShares({"a": _Feed()}, {"a": _Member("a")}, ["b"], ShareSettings())


@pytest.mark.parametrize("total, parts", [(0, 3), (7, 1), (100, 8), (1024, 7)])
def test_the_parts_add_up_and_differ_by_one_at_most(total: int, parts: int) -> None:
    sizes = [_part(total, parts, index) for index in range(parts)]
    assert sum(sizes) == total
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"draws_per_step": 0}, "draws_per_step"),
        ({"serve_limit": -1}, "serve_limit"),
        ({"serve_per_card": 0}, "serve_per_card"),
        ({"lesson_slack": 0.9}, "lesson_slack"),
    ],
)
def test_share_settings_refuse_out_of_range_knobs(
    changes: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ShareSettings(**changes)


class TestBudgets:
    def _plan(self, *phases: Any) -> TrainingPlan:
        return TrainingPlan(
            phases=phases,
            holdout=SimpleNamespace(),  # type: ignore[arg-type]
            held_out_dojos=frozenset(),
            eval_examples_per_dojo=1,
            seed=0,
        )

    def test_a_uniform_diet_splits_the_step_by_shape(self) -> None:
        dojos = {name: _Member(name) for name in ("a", "b", "c", "d")}
        shapes = {"a": "card", "b": "card", "c": "card", "d": "deck"}
        rows = {"a": 1, "b": 1, "c": 1, "d": 10}
        settings = ShareSettings(lesson_slack=1.0)

        budgets = lesson_budgets_of_shares(
            self._plan(phase("a", "b", "c", "d")),
            dojos,
            shapes,
            rows,
            set(),
            settings,
            100,
        )

        # card: 3/4 of 100 one-row examples; deck: 1/4 of 100 rows over 10
        assert budgets["card"] == pytest.approx(75, abs=3)
        assert budgets["deck"] == MIN_LESSONS  # ceil(2.5) under the floor

    def test_the_largest_phase_share_and_serving_count(self) -> None:
        dojos = {"a": _Member("a", 900), "b": _Member("b", 100)}
        shapes = {"a": "card", "b": "deck"}
        plan = self._plan(
            phase("a", "b", diet_rule=Proportional()),
            phase("b", name="p2", diet_rule=Uniform()),
        )

        budgets = lesson_budgets_of_shares(
            plan,
            dojos,
            shapes,
            {"a": 1, "b": 1},
            {"b"},
            ShareSettings(1, 5, 1, 1.0),
            200,
        )

        assert budgets["card"] == pytest.approx(180, abs=8)
        assert budgets["deck"] == 200  # all of phase 2, plus its serving, clamped

    def test_a_shape_no_phase_draws_keeps_the_floor(self) -> None:
        dojos = {"a": _Member("a"), "b": _Member("b")}
        budgets = lesson_budgets_of_shares(
            self._plan(phase("a")),
            dojos,
            {"a": "card", "b": "deck"},
            {"a": 1, "b": 1},
            set(),
            ShareSettings(),
            100,
        )
        assert budgets == {"card": 100, "deck": MIN_LESSONS}


class TestUnderfill:
    def test_a_full_block_with_cards_left_is_counted_and_warned_doubling(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        composer, _ = _composer(["a"], ShareSettings(serve_limit=0))
        underfilled: Any = _Builder(lessons={"card": 0, "deck": 5}, cards=40)
        with caplog.at_level("WARNING"):
            for step in range(5):
                composer.compose(
                    MixOrder(("a",)), underfilled, np.random.SeedSequence(step)
                )
        assert composer.underfilled_steps == 5
        warnings = [r for r in caplog.records if "lesson block" in r.getMessage()]
        assert len(warnings) == 3  # the 1st, 2nd and 4th
        assert "['card'] full, 40 of 100 cards left" in warnings[0].getMessage()

    def test_a_step_out_of_cards_is_not_underfilled(self) -> None:
        composer, _ = _composer(["a"], ShareSettings(serve_limit=0))
        full: Any = _Builder(lessons={"card": 0}, cards=0)
        composer.compose(MixOrder(("a",)), full, np.random.SeedSequence(0))
        composer.compose(MixOrder(("a",)), BUILDER, np.random.SeedSequence(1))
        assert composer.underfilled_steps == 0
