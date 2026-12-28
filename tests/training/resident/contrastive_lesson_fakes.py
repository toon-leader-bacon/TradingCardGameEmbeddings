"""Contrastive dojos of every style for the step program's tests
(lessons and graders): KINDS (name -> style, k, positives), dojo_of,
feed_of and feed_shape_of over one-dojo planning parts."""

import dataclasses
from typing import Any

from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    ContrastiveStyleKind,
    DeckPositivesSpec,
    NeighbourLoss,
    PositiveSourceSpec,
    SelfPairPositivesSpec,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.contrastive.contrastive_style import ContrastiveDraft
from src.dojos.resident.example_feed import DrafterFeed, FeedWindow
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.schema.game_id import GameId
from src.training.resident.dojo_planning import PlanningParts
from src.utils.step_planning.step_input import StepShape
from tests.dojos.resident.contrastive.teacher_fakes import (
    FakeTeacherShelf,
    teacher_of,
    views_of,
)
from tests.dojos.resident.metric.metric_dojo_fakes import MetricFixture
from tests.training.resident.resident_fakes import step_shape_of

SEED = 0
HEAD_INDEX = 1
TEACHER = TeacherNeighbourPositivesSpec("ppmi")

Style = ContrastiveStyleKind
KINDS: dict[str, tuple[Style, int, PositiveSourceSpec]] = {
    "single_card": (Style.SINGLE_CARD, 2, DeckPositivesSpec()),
    "single_card_k3": (Style.SINGLE_CARD, 3, DeckPositivesSpec()),
    "self_pairs": (Style.SINGLE_CARD, 2, SelfPairPositivesSpec("jitter")),
    "teacher_star": (Style.SINGLE_CARD, 3, TEACHER),
    "teacher_weighted": (
        Style.SINGLE_CARD,
        3,
        dataclasses.replace(TEACHER, weighted_positives=True),
    ),
    "teacher_kl": (
        Style.SINGLE_CARD,
        2,
        dataclasses.replace(TEACHER, loss=NeighbourLoss.KL),
    ),
    "missing_card": (Style.MISSING_CARD, 3, DeckPositivesSpec()),
    "missing_card_k2": (Style.MISSING_CARD, 2, DeckPositivesSpec()),
    "odd_one_out": (Style.ODD_ONE_OUT, 2, DeckPositivesSpec()),
    "cross_slice": (Style.CROSS_SLICE, 4, DeckPositivesSpec()),
    "slice_match": (Style.SLICE_MATCH, 4, DeckPositivesSpec()),
    "slice_match_k2": (Style.SLICE_MATCH, 2, DeckPositivesSpec()),
    "card_in_contexts": (Style.CARD_IN_CONTEXTS, 3, DeckPositivesSpec()),
}


def dojo_of(fixture: MetricFixture, kind: str) -> ContrastiveDojo[Any]:
    style, k, positives = KINDS[kind]
    context = fixture.context
    if isinstance(positives, TeacherNeighbourPositivesSpec):
        teacher = teacher_of(context.card_snapshots[GameId.MTG])
        shelf = FakeTeacherShelf({"ppmi": views_of(teacher)})
        context = dataclasses.replace(context, teachers=shelf)
    spec = ContrastiveDojoSpec(
        name=f"{kind}.mtg",
        game=GameId.MTG,
        augmentation=None,
        head_reset=NeverReset(),
        positives=positives,
        per_group=k,
        style=style,
    )
    dojo = spec.built(context)
    assert isinstance(dojo, ContrastiveDojo)
    return dojo


def feed_shape_of(parts: PlanningParts, dojo: ContrastiveDojo[Any]) -> StepShape:
    writer = dojo.lesson_writer(ScopeNumbering())
    head = writer.head_shape
    return step_shape_of(
        parts, {head.name: head.budget(parts.limits.max_cards, writer.reads)}
    )


def feed_of(
    parts: PlanningParts, dojo: ContrastiveDojo[Any]
) -> DrafterFeed[Any, ContrastiveDraft]:
    (drafter,) = parts.drafters({dojo.name: dojo}, SEED).values()
    feed: DrafterFeed[Any, ContrastiveDraft] = DrafterFeed(
        dojo.name, drafter, dojo.lesson_writer(ScopeNumbering()), HEAD_INDEX
    )
    feed.on_window(FeedWindow(1, {dojo.name: dojo.drafter_view()}))
    return feed
