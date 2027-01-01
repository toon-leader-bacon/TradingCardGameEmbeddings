"""The step program's run assembly (plans/archive/step_program.md, build step 4e):
a ProgramEngine over a run's built parts, for `run: engine: program`.

Over the trainer parts run assembly built (the model, the dojos, their
planner parts): one ScopeNumbering for the run; each dojo's LessonWriter
and its DrafterFeed (its drafter from the planner parts, under the run's
seed, as the runway's); the head banks, one per head shape, the dojos
in config order, stacked from their own heads (or, for a headless shape,
their constants) and moved to the device (under `step: pad_head_banks`,
class readouts and masked vectors with MSE regressions padded into one
bank per family, their writers and servers padding the answers:
src/dojos/resident/metric/padded_heads.py); one lesson block per bank,
sized to B lessons of the most reads any of its dojos takes; the visible
cards of every split under the plan's holdout; the StepFeeder; the
assembly over X with a generator seeded from the plan's seed; the
composer the `step:` section names (DojoOrderComposer, every block B
lessons; ReservedShares, blocks sized by lesson_budgets.py, serving in
bank order then config order). Every deck
a dojo can draw fits one bin: DeckTable keeps decks over MAX_DECK_CARDS
(= BIN_WIDTH) out of every split.
"""

import logging
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.card_examples import CardServer
from src.dojos.resident.example_feed import DrafterFeed, LessonWriter
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.metric.padded_heads import (
    HeadPadding,
    head_paddings,
    padded_bank,
)
from src.dojos.resident.metric.padded_lessons import (
    PaddedCardServer,
    PaddedLessonWriter,
)
from src.dojos.resident.planned_dojo import StepDrafter
from src.dojos.resident.resident_dojo import ResidentDojo
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.plan import TrainingPlan
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.program_engine import ProgramEngine, ProgramParts
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.lesson_budgets import lesson_budgets_of_shares
from src.training.resident.step_composers import (
    DojoOrderComposer,
    ReservedShares,
    StepComposer,
)
from src.training.resident.step_spec import DojoOrderSettings, StepMode, StepSettings
from src.training.resident.step_program import ProgramAssembly
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.utils.step_planning.deck_bins import bins_for_cards
from src.utils.step_planning.step_input import GraderName, LessonQuota, StepShape
from src.utils.step_planning.visible_cards import VisibleCards

logger = logging.getLogger(__name__)

# The dojo kinds that write lessons for the step program
LessonDojo = MetricDojo | ContrastiveDojo[Any]


def program_engine_of(
    plan: TrainingPlan,
    model: ChunkedCardModel,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    planning: PlanningParts,
    card_snapshots: Mapping[GameId, CardSnapshot],
    step: StepSettings = StepSettings(),
) -> ProgramEngine:
    """The run's ProgramEngine (module docstring).

    Inputs: plan (its seed, holdout and loss weighting), model (on the
        device), dojos (every built dojo, config order: the trainer's
        own), planning (their planner parts), card_snapshots (every run
        game's), step (the config's `step:` section).
    Output: ProgramEngine. Side effects: copies the dojos' heads into
        the banks on the device; allocates the feeder's step slots.
    Exceptions: ValueError for a dojo of a kind the step program does not
        train, a head shape mixing headed and headless dojos, or a writer of
        another head shape than its dojo's; as ProgramEngine.

    Example:
        >>> engine = program_engine_of(plan, model, dojos, planning, snapshots)
    """
    device = next(model.parameters()).device
    lesson_dojos = _lesson_dojos(dojos)

    # The writers, one numbering for the run (padded into their banks'
    # blocks under pad_head_banks); the banks by head shape
    scopes = ScopeNumbering()
    paddings = _paddings_of(step, lesson_dojos)
    writers = {
        name: _writer_of(dojo, scopes, paddings.get(name))
        for name, dojo in lesson_dojos.items()
    }
    _require_writer_shapes(lesson_dojos, writers, paddings)
    banks = HeadBanks(_banks_of(lesson_dojos, paddings)).to(device)

    # Each dojo's feed at its head's row, the runway's drafters, its server
    drafters = planning.drafters(lesson_dojos, plan.seed)
    rows = {dojo: bank.head_index(dojo) for bank in banks for dojo in bank.dojos}
    feeds: dict[str, DrafterFeed[Any, Any]] = {
        name: DrafterFeed(
            name,
            drafters[name],
            writer,
            rows[name],
            _server_of(lesson_dojos[name], paddings.get(name)),
            _quota_of(paddings.get(name)),
        )
        for name, writer in writers.items()
    }

    # The composer and its share of the step's shape
    composition = _composition_of(
        step, plan, lesson_dojos, drafters, writers, feeds, banks, planning
    )

    # The feeder over the TRAIN steps' shape and the scoring steps' own
    # (one dojo a step, B lessons a block: a score never depends on the mix)
    max_cards = planning.limits.max_cards
    shape = _step_shape(
        planning,
        writers,
        composition.lessons,
        composition.max_segments,
        composition.quotas,
    )
    scoring_shape = _step_shape(
        planning,
        writers,
        {name: max_cards for name in composition.lessons},
        planning.max_segments,
    )
    visible = _visible_cards(planning, card_snapshots, plan.holdout)
    feeder = StepFeeder(planning.planner, feeds, shape, visible, device, scoring_shape)
    generator = torch.Generator(device=device)
    generator.manual_seed(plan.seed)
    parts = ProgramParts(
        model,
        feeder,
        banks,
        ProgramAssembly(planning.assembler, generator),
        feeds,
        lesson_dojos,
        composition.composer,
        _mode_of(step, device),
    )
    return ProgramEngine(parts, plan.loss_weighting, plan.seed)


@dataclass(frozen=True)
class _Composition:
    """The composer and what it needs of the step's shape: each head
    shape's lessons, the segments a step may hold, and the quotas of
    merged banks' members (member head shape -> its lessons in the
    block)."""

    composer: StepComposer
    lessons: dict[GraderName, int]
    max_segments: int
    quotas: dict[GraderName, LessonQuota]


def _composition_of(
    step: StepSettings,
    plan: TrainingPlan,
    dojos: Mapping[str, LessonDojo],
    drafters: Mapping[str, StepDrafter[Any, Any]],
    writers: Mapping[str, LessonWriter[Any]],
    feeds: Mapping[str, DrafterFeed[Any, Any]],
    banks: HeadBanks,
    planning: PlanningParts,
) -> _Composition:
    """The step section's composer and its share of the step's shape.

    one_dojo: B lessons per head shape, the planner's segments (one
    dojo's). reserved_shares: lesson_budgets.py's lessons per dojo head
    shape (logged), a merged bank's block their sum with each member a
    quota of its own, so merging changes no step's lessons; and segments
    for the draws_per_step dojos with the most train chains (each draw
    adds its dojo's segments; serving adds none).

    Private helper - single caller is program_engine_of.
    Inputs: step, plan, dojos, drafters (their min_rows_per_example),
        writers, feeds, banks (the serving order), planning (B, S).
    Output: _Composition.
    Side effects: logs the budgets; reads TRAIN counts (the samplers').
    Exceptions: as lesson_budgets_of_shares and ReservedShares.
    """
    max_cards = planning.limits.max_cards
    blocks = {name: writer.head_shape.name for name, writer in writers.items()}
    settings = step.composer
    if isinstance(settings, DojoOrderSettings):
        lessons = {name: max_cards for name in blocks.values()}
        return _Composition(
            DojoOrderComposer(feeds), lessons, planning.max_segments, {}
        )

    # The budgets per dojo head shape from the diets' expected shares;
    # the blocks from them
    own = {name: dojo.head_shape().name for name, dojo in dojos.items()}
    min_rows = {name: drafters[name].min_rows_per_example for name in dojos}
    servers = {name for name, feed in feeds.items() if feed.serves(name)}
    budgets = lesson_budgets_of_shares(
        plan, dojos, own, min_rows, servers, settings, max_cards
    )
    lessons, quotas = _blocks_of_budgets(budgets, own, blocks)
    logger.info(
        "mixed steps: lesson budgets %s (%d in all, B %d); merged blocks %s",
        budgets,
        sum(budgets.values()),
        max_cards,
        {name: count for name, count in lessons.items() if name not in budgets},
    )

    # Segments for the widest draws; serving in bank order
    chains = sorted((len(dojo.chains().train) for dojo in dojos.values()), reverse=True)
    segments = sum(chains[: settings.draws_per_step])
    serving = [dojo for bank in banks for dojo in bank.dojos if dojo in dojos]
    composer = ReservedShares(feeds, dojos, serving, settings)
    return _Composition(composer, lessons, max(segments, planning.max_segments), quotas)


def _blocks_of_budgets(
    budgets: Mapping[GraderName, int],
    own: Mapping[str, GraderName],
    blocks: Mapping[str, GraderName],
) -> tuple[dict[GraderName, int], dict[GraderName, LessonQuota]]:
    """Each block's lessons, the sum of its dojos' head shapes' budgets,
    and a quota per head shape of a block of several (a merged bank's
    members, its widest too: the quotas fill the block exactly).

    Private helper - single caller is _composition_of.
    Inputs: budgets (dojo head shape -> lessons), own (dojo -> its head
        shape), blocks (dojo -> its block: its bank's shape).
    Output: (block -> lessons, member shape -> LessonQuota).
    Side effects: none. Exceptions: KeyError for a shape without a
        budget.
    """
    members: dict[GraderName, set[GraderName]] = {}
    for dojo, block in blocks.items():
        members.setdefault(block, set()).add(own[dojo])
    lessons = {
        block: sum(budgets[shape] for shape in shapes)
        for block, shapes in members.items()
    }
    quotas = {
        own[dojo]: LessonQuota(block, budgets[own[dojo]])
        for dojo, block in blocks.items()
        if len(members[block]) > 1
    }
    return lessons, quotas


def _quota_of(padding: HeadPadding | None) -> GraderName | None:
    """A padded dojo's quota name (its own head shape's), else None.

    Private helper - single caller is program_engine_of.
    Inputs: padding. Output: GraderName or None. Side effects: none.
    Exceptions: none.
    """
    return None if padding is None else padding.own.name


def _mode_of(step: StepSettings, device: torch.device) -> StepMode:
    """The step section's mode, refused off a GPU for graph; graph mode
    over one_dojo steps is warned (every bank graded at B lessons a
    step: the blocks are sized for mixed steps).

    Private helper - single caller is program_engine_of.
    Inputs: step, device (the model's). Output: StepMode.
    Side effects: may log a warning. Exceptions: ValueError for graph
        mode off a GPU.
    """
    if step.mode is not StepMode.GRAPH:
        return step.mode
    if device.type != "cuda":
        raise ValueError(f"step: mode: graph captures on a GPU only, not {device}")
    if isinstance(step.composer, DojoOrderSettings):
        logger.warning(
            "step: mode: graph over one_dojo steps grades every bank at B lessons "
            "a step; reserved_shares sizes the blocks for it"
        )
    return step.mode


def _server_of(dojo: LessonDojo, padding: HeadPadding | None) -> CardServer | None:
    """dojo's CardServer for serving from a step's cards: a single-card
    metric dojo's (MetricDojo.card_server), padded into its bank's block
    with a padding; None for any other.

    Private helper - single caller is program_engine_of.
    Inputs: dojo, padding. Output: CardServer or None.
    Side effects: none. Exceptions: as PaddedCardServer.
    """
    server = dojo.card_server() if isinstance(dojo, MetricDojo) else None
    if server is None or padding is None:
        return server
    return PaddedCardServer(server, padding)


def _lesson_dojos(
    dojos: Mapping[str, ResidentDojo[Any, Any]],
) -> dict[str, LessonDojo]:
    """dojos, each checked to write lessons (a metric or contrastive dojo).

    Private helper - single caller is program_engine_of.
    Inputs: dojos. Output: dict, the same objects in the same order.
    Side effects: none. Exceptions: ValueError for another kind.
    """
    result: dict[str, LessonDojo] = {}
    for name, dojo in dojos.items():
        if not isinstance(dojo, (MetricDojo, ContrastiveDojo)):
            raise ValueError(
                f"dojo {name!r} ({type(dojo).__name__}) writes no lessons for the "
                "step program (run: engine: runway trains it)"
            )
        result[name] = dojo
    return result


def _banks_of(
    dojos: Mapping[str, LessonDojo], paddings: Mapping[str, HeadPadding]
) -> list[HeadBank]:
    """One bank per head shape (a padded dojo's: its padding's bank),
    shapes in their first dojo's order, its dojos in config order:
    stacked from their heads (padded, when padded), or from their
    constants when none has a head.

    Private helper - single caller is program_engine_of.
    Inputs: dojos, paddings (dojo -> its padding; the padded dojos only).
    Output: list of HeadBank (host or device, as the heads).
    Side effects: copies the heads' weights.
    Exceptions: ValueError for a shape mixing headed and headless dojos;
        as HeadBank.of_heads, of_constants and padded_bank.
    """
    grouped: dict[GraderName, list[LessonDojo]] = {}
    shapes: dict[GraderName, HeadShape] = {}
    for dojo in dojos.values():
        padding = paddings.get(dojo.name)
        shape = dojo.head_shape() if padding is None else padding.bank
        grouped.setdefault(shape.name, []).append(dojo)
        shapes[shape.name] = shape

    # Each shape's bank: every dojo headed, or none
    result: list[HeadBank] = []
    for name, members in grouped.items():
        heads = {
            dojo.name: head for dojo in members if (head := dojo.head()) is not None
        }
        if heads and len(heads) != len(members):
            headless = sorted(dojo.name for dojo in members if dojo.name not in heads)
            raise ValueError(
                f"head shape {name!r} mixes headed {sorted(heads)} and headless "
                f"{headless} dojos"
            )
        if heads and any(dojo in paddings for dojo in heads):
            result.append(padded_bank(shapes[name], heads, paddings))
        elif heads:
            result.append(HeadBank.of_heads(shapes[name], heads))
        else:
            result.append(
                HeadBank.of_constants(
                    shapes[name], {dojo.name: _constants_of(dojo) for dojo in members}
                )
            )
    return result


def _constants_of(dojo: LessonDojo) -> dict[str, torch.Tensor]:
    """A headless dojo's bank constants (a contrastive dojo's temperature).

    Private helper - single caller is _banks_of.
    Inputs: dojo. Output: dict. Side effects: none.
    Exceptions: ValueError for a headless dojo with no constants to give.
    """
    if not isinstance(dojo, ContrastiveDojo):
        raise ValueError(f"dojo {dojo.name!r} has no head and no bank constants")
    return dojo.bank_constants()


def _require_writer_shapes(
    dojos: Mapping[str, LessonDojo],
    writers: Mapping[str, LessonWriter[Any]],
    paddings: Mapping[str, HeadPadding],
) -> None:
    """Refuse a writer of another head shape than its dojo's bank's (its
    own, or its padding's; banks are grouped by those, lesson blocks
    keyed by the writers').

    Private helper - single caller is program_engine_of.
    Inputs: dojos, writers (the same names), paddings (the padded dojos').
    Output: none. Side effects: none. Exceptions: ValueError naming the
        dojo.
    """
    for name, dojo in dojos.items():
        padding = paddings.get(name)
        expected = dojo.head_shape() if padding is None else padding.bank
        if writers[name].head_shape != expected:
            raise ValueError(f"dojo {name!r}'s lesson writer is of another head shape")


def _step_shape(
    planning: PlanningParts,
    writers: Mapping[str, LessonWriter[Any]],
    lessons: Mapping[GraderName, int],
    max_segments: int,
    quotas: Mapping[GraderName, LessonQuota] | None = None,
) -> StepShape:
    """A step shape: the planner's limits, max_segments, a deck per card
    at most, bins for any B cards, one block per head shape of its
    lessons of the most reads its dojos take, and quotas.

    Private helper - single caller is program_engine_of.
    Inputs: planning, writers, lessons (shape name -> lessons),
        max_segments, quotas (member -> quota; None: none, as scoring).
    Output: StepShape. Side effects: none.
    Exceptions: as StepShape and HeadShape.budget.
    """
    limits = planning.limits
    reads: dict[GraderName, int] = {}
    shapes: dict[GraderName, HeadShape] = {}
    for writer in writers.values():
        name = writer.head_shape.name
        reads[name] = max(reads.get(name, 1), writer.reads)
        shapes[name] = writer.head_shape
    return StepShape(
        max_slots=limits.max_slots,
        max_cards=limits.max_cards,
        max_decks=limits.max_cards,
        bins=bins_for_cards(limits.max_cards),
        max_segments=max_segments,
        vector_mods=planning.vector_mods,
        lessons={
            name: shape.budget(lessons[name], reads[name])
            for name, shape in shapes.items()
        },
        quotas={} if quotas is None else quotas,
    )


def _visible_cards(
    planning: PlanningParts,
    card_snapshots: Mapping[GameId, CardSnapshot],
    holdout: HoldoutSpec,
) -> dict[Split, VisibleCards]:
    """Each split's visible cards under holdout, over the planner's forest.

    Private helper - single caller is program_engine_of.
    Inputs: planning, card_snapshots (every forest game's), holdout.
    Output: Split -> VisibleCards. Side effects: none.
    Exceptions: as VisibleCards.of_games; KeyError for a forest game
        without a snapshot.
    """
    shapes = planning.planner.shapes
    result: dict[Split, VisibleCards] = {}
    for split in Split:
        tiers = holdout.visible_tiers(split)
        masks = {
            game: card_snapshots[game].tier_mask(holdout, tiers)
            for game in shapes.card_counts
        }
        result[split] = VisibleCards.of_games(split, masks, shapes)
    return result


def _paddings_of(
    step: StepSettings, dojos: Mapping[str, LessonDojo]
) -> dict[str, HeadPadding]:
    """Each padded dojo's HeadPadding under `step: pad_head_banks` (none
    when off: every dojo keeps its own shape).

    Private helper - single caller is program_engine_of.
    Inputs: step, dojos. Output: dojo name -> HeadPadding.
    Side effects: none. Exceptions: none.
    """
    if not step.pad_head_banks:
        return {}
    return head_paddings({name: dojo.head_shape() for name, dojo in dojos.items()})


def _writer_of(
    dojo: LessonDojo, scopes: ScopeNumbering, padding: HeadPadding | None
) -> LessonWriter[Any]:
    """dojo's lesson writer, padded into its bank's block with a padding.

    Private helper - single caller is program_engine_of.
    Inputs: dojo, scopes, padding. Output: LessonWriter.
    Side effects: none. Exceptions: as PaddedLessonWriter.
    """
    writer: LessonWriter[Any] = dojo.lesson_writer(scopes)
    if padding is None:
        return writer
    return PaddedLessonWriter(writer, padding)
