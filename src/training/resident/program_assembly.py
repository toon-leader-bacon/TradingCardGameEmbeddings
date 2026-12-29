"""The step program's run assembly (plans/step_program.md, build step 4e):
a ProgramEngine over a run's built parts, for `run: engine: program`.

Over the trainer parts run assembly built (the model, the dojos, their
planner parts): one ScopeNumbering for the run; each dojo's LessonWriter
and its DrafterFeed (its drafter from the planner parts, under the run's
seed, as the runway's); the head banks, one per head shape, the dojos
in config order, stacked from their own heads (or, for a headless shape,
their constants) and moved to the device; one lesson block per bank,
sized to B lessons of the most reads any of its dojos takes; the visible
cards of every split under the plan's holdout; the StepFeeder; the
assembly over X with a generator seeded from the plan's seed. A dojo
reading a deck table whose largest deck passes BIN_WIDTH cards is refused
(its step could never place that deck in one bin).
"""

from typing import Any, Mapping

import numpy as np
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.dojos.resident.contrastive.contrastive_dojo import ContrastiveDojo
from src.dojos.resident.example_feed import DrafterFeed, LessonWriter
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.lesson_scopes import ScopeNumbering
from src.dojos.resident.metric.metric_dojo import MetricDojo
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.deck_table import DeckTable
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.plan import TrainingPlan
from src.training.resident.dojo_planning import PlanningParts
from src.training.resident.program_engine import ProgramEngine, ProgramParts
from src.training.resident.step_feeder import StepFeeder
from src.training.resident.step_program import ProgramAssembly
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.utils.step_planning.deck_bins import bins_for_cards
from src.utils.step_planning.step_input import BIN_WIDTH, GraderName, StepShape
from src.utils.step_planning.visible_cards import VisibleCards

# The dojo kinds that write lessons for the step program
LessonDojo = MetricDojo | ContrastiveDojo[Any]


def program_engine_of(
    plan: TrainingPlan,
    model: ChunkedCardModel,
    dojos: Mapping[str, ResidentDojo[Any, Any]],
    planning: PlanningParts,
    card_snapshots: Mapping[GameId, CardSnapshot],
    deck_tables: Mapping[DeckSourceId, DeckTable],
) -> ProgramEngine:
    """The run's ProgramEngine (module docstring).

    Inputs: plan (its seed, holdout and loss weighting), model (on the
        device), dojos (every built dojo, config order: the trainer's
        own), planning (their planner parts), card_snapshots (every run
        game's), deck_tables (every table the dojos read).
    Output: ProgramEngine. Side effects: copies the dojos' heads into
        the banks on the device; allocates the feeder's step slots.
    Exceptions: ValueError for a dojo of a kind the step program does not
        train, a head shape mixing headed and headless dojos, a writer of
        another head shape than its dojo's, or a deck
        over BIN_WIDTH cards; as ProgramEngine.

    Example:
        >>> engine = program_engine_of(plan, model, dojos, planning, snapshots, tables)
    """
    device = next(model.parameters()).device
    lesson_dojos = _lesson_dojos(dojos)
    _require_decks_fit(lesson_dojos, deck_tables)

    # The writers, one numbering for the run; the banks by head shape
    scopes = ScopeNumbering()
    writers = {name: dojo.lesson_writer(scopes) for name, dojo in lesson_dojos.items()}
    _require_writer_shapes(lesson_dojos, writers)
    banks = HeadBanks(_banks_of(lesson_dojos)).to(device)

    # Each dojo's feed at its head's row, the runway's drafters
    drafters = planning.drafters(lesson_dojos, plan.seed)
    rows = {dojo: bank.head_index(dojo) for bank in banks for dojo in bank.dojos}
    feeds: dict[str, DrafterFeed[Any, Any]] = {
        name: DrafterFeed(name, drafters[name], writer, rows[name])
        for name, writer in writers.items()
    }

    # The feeder over the step's shape, every split's visible cards
    shape = _step_shape(planning, writers)
    visible = _visible_cards(planning, card_snapshots, plan.holdout)
    feeder = StepFeeder(planning.planner, feeds, shape, visible, device)
    generator = torch.Generator(device=device)
    generator.manual_seed(plan.seed)
    parts = ProgramParts(
        model,
        feeder,
        banks,
        ProgramAssembly(planning.assembler, generator),
        feeds,
        lesson_dojos,
    )
    return ProgramEngine(parts, plan.loss_weighting, plan.seed)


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


def _banks_of(dojos: Mapping[str, LessonDojo]) -> list[HeadBank]:
    """One bank per head shape, shapes in their first dojo's order, its
    dojos in config order: stacked from their heads, or from their
    constants when none has a head.

    Private helper - single caller is program_engine_of.
    Inputs: dojos. Output: list of HeadBank (host or device, as the heads).
    Side effects: copies the heads' weights.
    Exceptions: ValueError for a shape mixing headed and headless dojos;
        as HeadBank.of_heads and of_constants.
    """
    grouped: dict[GraderName, list[LessonDojo]] = {}
    shapes: dict[GraderName, HeadShape] = {}
    for dojo in dojos.values():
        shape = dojo.head_shape()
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
        if heads:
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
    dojos: Mapping[str, LessonDojo], writers: Mapping[str, LessonWriter[Any]]
) -> None:
    """Refuse a writer of another head shape than its dojo's (banks are
    grouped by the dojos', lesson blocks keyed by the writers').

    Private helper - single caller is program_engine_of.
    Inputs: dojos, writers (the same names). Output: none.
    Side effects: none. Exceptions: ValueError naming the dojo.
    """
    for name, dojo in dojos.items():
        if writers[name].head_shape != dojo.head_shape():
            raise ValueError(f"dojo {name!r}'s lesson writer is of another head shape")


def _step_shape(
    planning: PlanningParts, writers: Mapping[str, LessonWriter[Any]]
) -> StepShape:
    """Every step's shape: the planner's limits and segments, a deck per
    card at most, bins for any B cards, one block per head shape of B
    lessons of the most reads its dojos take.

    Private helper - single caller is program_engine_of.
    Inputs: planning, writers. Output: StepShape. Side effects: none.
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
        max_segments=planning.max_segments,
        vector_mods=planning.vector_mods,
        lessons={
            name: shape.budget(limits.max_cards, reads[name])
            for name, shape in shapes.items()
        },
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


def _require_decks_fit(
    dojos: Mapping[str, LessonDojo], deck_tables: Mapping[DeckSourceId, DeckTable]
) -> None:
    """Refuse a dojo reading a deck table with a deck over BIN_WIDTH cards.

    Private helper - single caller is program_engine_of.
    Inputs: dojos, deck_tables (every table the dojos read).
    Output: none. Side effects: reads the tables' host offsets.
    Exceptions: ValueError naming the dojo, the source and the size;
        KeyError for a source without a table.
    """
    largest: dict[DeckSourceId, int] = {}
    for name, dojo in dojos.items():
        for source in sorted(dojo.deck_sources(), key=str):
            if source not in largest:
                offsets = deck_tables[source].offsets.cpu().numpy()
                largest[source] = int(np.diff(offsets).max(initial=0))
            if largest[source] > BIN_WIDTH:
                raise ValueError(
                    f"dojo {name!r} reads {source}, whose largest deck has "
                    f"{largest[source]} cards; a step bins decks of at most {BIN_WIDTH}"
                )
