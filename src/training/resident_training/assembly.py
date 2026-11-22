"""Assembly: a ResidentRunConfig -> the trainer's BatchSources, in the
order that fails cheaply first.

1. CardRows, once per game a source names, and once per scored held-out
   game (a TEST-tier held-out game, with an `evaluation:` block), kept
   apart: no kind and no coverage sees those.
2. Every source's TRAIN and TEST structures, on the CPU, by its kind
   (positive_kinds/): every DataKind source first, in config order (a
   teacher-neighbour source loads and checks its teachers first), then
   every DerivedKind source, given its game's coverage (the union of that
   game's DATA structures' rows). Each kind checks its own invariants (a
   KL source's covered-only lists and targets). Structures may still be
   empty, so --check can report them (structure_counts) before anything
   is refused.
3. Every source's structures as SplitPositives, still on the CPU:
   SplitPositives refuses an empty split (named with the source), before
   any X is built.
4. X, once per game, however many sources the game has (scored held-out
   games included).
5. One batch source per source, built by its structures
   (batch_source_on), everything moved to the config's device. Assembly
   matches only on a kind's stage (DataKind, DerivedKind), never on a
   kind; past this point the trainer sees only BatchSource.

With an `evaluation:` block, each scored game's TEST scoring set (the
trained games, then the scored held-out games) is built on the CPU after
step 2 (assemble_scoring_sets, logged by --check),
and round_scorer_of moves the sets beside X once step 4 has built it.
"""

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import torch

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.evaluation.device_scoring.scoring_sets import GameScoringSet
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_section import construct_at
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.card_inputs import CardInputs, build_card_inputs
from src.training.resident_training.card_rows import CardRows, card_rows_of
from src.training.resident_training.game_tensors import SplitPositives
from src.training.resident_training.positive_kinds.positive_kind import (
    DataKind,
    DataKindStructures,
    DerivedKind,
    GameCoverage,
    KindBuildContext,
    SourceSpec,
    SourceStructures,
    coverage_of,
)
from src.training.resident_training.game_scoring import scoring_set_of
from src.training.resident_training.resident_config import ResidentRunConfig
from src.training.resident_training.round_scorer import RoundScorer
from src.training.resident_training.scoring_spec import ScoringSpec

_logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True, eq=False)
class AssemblyContext:
    """What every assembler needs; run-wide, not per game.

    shelf: the run's one opener of game data.
    config: the parsed run config.
    model: built from config.model, already on config.device (X is
        encoded through its card_pipeline).
    """

    shelf: CardShelf
    config: ResidentRunConfig
    model: CardEncoderModel


@dataclass(frozen=True)
class StructureCount:
    """One line of --check's report: a source's split at the configured k.

    source: "<game>.<kind>". split. kept: groups kept. dropped: groups
    too small for k. max_cards_per_group: the largest group in cards (the
    anchor counted; the per-step member draw scales with it).
    """

    source: str
    split: Split
    kept: int
    dropped: int
    max_cards_per_group: int


@dataclass(frozen=True, eq=False)
class AssembledStructures:
    """Steps 1-2: each game's rows and each source's structures, in the
    config's source order.

    rows_by_game: the trained games' rows (the games a source names).
    structures: one per source, in config order.
    scored_held_out_rows: the scored held-out games' rows, keyed by
        exactly config.scoring.scored_held_out_games ({} without an
        `evaluation:` block). Kept apart from rows_by_game, so no kind and
        no coverage sees them.
    """

    rows_by_game: dict[GameId, CardRows]
    structures: tuple[SourceStructures, ...]
    scored_held_out_rows: dict[GameId, CardRows]


def assemble_structures(context: AssemblyContext) -> AssembledStructures:
    """Steps 1 and 2: rows per game, then every source's structures in two
    stages: each DataKind source as it comes (config order), each
    DerivedKind source set aside and built afterwards with its game's
    coverage (computed once per game). No X is built and nothing is
    refused for being empty yet.

    Inputs: context.
    Output: AssembledStructures (CPU tensors), in config order.
    Side effects: opens card and deck snapshots, deck split indexes and
        teachers through the shelf (may build and cache split indexes and
        teachers); logs each source's build time.
    Exceptions: ValueError from the kinds' checks and builders; whatever
        the shelf raises for missing or stale data.

    Example:
        >>> structures = assemble_structures(AssemblyContext(shelf, config, model))
        >>> [s.source.name for s in structures.structures]
        ['mtg.teacher_neighbours', 'mtg.decks']
    """
    config = context.config
    build = build_context_of(context)
    built: dict[int, SourceStructures] = {}
    data_by_game: dict[GameId, list[DataKindStructures]] = {}
    deferred: list[tuple[int, SourceSpec, DerivedKind]] = []

    # Step 1: one row space per game, from its card snapshot; the scored
    # held-out games' apart
    rows_by_game = {game: card_rows_of_game(context, game) for game in config.games}
    scored_held_out_rows = {
        game: card_rows_of_game(context, game)
        for game in _scored_held_out_games(config)
    }

    # Step 2a: DATA sources now, in config order; DERIVED ones set aside
    for index, source in enumerate(config.sources):
        rows = rows_by_game[source.game]
        match source.positives:
            case DataKind() as data_kind:
                item = _timed(
                    source,
                    lambda: data_kind.structures_for(source, rows, build),
                )
                built[index] = item
                data_by_game.setdefault(source.game, []).append(item)
            case DerivedKind() as derived_kind:
                deferred.append((index, source, derived_kind))

    # Step 2b: coverage once per game that has a DERIVED source, then those
    coverage = _coverage_by_game(rows_by_game, data_by_game, deferred)
    for index, derived_source, later_kind in deferred:
        game_rows = rows_by_game[derived_source.game]
        game_coverage = coverage[derived_source.game]
        built[index] = _timed(
            derived_source,
            lambda: later_kind.structures_for(
                derived_source, game_rows, build, game_coverage
            ),
        )

    # Config order, whatever the stage
    result = tuple(built[index] for index in range(len(config.sources)))
    return AssembledStructures(rows_by_game, result, scored_held_out_rows)


def structure_counts(structures: AssembledStructures) -> list[StructureCount]:
    """--check's report: kept, dropped and largest group (in cards) per
    source and split, read from host ints (no device work), the same way
    for any kind (group_count, dropped, max_cards_per_group).

    Inputs: structures. Output: one StructureCount per source per split,
        in source order, TRAIN then TEST.
    Side effects: none. Exceptions: none.

    Example:
        >>> count = structure_counts(structures)[0]
        >>> count.source, count.kept, count.dropped, count.max_cards_per_group
        ('mtg.decks', 41200, 312, 96)
    """
    result: list[StructureCount] = []
    for item in structures.structures:
        for split_structures in (item.train, item.test):
            result.append(
                StructureCount(
                    source=item.source.name,
                    split=split_structures.split,
                    kept=split_structures.group_count,
                    dropped=split_structures.dropped,
                    max_cards_per_group=split_structures.max_cards_per_group,
                )
            )
    return result


def assemble_sources(
    context: AssemblyContext, structures: AssembledStructures
) -> list[BatchSource]:
    """Steps 3-5: refuse empty structures, build X once per game, then one
    batch source per source on config.device, built by its structures.

    Inputs: context, structures (assemble_structures').
    Output: one BatchSource per config.sources entry, same order; a
        game's sources share one CardInputs.
    Side effects: encodes X through the model's feature cache (the
        expensive step; see build_card_inputs); copies the structures and
        target tables to config.device.
    Exceptions: ValueError for an empty TRAIN or TEST structure (before
        any X build; SplitPositives', named with the source), or the
        GroupSource checks; whatever build_card_inputs raises.

    Example:
        >>> sources = assemble_sources(context, structures)
        >>> sources[0].name
        'mtg.teacher_neighbours'
    """
    inputs_by_game = assemble_inputs(context, structures)
    return sources_on(context, structures, inputs_by_game)


def assemble_inputs(
    context: AssemblyContext, structures: AssembledStructures
) -> dict[GameId, CardInputs]:
    """Steps 3-4: refuse empty structures, then build X once per game:
    every trained game, then every scored held-out game (the run's
    `inputs:` recipes for both).

    Inputs: context, structures (assemble_structures').
    Output: game -> its CardInputs, on the model's device: rows_by_game's
        games, then scored_held_out_rows'.
    Side effects: as assemble_sources' X build.
    Exceptions: ValueError for an empty TRAIN or TEST structure (before
        any X build); whatever build_card_inputs raises.

    Example:
        >>> assemble_inputs(context, structures)[GameId.MTG].features.shape
        torch.Size([28412, 4, 768])
    """
    # Step 3: every source's empty-split refusal, on the CPU, before any X
    for item in structures.structures:
        _require_both_splits(item)

    # Step 4: X once per game, trained and scored held-out alike
    every_game = {**structures.rows_by_game, **structures.scored_held_out_rows}
    return {
        game: assemble_card_inputs(rows, context) for game, rows in every_game.items()
    }


def sources_on(
    context: AssemblyContext,
    structures: AssembledStructures,
    inputs_by_game: Mapping[GameId, CardInputs],
) -> list[BatchSource]:
    """Step 5: one batch source per source, its kind choosing sampler and
    loss, on its game's X.

    Inputs: context, structures, inputs_by_game (assemble_inputs').
    Output: one BatchSource per config.sources entry, same order.
    Side effects: copies the structures and target tables to the device.
    Exceptions: ValueError from the GroupSource checks.

    Example:
        >>> sources_on(context, structures, inputs)[0].name
        'mtg.teacher_neighbours'
    """
    build = build_context_of(context)
    return [
        item.batch_source_on(inputs_by_game[item.source.game], build)
        for item in structures.structures
    ]


def assemble_scoring_sets(
    context: AssemblyContext, structures: AssembledStructures
) -> dict[GameId, GameScoringSet]:
    """Each scored game's TEST scoring set, on the CPU (scoring_set_of
    with the config's `evaluation:` spec): the trained games, with the
    deck box their DataKind sources read, then the scored held-out games,
    with the spec's scored_held_out_deck_boxes; {} without an
    `evaluation:` block. A game trained only by DerivedKind sources (self
    pairs, misfits) reads no deck box, so it is scored without deck
    metrics. Logs each set's decks, members and labelled rows (part of
    --check's report).

    Inputs: context, structures (for the games' rows).
    Output: game -> GameScoringSet, trained games first, each group in
        the structures' order.
    Side effects: opens deck snapshots and split indexes through the
        shelf, and reads label parquets; logs one line per game.
    Exceptions: as scoring_set_of.

    Example:
        >>> assemble_scoring_sets(context, structures)[GameId.MTG].decks.deck_count
        512
    """
    result: dict[GameId, GameScoringSet] = {}
    spec = context.config.scoring
    if spec is None:
        return result
    deck_boxes = {
        source.game: source.deck_box_path
        for source in context.config.sources
        if isinstance(source.positives, DataKind)
    }

    # Each scored game, trained then held out, with its deck box
    rows_and_boxes = [
        *(
            (rows, deck_boxes.get(game))
            for game, rows in structures.rows_by_game.items()
        ),
        *(
            (rows, spec.scored_held_out_deck_boxes[game])
            for game, rows in structures.scored_held_out_rows.items()
        ),
    ]

    # One TEST set per scored game, logged as built
    for rows, deck_box in rows_and_boxes:
        result[rows.game] = scoring_set_of(
            rows, context.shelf, Split.TEST, deck_box, spec.labels, spec.decks
        )
        _log_scoring_set(result[rows.game])
    return result


def round_scorer_of(
    scoring_sets: Mapping[GameId, GameScoringSet],
    inputs_by_game: Mapping[GameId, CardInputs],
    spec: ScoringSpec | None,
) -> RoundScorer | None:
    """The run's RoundScorer: each scoring set moved to its game's X
    device; None without a scoring spec.

    Inputs: scoring_sets (assemble_scoring_sets'), inputs_by_game
        (assemble_inputs'), spec (config.scoring).
    Output: RoundScorer or None.
    Side effects: copies the scoring sets to the device.
    Exceptions: ValueError as RoundScorer's checks.

    Example:
        >>> round_scorer_of(sets, inputs, config.scoring)
    """
    if spec is None:
        return None
    moved = {
        game: (
            scoring_set.moved_to(inputs_by_game[game].features.device)
            if game in inputs_by_game
            else scoring_set
        )
        for game, scoring_set in scoring_sets.items()
    }
    return RoundScorer(moved, inputs_by_game, spec)


def build_context_of(context: AssemblyContext) -> KindBuildContext:
    """The kinds' view of the run: shelf, holdout, sampler, temperature.

    Inputs: context. Output: KindBuildContext. Side effects: none.
    Exceptions: none.

    Example:
        >>> build_context_of(context).sampler.cards_per_group
        2
    """
    config = context.config
    return KindBuildContext(
        shelf=context.shelf,
        holdout=config.holdout,
        sampler=config.sampler,
        temperature=config.loss.temperature,
    )


def _scored_held_out_games(config: ResidentRunConfig) -> tuple[GameId, ...]:
    """Private helper - single consumer is assemble_structures: the
    scoring spec's scored_held_out_games, or () without a scoring spec
    (the None guard is its whole job).

    Inputs: config. Output: tuple of games, in the spec's order.
    Side effects: none. Exceptions: none.
    """
    return () if config.scoring is None else config.scoring.scored_held_out_games


def card_rows_of_game(context: AssemblyContext, game: GameId) -> CardRows:
    """game's row space under the run's holdout.

    Inputs: context, game. Output: CardRows.
    Side effects: opens the game's card snapshot through the shelf.
    Exceptions: as CardShelf.card_snapshot.

    Example:
        >>> card_rows_of_game(context, GameId.MTG).count
        28412
    """
    return card_rows_of(context.shelf.card_snapshot(game), context.config.holdout)


def assemble_card_inputs(rows: CardRows, context: AssemblyContext) -> CardInputs:
    """The game's X: build_card_inputs(rows, the shelf's lookup for the
    game, config.inputs, context.model, config.precision), on the model's
    device.

    Inputs: rows, context. Output: CardInputs.
    Side effects: as build_card_inputs; on CUDA, waits for the device to
        finish writing X (so the logged build time is the build's); logs
        the build time, the game's VariantTally, a warning per slot in
        slots_mostly_canonical(), and a warning when no recipe is
        canonical.
    Exceptions: as build_card_inputs.

    Example:
        >>> assemble_card_inputs(rows, context).features.shape
        torch.Size([28412, 4, 768])
    """
    config = context.config
    lookup = context.shelf.card_lookup([rows.game])
    started = time.perf_counter()
    result = build_card_inputs(
        rows, lookup, config.inputs, context.model, config.precision
    )
    # The X write is the device's: wait for it, so the time is the build's
    if result.features.is_cuda:
        torch.cuda.synchronize(result.features.device)
    seconds = time.perf_counter() - started
    texts = result.tally.cards * config.inputs.count
    _logger.info(
        "%s X built: %d cards x %d variants in %.1f s (%.0f texts/s)",
        rows.game.value,
        result.tally.cards,
        config.inputs.count,
        seconds,
        texts / seconds if seconds else 0.0,
    )
    _log_variant_tally(result)
    return result


def _log_scoring_set(scoring_set: GameScoringSet) -> None:
    """Private helper - single consumer is assemble_scoring_sets. One
    line: decks, deck members, population and labelled rows.
    Inputs: scoring_set. Output: none. Side effects: logs.
    Exceptions: none."""
    decks = scoring_set.decks
    labelled = ", ".join(
        f"{column.grouping} {len(rows)}"
        for column, rows in zip(scoring_set.labels, scoring_set.labelled_rows)
    )
    _logger.info(
        "%s scoring set (test): %s, %d population rows%s",
        scoring_set.game.value,
        (
            "no decks"
            if decks is None
            else f"{decks.deck_count} decks, " f"{decks.member_count} members"
        ),
        len(scoring_set.population_rows),
        f", labelled: {labelled}" if labelled else "",
    )


def _log_variant_tally(inputs: CardInputs) -> None:
    """Private helper - single consumer is assemble_card_inputs. One line
    per slot (texts equal to the canonical one, step failures), a warning
    per slot in slots_mostly_canonical(), and one when no recipe is
    canonical.

    Inputs: inputs. Output: none. Side effects: logs. Exceptions: none.
    """
    game, tally, spec = inputs.rows.game.value, inputs.tally, inputs.variant_spec
    for slot, recipe in enumerate(spec.recipes):
        _logger.info(
            "%s X slot %d (%s): %d/%d texts equal the canonical, %d step failures",
            game,
            slot,
            recipe.name,
            tally.equal_to_canonical[slot],
            tally.cards,
            tally.step_failures[slot],
        )
    for slot in inputs.slots_mostly_canonical():
        _logger.warning(
            "%s X slot %d (%s) is mostly the canonical text: its steps change "
            "little on this game",
            game,
            slot,
            spec.recipes[slot].name,
        )
    if spec.canonical_slot is None:
        _logger.warning(
            "%s X has no canonical slot: no texts compare to what evaluation sees",
            game,
        )


def _coverage_by_game(
    rows_by_game: dict[GameId, CardRows],
    data_by_game: dict[GameId, list[DataKindStructures]],
    deferred: list[tuple[int, SourceSpec, DerivedKind]],
) -> dict[GameId, GameCoverage]:
    """Private helper - single consumer is assemble_structures:
    coverage_of(rows, that game's DATA structures, or none) for each game
    a deferred source names, once each.

    Inputs: rows_by_game, data_by_game, deferred.
    Output: game -> GameCoverage (only the deferred sources' games).
    Side effects: none. Exceptions: as coverage_of.
    """
    result: dict[GameId, GameCoverage] = {}
    for _, source, _ in deferred:
        if source.game not in result:
            result[source.game] = coverage_of(
                rows_by_game[source.game], data_by_game.get(source.game, [])
            )
    return result


def _require_both_splits(item: SourceStructures) -> None:
    """Private helper - single consumer is assemble_inputs: SplitPositives
    over item's TRAIN and TEST structures, under the source's name, for its
    refusal of an empty split (result discarded).

    Inputs: item. Output: none. Side effects: none.
    Exceptions: ValueError "<source>: the test structures have no group
        left ...".
    """
    construct_at(item.source.name, lambda: SplitPositives(item.train, item.test))


def _timed(source: SourceSpec, build_structures: Callable[[], T]) -> T:
    """Private helper - consumer is assemble_structures (both stages):
    build_structures(), logging the source's structure build time.

    Inputs: source, build_structures (zero-argument). Output: its result.
    Side effects: one log line.
    Exceptions: whatever build_structures raises.
    """
    started = time.perf_counter()
    result = build_structures()
    _logger.info(
        "%s structures built in %.1f s", source.name, time.perf_counter() - started
    )
    return result
