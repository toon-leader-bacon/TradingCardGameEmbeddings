"""Assembly: a ResidentRunConfig -> the trainer's BatchSources, in the
order that fails cheaply first.

1. CardRows, once per game a source names.
2. Every source's TRAIN and TEST structures, on the CPU (teacher-neighbour
   sources load and check their teachers first: require_split_teachers,
   require_teacher_matches). Each kind's own invariants (a KL source's
   covered-only lists and targets) are checked here, by DeckStructures
   and NeighbourStructures. Structures may still be empty, so --check can
   report them (structure_counts) before anything is refused.
3. Every source's structures as SplitPositives, still on the CPU:
   SplitPositives refuses an empty split (named with the source), before
   any X is built.
4. X, once per game, however many sources the game has.
5. One GroupSource per source, everything moved to the config's device.
   The source's kind is matched once (DeckStructures |
   NeighbourStructures), which picks its sampler and loss; past that the
   trainer sees only BatchSource.
"""

import logging
import time
from dataclasses import dataclass

import torch

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.teacher.teacher_checks import require_split_teachers, require_teacher_matches
from src.training.common.card_shelf import CardShelf
from src.training.common.config_parsing.config_section import construct_at
from src.training.common.teacher_assembly import teachers_for
from src.training.resident_training.batch_source import BatchSource, GroupSource
from src.training.resident_training.card_inputs import CardInputs, build_card_inputs
from src.training.resident_training.card_rows import CardRows, card_rows_of
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.losses import (
    BatchLoss,
    InfoNceLoss,
    TeacherKlLoss,
)
from src.training.resident_training.positive_groups import (
    DeckGroups,
    NeighbourLists,
    build_deck_groups,
    build_neighbour_lists,
)
from src.training.resident_training.resident_config import (
    DeckPositives,
    LossKind,
    NeighbourPositives,
    ResidentRunConfig,
    SourceSpec,
)
from src.training.resident_training.sampling import DeckSampler, NeighbourSampler
from src.training.resident_training.target_table import (
    TargetTables,
    build_target_table,
)

_logger = logging.getLogger(__name__)

# The splits a source trains (TRAIN) and is scored on (TEST)
_SOURCE_SPLITS = (Split.TRAIN, Split.TEST)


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


@dataclass(frozen=True, eq=False)
class DeckStructures:
    """A deck source's structures, on the CPU, possibly empty.

    source: the SourceSpec (its positives is DeckPositives).
    train, test: the split's DeckGroups at min_members = k.
    """

    source: SourceSpec
    train: DeckGroups
    test: DeckGroups

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless source.positives is DeckPositives
            and train/test are the TRAIN/TEST splits."""
        if not isinstance(self.source.positives, DeckPositives):
            raise ValueError(f"{self.source.name}: not a deck source")
        _require_source_splits(self.source, self.train, self.test)

    def split_positives(self) -> "SplitPositives[DeckGroups]":
        """train and test as SplitPositives, on the CPU; its refusal of an
        empty split carries the source's name.

        Inputs: none. Output: SplitPositives[DeckGroups]. Side effects: none.
        Exceptions: ValueError "<source>: the test structures have no
            group left ...".

        Example:
            >>> item.split_positives().train.group_count
            41200
        """
        return construct_at(
            self.source.name, lambda: SplitPositives(self.train, self.test)
        )


@dataclass(frozen=True, eq=False)
class NeighbourStructures:
    """A teacher-neighbour source's structures, on the CPU, possibly empty.

    source: the SourceSpec. positives: its NeighbourPositives (narrowed
        once, by assemble_structures' match).
    train, test: the split's NeighbourLists at min_neighbours = k - 1,
        covered-only when positives.loss is TEACHER_KL.
    targets: TRAIN and TEST TargetTables for TEACHER_KL, else None.
    """

    source: SourceSpec
    positives: NeighbourPositives
    train: NeighbourLists
    test: NeighbourLists
    targets: TargetTables | None

    def __post_init__(self) -> None:
        """The kind's invariants, on the CPU, before any X is built.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless positives is source.positives,
            train/test are the TRAIN/TEST splits, and: under TEACHER_KL
            both lists are covered_only and targets holds TRAIN and TEST;
            under INFO_NCE targets is None.
        """
        source, positives = self.source, self.positives
        if positives is not source.positives:
            raise ValueError(f"{source.name}: positives must be the source's own")
        _require_source_splits(source, self.train, self.test)
        if positives.loss is LossKind.INFO_NCE:
            if self.targets is not None:
                raise ValueError(f"{source.name}: InfoNCE takes no target tables")
            return
        # TEACHER_KL: every anchor and neighbour has a target vector
        uncovered = [
            lists.split.value
            for lists in (self.train, self.test)
            if not lists.covered_only
        ]
        if uncovered:
            raise ValueError(
                f"{source.name}: teacher_kl needs covered-only neighbour lists; "
                f"{uncovered} are not"
            )
        if self.targets is None or not all(
            split in self.targets for split in _SOURCE_SPLITS
        ):
            raise ValueError(
                f"{source.name}: teacher_kl needs TRAIN and TEST target tables"
            )

    def split_positives(self) -> "SplitPositives[NeighbourLists]":
        """train and test as SplitPositives, on the CPU; its refusal of an
        empty split carries the source's name.

        Inputs: none. Output: SplitPositives[NeighbourLists]. Side effects: none.
        Exceptions: ValueError "<source>: the test structures have no
            group left ...".

        Example:
            >>> item.split_positives().train.group_count
            41200
        """
        return construct_at(
            self.source.name, lambda: SplitPositives(self.train, self.test)
        )


SourceStructures = DeckStructures | NeighbourStructures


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
    config's source order."""

    rows_by_game: dict[GameId, CardRows]
    structures: tuple[SourceStructures, ...]


def assemble_structures(context: AssemblyContext) -> AssembledStructures:
    """Steps 1 and 2: rows per game, then every source's structures. No X
    is built and nothing is refused for being empty yet.

    Inputs: context.
    Output: AssembledStructures (CPU tensors).
    Side effects: opens card and deck snapshots, deck split indexes and
        teachers through the shelf (may build and cache split indexes and
        teachers).
    Exceptions: ValueError from the teacher checks or the builders;
        whatever the shelf raises for missing or stale data.

    Example:
        >>> structures = assemble_structures(AssemblyContext(shelf, config, model))
        >>> [s.source.name for s in structures.structures]
        ['mtg.teacher_neighbours', 'mtg.decks']
    """
    config = context.config

    # Step 1: one row space per game, from its card snapshot
    rows_by_game = {game: card_rows_of_game(context, game) for game in config.games}

    # Step 2: each source's structures; the kind is matched once, here
    result: list[SourceStructures] = []
    for source in config.sources:
        rows = rows_by_game[source.game]
        started = time.perf_counter()
        match source.positives:
            case DeckPositives():
                result.append(assemble_deck_structures(source, rows, context))
            case NeighbourPositives() as positives:
                result.append(
                    assemble_neighbour_structures(source, rows, context, positives)
                )
        _logger.info(
            "%s structures built in %.1f s", source.name, time.perf_counter() - started
        )
    return AssembledStructures(rows_by_game, tuple(result))


def structure_counts(structures: AssembledStructures) -> list[StructureCount]:
    """--check's report: kept, dropped and largest group (in cards) per
    source and split, read from host ints (no device work), the same way
    for either kind (group_count, dropped, max_cards_per_group).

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
    GroupSource per source on config.device.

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
    result: list[BatchSource] = []

    # Step 3: every source's SplitPositives refuses an empty split, on the
    # CPU, before any X is built
    for item in structures.structures:
        item.split_positives()

    # Step 4: X once per game
    inputs_by_game = {
        game: assemble_card_inputs(rows, context)
        for game, rows in structures.rows_by_game.items()
    }

    # Step 5: one GroupSource per source, its kind picking sampler and loss
    for item in structures.structures:
        inputs = inputs_by_game[item.source.game]
        match item:
            case DeckStructures():
                result.append(_deck_source(item, inputs, context))
            case NeighbourStructures():
                result.append(_neighbour_source(item, inputs, context))
    return result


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


def assemble_deck_structures(
    source: SourceSpec, rows: CardRows, context: AssemblyContext
) -> DeckStructures:
    """A deck source's TRAIN and TEST DeckGroups at min_members = k, from
    source.deck_box_path's snapshot and the run's deck split.

    Inputs: source (positives DeckPositives), rows (the game's), context.
    Output: DeckStructures on the CPU.
    Side effects: opens the deck snapshot and split index (shelf).
    Exceptions: as build_deck_groups and the shelf.

    Example:
        >>> assemble_deck_structures(source, rows, context).train.group_count
        41200
    """
    config = context.config
    snapshot = context.shelf.deck_snapshot(source.game, source.deck_box_path)
    split_index = context.shelf.deck_split_index(snapshot, config.holdout)
    k = config.sampler.cards_per_group
    train, test = (
        build_deck_groups(snapshot, split_index, rows, split, min_members=k)
        for split in _SOURCE_SPLITS
    )
    return DeckStructures(source, train, test)


def assemble_neighbour_structures(
    source: SourceSpec,
    rows: CardRows,
    context: AssemblyContext,
    positives: NeighbourPositives,
) -> NeighbourStructures:
    """A teacher-neighbour source's structures: its teachers (teachers_for,
    with source.deck_box_path), checked (require_split_teachers,
    require_teacher_matches against rows' snapshot and the holdout), then
    TRAIN and TEST NeighbourLists at min_neighbours = k - 1, covered-only
    and with TargetTables when positives.loss is TEACHER_KL.

    Inputs: source, rows, context, positives (source.positives, narrowed
        by the caller's match).
    Output: NeighbourStructures on the CPU.
    Side effects: loads or builds the teachers (teachers_for).
    Exceptions: ValueError from the teacher checks or the builders.

    Example:
        >>> assemble_neighbour_structures(source, rows, context, positives).targets is None
        True
    """
    config = context.config
    teachers = teachers_for(
        source.game,
        context.shelf,
        config.holdout,
        positives.teacher,
        source.deck_box_path,
    )

    # The teachers must be this game's, from these cards, under this holdout
    def require_matching_teachers() -> None:
        require_split_teachers(teachers)
        for split in _SOURCE_SPLITS:
            require_teacher_matches(
                teachers[split], source.game, rows.snapshot_stamp, config.holdout
            )

    construct_at(source.name, require_matching_teachers)

    # Stars of k cards; KL keeps only covered rows and builds their targets
    kl = positives.loss is LossKind.TEACHER_KL
    train, test = (
        build_neighbour_lists(
            teachers[split],
            rows,
            split,
            min_neighbours=config.sampler.cards_per_group - 1,
            require_covered=kl,
        )
        for split in _SOURCE_SPLITS
    )
    targets: TargetTables | None = None
    if kl:
        targets = {
            split: build_target_table(teachers[split], rows, split)
            for split in _SOURCE_SPLITS
        }
    return NeighbourStructures(source, positives, train, test, targets)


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


def _deck_source(
    item: DeckStructures, inputs: CardInputs, context: AssemblyContext
) -> GroupSource[DeckGroups]:
    """Private helper - single consumer is assemble_sources:
    item.split_positives() moved to the device, DeckSampler(
    config.sampler), InfoNceLoss(tau).

    Inputs: item, inputs (the game's X), context.
    Output: GroupSource[DeckGroups].
    Side effects: copies the structures to config.device.
    Exceptions: ValueError from GameTensors and GroupSource.
    """
    config = context.config
    positives = item.split_positives().moved_to(inputs.features.device)
    return GroupSource(
        name=item.source.name,
        weight=item.source.weight,
        tensors=GameTensors(inputs, positives),
        sampler=DeckSampler(config.sampler),
        batch_loss=InfoNceLoss(config.loss.temperature),
    )


def _neighbour_source(
    item: NeighbourStructures, inputs: CardInputs, context: AssemblyContext
) -> GroupSource[NeighbourLists]:
    """Private helper - single consumer is assemble_sources:
    item.split_positives() moved to the device, NeighbourSampler(config.sampler,
    weighted_neighbours), and InfoNceLoss(tau) or TeacherKlLoss(tau,
    item.targets moved to the device, the game's rows) by
    item.positives.loss (NeighbourStructures already checked the pairing).

    Inputs: item, inputs, context.
    Output: GroupSource[NeighbourLists].
    Side effects: copies the structures and targets to config.device.
    Exceptions: as _deck_source.
    """
    config, device = context.config, inputs.features.device
    positives = item.split_positives().moved_to(device)
    temperature = config.loss.temperature
    batch_loss: BatchLoss
    match item.positives.loss:
        case LossKind.INFO_NCE:
            batch_loss = InfoNceLoss(temperature)
        case LossKind.TEACHER_KL:
            # NeighbourStructures guaranteed both tables; TeacherKlLoss
            # checks them again against the game's rows
            targets = {
                split: table.moved_to(device)
                for split, table in (item.targets or {}).items()
            }
            batch_loss = TeacherKlLoss(temperature, targets, inputs.rows)
    return GroupSource(
        name=item.source.name,
        weight=item.source.weight,
        tensors=GameTensors(inputs, positives),
        sampler=NeighbourSampler(config.sampler, item.positives.weighted_neighbours),
        batch_loss=batch_loss,
    )


def _require_source_splits(
    source: SourceSpec,
    train: DeckGroups | NeighbourLists,
    test: DeckGroups | NeighbourLists,
) -> None:
    """Private helper - consumers are DeckStructures and
    NeighbourStructures' __post_init__.

    Inputs: source (for the message), train, test. Output: none.
    Side effects: none.
    Exceptions: ValueError unless train is TRAIN and test is TEST.
    """
    if train.split is not Split.TRAIN or test.split is not Split.TEST:
        raise ValueError(
            f"{source.name}: want TRAIN and TEST structures, got {train.split} "
            f"and {test.split}"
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
