"""Card usability on one split, each input's MissingCardPolicy, and the
tier rule: one game and split's examples in, the usable ones out.

A card reference is unusable when it is unknown (no card row) or hidden
(its tier is not visible to the split); an anchor is also refused when
off-tier (known, but not of the split's own tier: no TRAIN card is ever a
VALIDATION or TEST example's subject). The input's policy then decides:
DropExample drops the example, DropCard removes the card from its list,
Placeholder puts the game's Unknown sentinel row in its place. Then
max_missing_fraction (unusable share of the raw list) and min_cards
(usable cards) drop examples. A deck's hidden entries stay in the deck
table (each split sees a prefix): its counts come from the table's
visible counts, and Placeholder or DropCard is applied when the dojo
builds its order.

Stages run in order (the anchor, then each input in declaration order)
and each counts only the examples still alive, so an example is counted
as dropped by exactly one stage.
"""

from dataclasses import dataclass
from typing import Mapping, NamedTuple

import numpy as np

from src.dojos.tensor_tables.card_row_index import UNKNOWN_ROW
from src.dojos.tensor_tables.columns import (
    DropCard,
    DropExample,
    InputColumn,
    MissingCardPolicy,
    Placeholder,
    PickIndexLabel,
)
from src.dojos.tensor_tables.card_tiers import UNKNOWN_RANK
from src.dojos.tensor_tables.deck_table import DeckTable
from src.dojos.tensor_tables.input_tables import (
    CardInputTable,
    CardListInputTable,
    DeckInputTable,
    ExampleLabels,
    InputTable,
)
from src.dojos.tensor_tables.label_encoding import SKIP_INDEX
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration
from src.dojos.tensor_tables.split_tables import NO_COUNTS, InputCounts
from src.schema.holdout import TIER_ORDER, HoldoutSpec, own_tier
from src.schema.splits import Split


@dataclass(frozen=True, eq=False)
class UsabilityContext:
    """One game and split's view of the cards.

    split: the examples' split. tier_ranks: uint8 [card rows], each card
        row's tier rank (UNKNOWN_RANK for the sentinel).
    visible: bool [UNKNOWN_RANK + 1], which ranks the split sees.
    own_rank: the split's own tier rank (an anchor's must equal it).
    unknown_row: the game's Unknown sentinel row (Placeholder's card).
    deck_table: the game's deck table of the metric's box, or None.
    """

    split: Split
    tier_ranks: np.ndarray
    visible: np.ndarray
    own_rank: int
    unknown_row: int
    deck_table: DeckTable | None

    @classmethod
    def of(
        cls,
        split: Split,
        tier_ranks: np.ndarray,
        holdout: HoldoutSpec,
        unknown_row: int,
        deck_table: DeckTable | None,
    ) -> "UsabilityContext":
        """The context of split under holdout's visible tiers.

        Inputs: split, tier_ranks (the game's), holdout, unknown_row,
            deck_table.
        Output: UsabilityContext. Side effects: none. Exceptions: none.

        Example:
            >>> UsabilityContext.of(Split.TRAIN, ranks, holdout, 5, None).own_rank
            0
        """
        visible = np.zeros(UNKNOWN_RANK + 1, dtype=bool)
        for tier in holdout.visible_tiers(split):
            visible[TIER_ORDER.index(tier)] = True
        own_rank = TIER_ORDER.index(own_tier(split))
        return cls(split, tier_ranks, visible, own_rank, unknown_row, deck_table)


class UsableExamples(NamedTuple):
    """One game and split's usable examples.

    inputs: by name, the policies applied. labels: pick indices moved
        past dropped options. counts: per input, its InputCounts.
    """

    inputs: dict[str, InputTable]
    labels: ExampleLabels
    counts: dict[str, InputCounts]

    @property
    def example_count(self) -> int:
        """Examples. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> usable.example_count
            812
        """
        return len(self.labels.values)


def usable_examples(
    declaration: MetricDeclaration,
    inputs: Mapping[str, InputTable],
    labels: ExampleLabels,
    context: UsabilityContext,
) -> UsableExamples:
    """The examples of one game and split that survive the tier rule and
    every input's policy, with their inputs and labels.

    Inputs: declaration; inputs (by name, one row per example, as
        encoded); labels (pick values index the raw options); context.
    Output: UsableExamples. Side effects: none. Exceptions: none.

    Example:
        >>> usable_examples(declaration, inputs, labels, context).example_count
        812
    """
    alive = np.ones(len(labels.values), dtype=bool)
    counts = {column.name: NO_COUNTS for column in declaration.inputs}
    tables = dict(inputs)
    entry_keeps: dict[str, np.ndarray] = {}

    # The tier rule first: an anchor of another tier is no subject here
    if declaration.anchor is not None:
        anchor_rows = anchor_rows_of(declaration, inputs, labels)
        on_tier = anchor_on_tier(anchor_rows, context)
        counts[declaration.anchor] = _anchor_counts(alive, on_tier)
        alive &= on_tier

    # Each input's policy, counted over the examples still alive
    for column in declaration.inputs:
        outcome = _input_outcome(column, inputs[column.name], context, alive)
        tables[column.name] = outcome.table
        counts[column.name] = counts[column.name].plus(outcome.counts)
        if outcome.entry_keep is not None:
            entry_keeps[column.name] = outcome.entry_keep
        alive &= outcome.keep

    # Picks follow their options (its drops are the options' stage's)
    labels, moved_alive = _moved_picks(
        declaration, inputs, tables, entry_keeps, labels, alive
    )
    if isinstance(declaration.label, PickIndexLabel):
        dropped = int(np.count_nonzero(alive & ~moved_alive))
        options = declaration.label.options
        counts[options] = counts[options].plus(InputCounts(0, 0, 0, 0, dropped))
    alive = moved_alive
    chosen = np.flatnonzero(alive)
    return UsableExamples(
        {name: table.gathered(chosen) for name, table in tables.items()},
        labels.gathered(chosen),
        counts,
    )


def anchor_on_tier(anchor_rows: np.ndarray, context: UsabilityContext) -> np.ndarray:
    """Which examples pass the tier rule: no anchor (a skipped pick), an
    unknown anchor (its input's policy drops it), or an anchor of the
    split's own tier.

    Inputs: anchor_rows (int32 [n]: UNKNOWN_ROW for unknown, NO_ANCHOR
        for none), context.
    Output: bool [n]. Side effects: none. Exceptions: none.

    Example:
        >>> anchor_on_tier(np.array([4, -1]), context)
        array([ True,  True])
    """
    ranks = ranks_of(anchor_rows, context.tier_ranks)
    return (anchor_rows < 0) | (ranks == context.own_rank)


def card_status(
    rows: np.ndarray, context: UsabilityContext
) -> tuple[np.ndarray, np.ndarray]:
    """Each card reference's unknown and hidden flags on the split.

    Inputs: rows (int32 [n], UNKNOWN_ROW for unknown), context.
    Output: (unknown bool [n], hidden bool [n]; never both).
    Side effects: none. Exceptions: none.

    Example:
        >>> card_status(np.array([4, -1]), context)
        (array([False,  True]), array([False, False]))
    """
    unknown = rows < 0
    hidden = ~unknown & ~context.visible[ranks_of(rows, context.tier_ranks)]
    return unknown, hidden


# anchor_rows' value for an example without an anchor (a skipped pick)
NO_ANCHOR = -2


class _Outcome(NamedTuple):
    """One input's policy on one split: its table after the policy, the
    examples it lets through, its counts over the alive examples, and a
    DropCard list's kept entries (else None)."""

    table: InputTable
    keep: np.ndarray
    counts: InputCounts
    entry_keep: np.ndarray | None


class _PolicyRule(NamedTuple):
    """What a policy does: drop an example with any unusable card, remove
    unusable cards from lists, or replace them with the sentinel."""

    drops_on_any: bool
    removes: bool
    replaces: bool


def _rule_of(policy: MissingCardPolicy) -> _PolicyRule:
    """policy's rule (the one place the policy variant is matched).

    Private helper - callers are the _input_outcome shapes.
    Inputs: policy. Output: _PolicyRule. Side effects: none.
    Exceptions: none.
    """
    match policy:
        case DropExample():
            return _PolicyRule(drops_on_any=True, removes=False, replaces=False)
        case DropCard():
            return _PolicyRule(drops_on_any=False, removes=True, replaces=False)
        case Placeholder():
            return _PolicyRule(drops_on_any=False, removes=False, replaces=True)


def _input_outcome(
    column: InputColumn, table: InputTable, context: UsabilityContext, alive: np.ndarray
) -> _Outcome:
    """column's policy on its table (the one place the table variant is
    matched here).

    Private helper - single caller is usable_examples.
    Inputs: column, table, context, alive (bool [n]). Output: _Outcome.
    Side effects: none. Exceptions: none.
    """
    match table:
        case CardInputTable():
            lists = CardListInputTable(
                table.card_rows, np.arange(table.count + 1), None
            )
            outcome = _list_outcome(column, lists, context, alive)
            assert isinstance(outcome.table, CardListInputTable)
            return outcome._replace(
                table=CardInputTable(outcome.table.card_rows), entry_keep=None
            )
        case CardListInputTable():
            return _list_outcome(column, table, context, alive)
        case DeckInputTable():
            return _deck_outcome(column, table, context, alive)


def _list_outcome(
    column: InputColumn,
    lists: CardListInputTable,
    context: UsabilityContext,
    alive: np.ndarray,
) -> _Outcome:
    """A card list's policy per entry, then its thresholds (a single card
    is a list of one).

    Private helper - single caller is _input_outcome.
    Inputs: column, lists, context, alive. Output: _Outcome.
    Side effects: none. Exceptions: none.
    """
    rule = _rule_of(column.policy)
    owners = lists.list_of_entries()
    unknown, hidden = card_status(lists.card_rows, context)
    unusable = unknown | hidden
    unusable_per_list = np.bincount(owners[unusable], minlength=lists.count)
    keep = _kept_by_counts(column, rule, lists.lengths(), unusable_per_list)

    # The policy's action on the unusable entries
    table = lists
    entry_keep = None
    if rule.removes:
        entry_keep = ~unusable
        table = lists.kept(entry_keep)
    elif rule.replaces:
        table = lists.with_rows(
            np.where(unusable, context.unknown_row, lists.card_rows).astype(np.int32)
        )

    # Counted over the alive examples' entries
    live = alive[owners]
    counts = InputCounts(
        usable=int(np.count_nonzero(live & ~unusable)),
        unknown=int(np.count_nonzero(live & unknown)),
        hidden=int(np.count_nonzero(live & hidden)),
        off_tier=0,
        examples_dropped=int(np.count_nonzero(alive & ~keep)),
    )
    return _Outcome(table, keep, counts, entry_keep)


def _deck_outcome(
    column: InputColumn,
    decks: DeckInputTable,
    context: UsabilityContext,
    alive: np.ndarray,
) -> _Outcome:
    """A deck: an unknown deck drops (counted as one unknown); hidden
    entries are those past the split's visible prefix; the thresholds
    read the visible counts. The excluded card is kept only when usable;
    always-included cards keep their usable entries.

    Private helper - single caller is _input_outcome.
    Inputs: column, decks, context, alive. Output: _Outcome.
    Side effects: none. Exceptions: ValueError without a deck table.
    """
    table = context.deck_table
    if table is None:
        raise ValueError(f"deck input {column.name!r} needs its deck table")
    known = decks.deck_ids >= 0
    ids = np.where(known, decks.deck_ids, 0)

    # Each deck's length and its hidden entries on this split
    lengths = np.where(known, np.diff(table.host_offsets)[ids], 0)
    visible = np.where(known, table.host_visible_counts[context.split][ids], 0)
    hidden = lengths - visible
    keep = known & _kept_by_counts(column, _rule_of(column.policy), lengths, hidden)

    # The excluded card only when usable; extra cards only usable ones
    excluded = decks.excluded_rows
    if excluded is not None:
        unknown, hidden_card = card_status(excluded, context)
        excluded = np.where(unknown | hidden_card, UNKNOWN_ROW, excluded).astype(
            np.int32
        )
    extra = decks.extra
    extra_unknown = extra_hidden = 0
    if extra is not None:
        unknown_extra, hidden_extra = card_status(extra.card_rows, context)
        live_extra = alive[extra.list_of_entries()]
        extra_unknown = int(np.count_nonzero(live_extra & unknown_extra))
        extra_hidden = int(np.count_nonzero(live_extra & hidden_extra))
        extra = extra.kept(~(unknown_extra | hidden_extra))

    counts = InputCounts(
        usable=int(visible[alive].sum()),
        unknown=int(np.count_nonzero(alive & ~known)) + extra_unknown,
        hidden=int(hidden[alive].sum()) + extra_hidden,
        off_tier=0,
        examples_dropped=int(np.count_nonzero(alive & ~keep)),
    )
    return _Outcome(DeckInputTable(decks.deck_ids, excluded, extra), keep, counts, None)


def _kept_by_counts(
    column: InputColumn, rule: _PolicyRule, lengths: np.ndarray, unusable: np.ndarray
) -> np.ndarray:
    """Which examples survive the rule's drop and the thresholds, from
    each example's raw length and unusable count.

    Private helper - callers are _list_outcome and _deck_outcome.
    Inputs: column (thresholds), rule, lengths, unusable (int [n]).
    Output: bool [n]. Side effects: none. Exceptions: none.
    """
    usable = lengths - unusable
    with np.errstate(divide="ignore", invalid="ignore"):
        missing = np.where(lengths > 0, unusable / np.maximum(lengths, 1), 0.0)
    result = (missing <= column.max_missing_fraction) & (usable >= column.min_cards)
    if rule.drops_on_any:
        result &= unusable == 0
    return result


def anchor_rows_of(
    declaration: MetricDeclaration,
    inputs: Mapping[str, InputTable],
    labels: ExampleLabels,
) -> np.ndarray:
    """Each example's anchor card row: its anchor input's card, or the
    picked option (NO_ANCHOR for a skip).

    Inputs: declaration (with an anchor), inputs (as encoded), labels
        (pick values index the raw options).
    Output: int32 [n]. Side effects: none. Exceptions: none.

    Example:
        >>> anchor_rows_of(declaration, inputs, labels)
        array([812,  -2], dtype=int32)
    """
    assert declaration.anchor is not None
    table = inputs[declaration.anchor]
    if isinstance(table, CardInputTable):
        return table.card_rows
    assert isinstance(table, CardListInputTable)
    picks = labels.values.astype(np.int64)
    places = table.offsets[:-1] + np.maximum(picks, 0)
    rows = table.card_rows[np.minimum(places, max(len(table.card_rows) - 1, 0))]
    return np.where(picks >= 0, rows, NO_ANCHOR).astype(np.int32)


def _anchor_counts(alive: np.ndarray, on_tier: np.ndarray) -> InputCounts:
    """The tier rule's counts: off-tier anchors among the alive examples.

    Private helper - single caller is usable_examples.
    Inputs: alive, on_tier. Output: InputCounts. Side effects: none.
    Exceptions: none.
    """
    off_tier = int(np.count_nonzero(alive & ~on_tier))
    return InputCounts(0, 0, 0, off_tier, off_tier)


def _moved_picks(
    declaration: MetricDeclaration,
    raw_inputs: Mapping[str, InputTable],
    tables: Mapping[str, InputTable],
    entry_keeps: Mapping[str, np.ndarray],
    labels: ExampleLabels,
    alive: np.ndarray,
) -> tuple[ExampleLabels, np.ndarray]:
    """For a pick label: each pick index moved to its option's place
    after the options' policy (an example whose picked option was removed
    is dropped), a skip set to the option count, and min_options checked
    again. Other labels pass through.

    Private helper - single caller is usable_examples.
    Inputs: declaration, raw_inputs, tables (after the policies),
        entry_keeps (DropCard lists' kept entries), labels, alive.
    Output: (labels, alive). Side effects: none. Exceptions: none.
    """
    label = declaration.label
    if not isinstance(label, PickIndexLabel):
        return labels, alive
    raw = raw_inputs[label.options]
    options = tables[label.options]
    assert isinstance(raw, CardListInputTable) and isinstance(
        options, CardListInputTable
    )
    picks = labels.values.astype(np.int64)
    picked = raw.offsets[:-1] + np.maximum(picks, 0)

    # Each raw entry's place in its list after the policy
    moved = np.where(picks >= 0, picks, 0)
    kept_entry = np.ones(len(picks), dtype=bool)
    entry_keep = entry_keeps.get(label.options)
    if entry_keep is not None and len(entry_keep):
        new_places = np.cumsum(entry_keep) - 1 - options.offsets[raw.list_of_entries()]
        safe = np.minimum(picked, len(entry_keep) - 1)
        moved = np.where(picks >= 0, new_places[safe], 0)
        kept_entry = (picks < 0) | entry_keep[safe]

    values = np.where(picks == SKIP_INDEX, options.lengths(), moved)
    alive = alive & kept_entry & (options.lengths() >= label.min_options)
    return ExampleLabels(values.astype(np.int64), labels.mask), alive


def ranks_of(rows: np.ndarray, tier_ranks: np.ndarray) -> np.ndarray:
    """Each card row's tier rank, UNKNOWN_RANK for a negative row (an
    unknown card, no anchor).

    Inputs: rows (int32 [n]), tier_ranks (the game's, uint8 [card rows]).
    Output: uint8 [n]. Side effects: none. Exceptions: none.

    Example:
        >>> ranks_of(np.array([3, -1]), tier_ranks)
        array([0, 3], dtype=uint8)
    """
    safe = np.where(rows >= 0, rows, 0)
    return np.where(rows >= 0, tier_ranks[safe], UNKNOWN_RANK).astype(np.uint8)
