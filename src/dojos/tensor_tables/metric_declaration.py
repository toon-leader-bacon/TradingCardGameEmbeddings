"""MetricDeclaration: one metric source's columns as a resident dojo's
examples (inputs, label, split rule, anchor), checked when constructed.

Adding a metric is a declaration, not code (README). Inputs refer to each
other by name (PickIndexLabel.options, DeckColumn.excluding, ByDeck.input).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByDeck,
    ByRow,
    CardColumn,
    CardListColumn,
    DeckColumn,
    DropExample,
    InputColumn,
    LabelColumn,
    PickIndexLabel,
    SplitRule,
)
from src.schema.game_id import GameId


@dataclass(frozen=True)
class MetricSourceSpec:
    """A metric parquet file and how its rows name their game.

    path: the file. game: its one game, or None when game_column names
        each row's game (a multi-game file). game_column: set exactly
        when game is None.
    """

    path: Path
    game: GameId | None
    game_column: str | None = None

    def __post_init__(self) -> None:
        """Refuse both or neither of game and game_column.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        if (self.game is None) == (self.game_column is None):
            raise ValueError(
                f"metric source {self.path}: set exactly one of game and game_column"
            )


@dataclass(frozen=True)
class MetricDeclaration:
    """One metric dojo's examples.

    name: the dojo's catalog name (also its table store entry).
    source: the metric file. inputs: its named inputs.
    label: what each example predicts. split_rule: how its examples
        split. anchor: the input naming the card each example is about
        (a CardColumn input with DropExample, or the options input of a
        PickIndexLabel: the picked option); None for deck-shaped examples.
        A declaration that predicts a card (a pick, or a deck's excluded
        card) must name that card's input as its anchor.
    """

    name: str
    source: MetricSourceSpec
    inputs: tuple[InputColumn, ...]
    label: LabelColumn
    split_rule: SplitRule
    anchor: str | None

    def __post_init__(self) -> None:
        """Refuse a declaration the Tensorizer could not honour.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the declaration and the rule: no
            inputs or repeated names; a reference (excluding, options,
            ByDeck.input, the anchor) naming no input of the right kind;
            an anchor without DropExample; a pick or excluded card that
            is not the anchor; the tier rule (an anchor with
            ByRow; ByCardTier without an anchor; ByCardTier with a
            skippable pick, whose skips have no anchor).
        """
        names = [column.name for column in self.inputs]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{self.name}: input names must be non-empty and distinct")
        by_name = {column.name: column for column in self.inputs}

        # References between inputs
        for column in self.inputs:
            if isinstance(column.encoder, DeckColumn) and column.encoder.excluding:
                _require_kind(self.name, by_name, column.encoder.excluding, CardColumn)
        if isinstance(self.label, PickIndexLabel):
            _require_kind(self.name, by_name, self.label.options, CardListColumn)
        if isinstance(self.split_rule, ByDeck):
            _require_kind(self.name, by_name, self.split_rule.input, DeckColumn)

        # The anchor: the predicted card when there is one; the tier rule
        _require_target_anchor(self.name, self.anchor, self.label, self.inputs)
        if self.anchor is not None:
            self._require_anchor(by_name)
        _require_tier_rule(self.name, self.anchor, self.split_rule, self.label)

    def anchor_is_pick(self) -> bool:
        """Whether the anchor is the picked option (the PickIndexLabel's
        options input) rather than a card input.

        Inputs: none. Output: bool. Side effects: none. Exceptions: none.

        Example:
            >>> declaration.anchor_is_pick()
            False
        """
        return (
            isinstance(self.label, PickIndexLabel) and self.anchor == self.label.options
        )

    def deck_inputs(self) -> tuple[InputColumn, ...]:
        """The inputs with a DeckColumn encoder, in declaration order.

        Inputs: none. Output: tuple. Side effects: none. Exceptions: none.

        Example:
            >>> [column.name for column in declaration.deck_inputs()]
            ['deck']
        """
        return tuple(c for c in self.inputs if isinstance(c.encoder, DeckColumn))

    def fingerprint(self) -> str:
        """A stable digest of everything declared (its TableStamp's
        declaration field): sha256 of the declaration's repr, which the
        frozen dataclasses make deterministic.

        Inputs: none. Output: hex str. Side effects: none.
        Exceptions: none.

        Example:
            >>> declaration.fingerprint()[:12]
            '3f9a0c2be81d'
        """
        return hashlib.sha256(repr(self).encode()).hexdigest()

    def _require_anchor(self, by_name: dict[str, InputColumn]) -> None:
        """Raise unless the anchor is a DropExample CardColumn input, or
        the PickIndexLabel's options input.

        Private helper - single caller is __post_init__.
        Inputs: by_name. Output: none. Side effects: none.
        Exceptions: ValueError.
        """
        assert self.anchor is not None
        if self.anchor_is_pick():
            return
        _require_kind(self.name, by_name, self.anchor, CardColumn)
        if not isinstance(by_name[self.anchor].policy, DropExample):
            raise ValueError(
                f"{self.name}: anchor {self.anchor!r} must drop its example when "
                "unusable (DropExample)"
            )


def _require_kind(
    declaration: str,
    by_name: dict[str, InputColumn],
    name: str,
    kind: type[CardColumn] | type[CardListColumn] | type[DeckColumn],
) -> None:
    """Raise unless name is an input whose encoder is a kind.

    Private helper - callers are MetricDeclaration's checks.
    Inputs: declaration (for the message), by_name, name, kind.
    Output: none. Side effects: none. Exceptions: ValueError.
    """
    column = by_name.get(name)
    if column is None or not isinstance(column.encoder, kind):
        raise ValueError(f"{declaration}: {name!r} is not a {kind.__name__} input")


def _require_target_anchor(
    declaration: str,
    anchor: str | None,
    label: LabelColumn,
    inputs: tuple[InputColumn, ...],
) -> None:
    """Raise unless a declaration that predicts a card (a PickIndexLabel's
    options, a DeckColumn's excluded card) anchors on that card's input,
    so the tier rule holds for the answer.

    Private helper - single caller is MetricDeclaration.__post_init__.
    Inputs: declaration, anchor, label, inputs. Output: none.
    Side effects: none. Exceptions: ValueError.
    """
    targets = {
        column.encoder.excluding
        for column in inputs
        if isinstance(column.encoder, DeckColumn) and column.encoder.excluding
    }
    if isinstance(label, PickIndexLabel):
        targets.add(label.options)
    if targets and anchor not in targets:
        raise ValueError(
            f"{declaration}: the predicted card is the example's subject, so the "
            f"anchor must be one of {sorted(targets)}, not {anchor!r}"
        )


def _require_tier_rule(
    declaration: str, anchor: str | None, rule: SplitRule, label: LabelColumn
) -> None:
    """Raise unless the anchor and split rule obey the tier rule: an
    anchor splits ByCardTier or grouped (ByDeck, ByGroupColumn), never
    ByRow; ByCardTier needs an anchor and no skippable pick.

    Private helper - single caller is MetricDeclaration.__post_init__.
    Inputs: declaration, anchor, rule, label. Output: none.
    Side effects: none. Exceptions: ValueError.
    """
    if anchor is not None and isinstance(rule, ByRow):
        raise ValueError(
            f"{declaration}: an anchored declaration splits by its anchor's tier "
            "(ByCardTier) or by groups, never ByRow"
        )
    if isinstance(rule, ByCardTier):
        if anchor is None:
            raise ValueError(f"{declaration}: ByCardTier needs an anchor")
        if isinstance(label, PickIndexLabel) and label.can_skip:
            raise ValueError(
                f"{declaration}: a skippable pick has no anchor card to split by; "
                "split by a group column"
            )
