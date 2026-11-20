"""CardRows: one game's row space, the single source of truth every
resident structure indexes.

A game's rows are its CardSnapshot's row order: deck snapshots already
index it, teacher rows are remapped to it once at load, and X has one row
per snapshot row. Each per-game structure carries the CardRows it was
built against, and structures built against different stamps are refused
where they meet.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping
from uuid import UUID

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HoldoutSpec, anchor_tier
from src.schema.splits import Split


@dataclass(frozen=True, eq=False)
class CardRows:
    """One game's card rows under one holdout.

    game: the snapshot's game.
    snapshot_stamp: the CardSnapshot's stamp; two structures match when
        their stamps are equal.
    card_uuids: row -> card's nocab_uuid (the sentinel row included).
    holdout: the run's HoldoutSpec.
    unknown_row: the sentinel's row; never visible, never sampled.
    visible: per Split, a read-only bool [n] array: the row's card tier is
        in holdout.visible_tiers(split); False at unknown_row. Computed
        once, by card_rows_of; held as a read-only mapping.
    anchored: per Split, a read-only bool [n] array: the row's card tier
        is anchor_tier(split), the tier a split's own groups start from
        (teacher-neighbour anchors, self-pair cards); False at
        unknown_row. Computed once, by card_rows_of, from the same tiers.
    """

    game: GameId
    snapshot_stamp: CardSnapshotStamp
    card_uuids: tuple[UUID, ...]
    holdout: HoldoutSpec
    unknown_row: int
    visible: Mapping[Split, np.ndarray]
    anchored: Mapping[Split, np.ndarray]

    def __post_init__(self) -> None:
        """Refuse a row space card_rows_of could not have made (checked
        once, here), then own visible and anchored: every mask copied and
        made non-writeable, held in a MappingProxyType, so neither a
        caller's array nor a view's base can change it later.

        Inputs: none. Output: none.
        Side effects: replaces visible and anchored with the frozen copies
            (via object.__setattr__); the caller's arrays are untouched.
        Exceptions: ValueError if either mapping's keys are not every
            Split, a mask is not bool [n], unknown_row is outside [0, n),
            or a mask is True at unknown_row.
        """
        count = len(self.card_uuids)
        if not 0 <= self.unknown_row < count:
            raise ValueError(
                f"{self.game.value} rows: unknown_row {self.unknown_row} is outside "
                f"[0, {count})"
            )
        # Check every mask of both mappings before touching any, then own them
        for name in ("visible", "anchored"):
            _require_split_masks(getattr(self, name), count, self.unknown_row, name)
        for name in ("visible", "anchored"):
            object.__setattr__(self, name, _frozen_masks(getattr(self, name)))

    @property
    def count(self) -> int:
        """n, the rows in the game (sentinel included). Inputs: none.
        Output: int. Side effects: none. Exceptions: none."""
        return len(self.card_uuids)

    def require_same_rows(self, other: "CardRows", what: str) -> None:
        """Refuse a structure built against another row space: another game,
        snapshot stamp, holdout, or other rows (the same object passes at
        once; otherwise the card ids are compared, once, at assembly). The
        one check every meeting point (GameTensors, GroupSource,
        TeacherKlLoss) calls.

        Inputs: other (the CardRows the other structure carries), what
            (names that structure in the message, e.g. "TEST deck groups").
        Output: none. Side effects: none.
        Exceptions: ValueError naming what and the field that differs.

        Example:
            >>> inputs.rows.require_same_rows(groups.rows, "TRAIN deck groups")
        """
        differences = (
            ("game", self.game, other.game),
            ("card snapshot", self.snapshot_stamp, other.snapshot_stamp),
            ("holdout", self.holdout, other.holdout),
        )
        for field_name, mine, theirs in differences:
            if mine != theirs:
                raise ValueError(
                    f"{what} were built against another {field_name} "
                    f"({theirs}) than {self.game.value}'s rows ({mine})"
                )
        if other is not self and other.card_uuids != self.card_uuids:
            raise ValueError(
                f"{what} were built against other {self.game.value} rows "
                f"({other.count} rows, not {self.count})"
            )


def card_rows_of(snapshot: CardSnapshot, holdout: HoldoutSpec) -> CardRows:
    """The row space of snapshot under holdout, with every split's
    visibility and anchor masks computed once.

    Inputs: snapshot (one game's CardSnapshot, from CardShelf), holdout
        (the run's).
    Output: CardRows.
    Side effects: none (one holdout.tier_of call per row).
    Exceptions: none expected.

    Example:
        >>> rows = card_rows_of(shelf.card_snapshot(GameId.MTG), config.holdout)
        >>> rows.visible[Split.TRAIN].sum() < rows.visible[Split.TEST].sum()
        True
    """
    game = snapshot.source_game

    # Each row's tier (the sentinel's tier is never read)
    tiers = [holdout.tier_of(uuid, game) for uuid in snapshot.card_uuids]

    # Per split: tier visible in that split's view, and tier anchoring the
    # split's own groups; sentinel off in both
    visible: dict[Split, np.ndarray] = {}
    anchored: dict[Split, np.ndarray] = {}
    for split in Split:
        visible[split] = _tier_mask(
            tiers, holdout.visible_tiers(split), snapshot.unknown_index
        )
        anchored[split] = _tier_mask(
            tiers, frozenset({anchor_tier(split)}), snapshot.unknown_index
        )

    return CardRows(
        game=game,
        snapshot_stamp=snapshot.stamp,
        card_uuids=tuple(snapshot.card_uuids),
        holdout=holdout,
        unknown_row=snapshot.unknown_index,
        visible=visible,
        anchored=anchored,
    )


def _tier_mask(
    tiers: list[CardTier], marked_tiers: frozenset[CardTier], unknown_row: int
) -> np.ndarray:
    """Private helper - single consumer is card_rows_of (for both the
    visibility and the anchor masks).

    Inputs: tiers (one per row), marked_tiers (the tiers to mark: a
        split's view, or its one anchor tier), unknown_row.
    Output: bool [n] array (CardRows freezes it), True where the row's
        tier is in marked_tiers, False at unknown_row.
    Side effects: none. Exceptions: none.
    """
    result = np.fromiter((tier in marked_tiers for tier in tiers), bool, len(tiers))
    result[unknown_row] = False
    return result


def _require_tier_mask(
    mask: np.ndarray, count: int, unknown_row: int, what: str
) -> None:
    """Private helper - single consumer is _require_split_masks: one
    visibility or anchor mask is a valid row mask.

    Inputs: mask, count (n), unknown_row, what (names the mask).
    Output: none. Side effects: none.
    Exceptions: ValueError if mask is not a bool [count] array or is True
        at unknown_row.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise ValueError(f"{what} must be a bool numpy array")
    if mask.shape != (count,):
        raise ValueError(f"{what} has shape {mask.shape}, want ({count},)")
    if mask[unknown_row]:
        raise ValueError(f"{what} is True at the sentinel row {unknown_row}")


def _require_split_masks(
    masks: Mapping[Split, np.ndarray], count: int, unknown_row: int, name: str
) -> None:
    """Private helper - single consumer is CardRows.__post_init__: masks
    holds every Split, each a valid mask (_require_tier_mask).

    Inputs: masks, count (n), unknown_row, name (the field, for the
        message).
    Output: none. Side effects: none.
    Exceptions: ValueError for a missing split or a bad mask.
    """
    if set(masks) != set(Split):
        raise ValueError(f"{name} must hold every split, got {sorted(masks)}")
    for split, mask in masks.items():
        _require_tier_mask(mask, count, unknown_row, f"{name} {split} mask")


def _frozen_masks(masks: Mapping[Split, np.ndarray]) -> Mapping[Split, np.ndarray]:
    """Private helper - single consumer is CardRows.__post_init__: owned,
    non-writeable copies in a read-only mapping.

    Inputs: masks (checked). Output: MappingProxyType of frozen copies.
    Side effects: none (the caller's arrays are untouched).
    Exceptions: none.
    """
    result: dict[Split, np.ndarray] = {}
    for split, mask in masks.items():
        owned = np.array(mask, dtype=bool, copy=True)
        owned.flags.writeable = False
        result[split] = owned
    return MappingProxyType(result)
