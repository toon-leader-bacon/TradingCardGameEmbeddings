"""NeighbourTables: a teacher neighbour dojo's own tables, per split, in
card snapshot rows, and how they are built from the run's teachers.

On split S (the teacher anchor rule, src/dojos/README.md):
- anchors are the confident rows of S's own teacher view whose card tier
  is S's own (holdout.own_tier), so no TRAIN card is ever a VALIDATION
  or TEST anchor;
- an anchor's neighbours are its teacher neighbours whose card tier S
  can see (holdout.visible_tiers(S)), in the teacher's order;
- with covered_only (teacher-KL), anchors and neighbours are limited to
  cards with a non-zero teacher vector, and targets holds each card
  row's teacher vector (zeros where the view lacks the card);
- an anchor left with fewer than min_neighbours (k - 1) neighbours is
  dropped.
A split without a teacher view (TEST is optional in TeacherViews) has
no anchors. Weights are the teacher cosines, floored at
NEIGHBOUR_WEIGHT_FLOOR so a weighted draw's log-weight is finite.

Stored in the run's TableStore (a StoredTable: one .npz file, read
whole, never memory-mapped), stamped by neighbour_stamp_of.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple

import numpy as np

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.snapshots.columns import UUID_WIDTH
from src.dojos.tensor_tables.card_row_index import UNKNOWN_ROW, CardRowIndex
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.schema.holdout import HoldoutSpec, own_tier
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_table import stamp_tag_of

# The smallest neighbour weight (a teacher cosine of 0 or below is raised
# to it)
NEIGHBOUR_WEIGHT_FLOOR = 1e-6

# Bumped when the tables' layout or meaning changes (rebuilds every entry)
NEIGHBOUR_TABLES_VERSION = 1


class NeighbourLists(NamedTuple):
    """One split's stars, host arrays.

    anchors: int64 [A], card rows, in the teacher's row order.
    offsets: int64 [A + 1]; anchor a's neighbours are
        members[offsets[a]:offsets[a + 1]] (never the anchor, distinct).
    members: int64 [m], card rows, cosine-descending within an anchor.
    weights: float32 [m], aligned with members.
    """

    anchors: np.ndarray
    offsets: np.ndarray
    members: np.ndarray
    weights: np.ndarray

    @property
    def max_neighbours(self) -> int:
        """The longest neighbour list (0 when there is no anchor).
        Inputs: none. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> lists.max_neighbours
            32
        """
        if len(self.anchors) == 0:
            return 0
        return int(np.diff(self.offsets).max())


@dataclass(frozen=True, eq=False)
class NeighbourTables:
    """Satisfies StoredTable: every split's NeighbourLists and, for
    teacher-KL, every split's target vectors.

    lists: Split -> NeighbourLists (every split present; empty lists for
        a split without a view).
    targets: Split -> float32 [card rows, D] (zeros where uncovered;
        [0, D] for a split without a view, which never draws), or None
        (InfoNCE).
    """

    lists: Mapping[Split, NeighbourLists]
    targets: Mapping[Split, np.ndarray] | None

    def save(self, path: Path) -> None:
        """Write every array to one .npz file at path.

        Inputs: path (a file path that does not exist yet).
        Output: none. Side effects: writes path.
        Exceptions: OSError.

        Example:
            >>> tables.save(staging / "table")
        """
        # Any: np.savez's **kwds stub would otherwise match allow_pickle
        arrays: dict[str, Any] = {}
        for split, lists in self.lists.items():
            for field, values in lists._asdict().items():
                arrays[f"{split.value}.{field}"] = values
        for split, targets in (self.targets or {}).items():
            arrays[f"{split.value}.targets"] = targets
        with path.open("wb") as file:
            np.savez(file, **arrays)

    @classmethod
    def load(cls, path: Path) -> "NeighbourTables":
        """Read a file save wrote (no pickle).

        Inputs: path. Output: NeighbourTables.
        Side effects: reads path whole.
        Exceptions: OSError; ValueError for a file of another layout.

        Example:
            >>> NeighbourTables.load(entry / "table").lists[Split.TRAIN].anchors.shape
            (7800,)
        """
        # Read every array whole (np.load raises ValueError on a bad file)
        with path.open("rb") as file, np.load(file, allow_pickle=False) as data:
            arrays = {name: np.array(data[name]) for name in data.files}

        # Every split's lists, and targets when TRAIN has them
        lists = {
            split: NeighbourLists(
                *(
                    _array_of(arrays, f"{split.value}.{field}")
                    for field in NeighbourLists._fields
                )
            )
            for split in Split
        }
        targets = None
        if f"{Split.TRAIN.value}.targets" in arrays:
            targets = {
                split: _array_of(arrays, f"{split.value}.targets") for split in Split
            }
        return cls(lists, targets)

    def card_rows_used(self, split: Split, card_count: int) -> np.ndarray:
        """The rows split's stars cover: anchors and neighbours.

        Inputs: split, card_count (the game's card rows).
        Output: bool [card_count]. Side effects: none. Exceptions: none.

        Example:
            >>> tables.card_rows_used(Split.TRAIN, 35000).sum()
            8120
        """
        lists = self.lists[split]
        result = np.zeros(card_count, dtype=bool)
        result[lists.anchors] = True
        result[lists.members] = True
        return result


def neighbour_tables_of(
    teachers: Mapping[Split, Teacher],
    card_snapshot: CardSnapshot,
    holdout: HoldoutSpec,
    min_neighbours: int,
    covered_only: bool,
) -> NeighbourTables:
    """Every split's stars (and targets with covered_only) under the
    anchor rule in the module docstring.

    Inputs: teachers (Split -> that split's view; TRAIN required, a
        missing split gets empty lists), card_snapshot (the game's, the
        run's), holdout, min_neighbours (k - 1 >= 1), covered_only.
    Output: NeighbourTables.
    Side effects: one tier lookup per card per split (tier_mask).
    Exceptions: ValueError if min_neighbours < 1, TRAIN has no teacher,
        a teacher is another game's or was built on another card
        snapshot, or names a card the snapshot lacks.

    Example:
        >>> neighbour_tables_of(teachers, cards, holdout, 1, False).targets is None
        True
    """
    result_lists: dict[Split, NeighbourLists] = {}
    result_targets: dict[Split, np.ndarray] = {}

    # Validate: TRAIN's view exists, every view is this game's, on these cards
    if min_neighbours < 1:
        raise ValueError(f"min_neighbours must be >= 1, got {min_neighbours}")
    _require_teachers_of(teachers, card_snapshot)

    # Each split's stars, from its own view (none without one)
    for split in Split:
        teacher = teachers.get(split)
        if teacher is None:
            result_lists[split] = _empty_lists()
            result_targets[split] = _empty_targets(teachers)
            continue
        placement = _card_rows_of_teacher(teacher, card_snapshot)

        # Which card rows may anchor, and which may be neighbours, on split
        may_anchor = card_snapshot.tier_mask(holdout, frozenset({own_tier(split)}))
        allowed = card_snapshot.tier_mask(holdout, holdout.visible_tiers(split))
        if covered_only:
            targets = _targets_of(teacher, placement, card_snapshot)
            covered = np.any(targets != 0, axis=1)
            may_anchor &= covered
            allowed &= covered
            result_targets[split] = targets
        result_lists[split] = _split_lists(
            teacher, placement, may_anchor, allowed, min_neighbours
        )
    return NeighbourTables(result_lists, result_targets if covered_only else None)


def neighbour_stamp_of(
    teachers: Mapping[Split, Teacher],
    card_snapshot: CardSnapshot,
    holdout: HoldoutSpec,
    declaration: str,
) -> TableStamp:
    """The stamp of the tables neighbour_tables_of builds from these
    inputs: each view's teacher stamp and neighbour rule as the source
    version, the card snapshot's stamp, no deck snapshot (the teacher's
    deck snapshot is in its stamp), the holdout, the build's settings.

    Inputs: teachers, card_snapshot, holdout, declaration (the build's
        settings as canonical text: min_neighbours, covered_only).
    Output: TableStamp. Side effects: none. Exceptions: none.

    Example:
        >>> neighbour_stamp_of(teachers, cards, holdout, '{"k": 2}').builder_version
        1
    """
    views = {
        split.value: (
            f"{teacher.table.stamp.tag()}."
            f"{stamp_tag_of(teacher.neighbours.rule.payload())}"
        )
        for split, teacher in teachers.items()
    }
    return TableStamp(
        source_version=json.dumps(views, sort_keys=True),
        card_snapshots={card_snapshot.source_game: card_snapshot.stamp},
        deck_snapshots={},
        holdout=holdout.to_json(),
        declaration=declaration,
        builder_version=NEIGHBOUR_TABLES_VERSION,
    )


def _require_teachers_of(
    teachers: Mapping[Split, Teacher], card_snapshot: CardSnapshot
) -> None:
    """Raise unless TRAIN has a view and every view is card_snapshot's
    game's, built on card_snapshot (its deck snapshot's card stamp).

    Private helper - single caller is neighbour_tables_of.
    Inputs: teachers, card_snapshot. Output: none. Side effects: none.
    Exceptions: ValueError naming the split and the mismatch.
    """
    game = card_snapshot.source_game
    if Split.TRAIN not in teachers:
        raise ValueError(f"the {game.value} teacher has no TRAIN view")
    for split, teacher in teachers.items():
        table = teacher.table
        if table.source_game != game:
            raise ValueError(
                f"the {split.value} view is a {table.source_game.value} teacher, "
                f"not a {game.value} one"
            )
        if table.stamp.deck_snapshot.card_snapshot != card_snapshot.stamp:
            raise ValueError(
                f"the {game.value} {split.value} teacher was built on another card "
                "snapshot than the run's; rebuild it (scripts/build_teachers.py)"
            )


def _card_rows_of_teacher(teacher: Teacher, card_snapshot: CardSnapshot) -> np.ndarray:
    """Each teacher row's card row (CardRowIndex over the snapshot).

    Private helper - single caller is neighbour_tables_of.
    Inputs: teacher, card_snapshot. Output: int64 [teacher rows].
    Side effects: none.
    Exceptions: ValueError if the teacher names a card the snapshot lacks.
    """
    game = card_snapshot.source_game
    uuid_bytes = np.frombuffer(
        b"".join(uuid.bytes for uuid in teacher.table.card_uuids), dtype=np.uint8
    ).reshape(-1, UUID_WIDTH)
    rows = CardRowIndex.of({game: card_snapshot}).rows_of(game, uuid_bytes)
    missing = np.flatnonzero(rows == UNKNOWN_ROW)
    if len(missing):
        raise ValueError(
            f"the {game.value} teacher names {len(missing)} cards the card snapshot "
            f"lacks (first {teacher.table.card_uuids[int(missing[0])]})"
        )
    return rows.astype(np.int64)


def _split_lists(
    teacher: Teacher,
    placement: np.ndarray,
    may_anchor: np.ndarray,
    allowed: np.ndarray,
    min_neighbours: int,
) -> NeighbourLists:
    """One split's stars from its view (numpy segment operations, no
    per-anchor Python loop).

    Private helper - single caller is neighbour_tables_of.
    Inputs: teacher (the split's view), placement
    (_card_rows_of_teacher's), may_anchor and allowed (bool [card rows]:
    which rows may anchor, which may be neighbours), min_neighbours.
    Output: NeighbourLists. Side effects: none. Exceptions: none.
    """
    # The split's anchors, as teacher rows
    anchor_rows = np.flatnonzero(teacher.table.confident & may_anchor[placement])

    # Every anchor's neighbour slots, kept where the neighbour is allowed
    neighbours = teacher.neighbours
    starts = neighbours.offsets[anchor_rows].astype(np.int64)
    lengths = neighbours.offsets[anchor_rows + 1].astype(np.int64) - starts
    group_ids = np.repeat(np.arange(len(anchor_rows)), lengths)
    first_slot = np.cumsum(lengths) - lengths
    slots = np.repeat(starts - first_slot, lengths) + np.arange(int(lengths.sum()))
    members = placement[neighbours.indices[slots]]
    keep = allowed[members]
    group_ids, members, slots = group_ids[keep], members[keep], slots[keep]

    # Keep the anchors with enough neighbours
    counts = np.bincount(group_ids, minlength=len(anchor_rows))
    kept_groups = counts >= min_neighbours
    keep = kept_groups[group_ids]
    weights = np.maximum(neighbours.cosines[slots[keep]], NEIGHBOUR_WEIGHT_FLOOR)
    return NeighbourLists(
        anchors=placement[anchor_rows[kept_groups]].astype(np.int64),
        offsets=np.concatenate(([0], np.cumsum(counts[kept_groups]))).astype(np.int64),
        members=members[keep].astype(np.int64),
        weights=weights.astype(np.float32),
    )


def _targets_of(
    teacher: Teacher, placement: np.ndarray, card_snapshot: CardSnapshot
) -> np.ndarray:
    """Each card row's teacher vector, zeros where the view lacks it.

    Private helper - single caller is neighbour_tables_of.
    Inputs: teacher, placement, card_snapshot.
    Output: float32 [card rows, teacher dim]. Side effects: none.
    Exceptions: none.
    """
    vectors = teacher.table.vectors
    result = np.zeros((card_snapshot.card_count, vectors.shape[1]), dtype=np.float32)
    result[placement] = vectors
    return result


def _empty_lists() -> NeighbourLists:
    """No anchor. Private helper - single caller is neighbour_tables_of.
    Inputs: none. Output: NeighbourLists. Side effects: none.
    Exceptions: none.
    """
    return NeighbourLists(
        anchors=np.zeros(0, dtype=np.int64),
        offsets=np.zeros(1, dtype=np.int64),
        members=np.zeros(0, dtype=np.int64),
        weights=np.zeros(0, dtype=np.float32),
    )


def _empty_targets(teachers: Mapping[Split, Teacher]) -> np.ndarray:
    """No target rows, at TRAIN's width, for a split without a view (it
    has no anchor, so it never draws).

    Private helper - single caller is neighbour_tables_of.
    Inputs: teachers (TRAIN present). Output: float32 [0, D].
    Side effects: none. Exceptions: none.
    """
    return np.zeros((0, teachers[Split.TRAIN].table.dim), dtype=np.float32)


def _array_of(arrays: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    """arrays[name], or ValueError naming it (a file of another layout).

    Private helper - single caller is NeighbourTables.load.
    Inputs: arrays, name. Output: np.ndarray. Side effects: none.
    Exceptions: ValueError.
    """
    result = arrays.get(name)
    if result is None:
        raise ValueError(f"the neighbour tables file has no {name!r} array")
    return result
