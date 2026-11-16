"""A teacher's place in a game's card rows: the one remap from teacher row
order to CardRows, and which card rows the teacher covers.

A teacher selects a subset of the game's cards, in its own row order.
The resident structures index card rows, so every teacher-derived
structure (NeighbourLists, TargetTable) goes through teacher_placement_of,
once, at assembly.
"""

from dataclasses import dataclass

import numpy as np

from src.teacher.teacher_cache import Teacher
from src.training.resident_training.card_rows import CardRows


@dataclass(frozen=True, eq=False)
class TeacherPlacement:
    """Where one teacher's rows sit in one row space; made together by
    teacher_placement_of, so the two never come from different teachers.

    card_rows: int64 [teacher rows]; entry r is the card row of
        teacher.table.card_uuids[r].
    covered: bool [rows.count]; True where the teacher has a non-zero
        vector (a confident row may have an all-zero vector and still
        have neighbours, so coverage is read from the vectors). False for
        cards the teacher lacks and at the sentinel.
    """

    card_rows: np.ndarray
    covered: np.ndarray


def teacher_placement_of(teacher: Teacher, rows: CardRows) -> TeacherPlacement:
    """Place teacher's rows in rows.

    Inputs: teacher (one split's teacher of rows.game), rows.
    Output: TeacherPlacement.
    Side effects: none.
    Exceptions: ValueError if the teacher is another game's, was built on
        another card snapshot (teacher.table.stamp.deck_snapshot.
        card_snapshot != rows.snapshot_stamp), or names a card rows lacks.

    Example:
        >>> placement = teacher_placement_of(teachers[Split.TRAIN], rows)
        >>> placement.card_rows[:3], placement.covered.sum()
        (array([12, 40, 41]), 8011)
    """
    # Validate: the same game and card snapshot
    _require_teacher_of(teacher, rows)

    # One dict over the row space, then one lookup per teacher row
    row_of_uuid = {uuid: row for row, uuid in enumerate(rows.card_uuids)}
    card_rows = np.empty(len(teacher.table.card_uuids), dtype=np.int64)
    for teacher_row, uuid in enumerate(teacher.table.card_uuids):
        card_row = row_of_uuid.get(uuid)
        if card_row is None:
            raise ValueError(
                f"the {rows.game.value} teacher names card {uuid}, which the card "
                "snapshot lacks"
            )
        card_rows[teacher_row] = card_row

    # Covered: a non-zero vector, scattered into card rows
    return TeacherPlacement(card_rows, _covered_card_rows(teacher, rows, card_rows))


def _require_teacher_of(teacher: Teacher, rows: CardRows) -> None:
    """Private helper - single consumer is teacher_placement_of.

    Inputs: teacher, rows. Output: none. Side effects: none.
    Exceptions: ValueError naming the game or card snapshot that differs.
    """
    game = teacher.table.source_game
    if game != rows.game:
        raise ValueError(
            f"the teacher is a {game.value} teacher, not a {rows.game.value} one"
        )
    built_on = teacher.table.stamp.deck_snapshot.card_snapshot
    if built_on != rows.snapshot_stamp:
        raise ValueError(
            f"the {rows.game.value} teacher was built on another card snapshot "
            f"({built_on}) than the rows ({rows.snapshot_stamp})"
        )


def _covered_card_rows(
    teacher: Teacher, rows: CardRows, card_rows: np.ndarray
) -> np.ndarray:
    """Private helper - single consumer is teacher_placement_of.

    Inputs: teacher, rows, card_rows (the teacher-row -> card-row map).
    Output: bool [rows.count], see TeacherPlacement.covered.
    Side effects: none. Exceptions: none.
    """
    result = np.zeros(rows.count, dtype=bool)
    non_zero = np.any(np.asarray(teacher.table.vectors) != 0, axis=1)
    result[card_rows[non_zero]] = True
    result[rows.unknown_row] = False
    return result
