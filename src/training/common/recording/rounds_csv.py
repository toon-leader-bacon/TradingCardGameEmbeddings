"""The rounds CSV: one row per (round, dojo or source) TEST loss. The one
writer of the format (`append_round_rows`) and its reader
(`read_rounds_csv`) live together: the module that writes a format also
reads it. Both trainers write it; evaluation's learning curves read it."""

import csv
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Sequence

from src.training.common.recording.csv_table import append_csv_rows, require_header


class DojoStatus(Enum):
    """Whether a dojo is still in the diet (ACTIVE) or has stopped
    yielding learnable signal (SATURATED)."""

    ACTIVE = "active"
    SATURATED = "saturated"


@dataclass(frozen=True)
class RoundRow:
    """One row of a rounds CSV: one dojo's TEST loss in one round.

    The single definition of the rounds-CSV format: the header is the field
    names in declaration order, append_round_rows writes RoundRows through
    _round_row_cells, and read_rounds_csv parses them back through
    _parse_round_row (its inverse). Adding a column means adding a field
    here and its parse in _parse_round_row (a missed parse fails loudly:
    RoundRow is built without that argument).

    dojo: the dojo's name (the resident trainer writes "resident.<source>").
    test_loss: the dojo's raw mean TEST loss, in its own units.
    normalized_test_loss: test_loss / the dojo's baseline loss (1.0 =
        learned nothing); None only when read from a rounds CSV written
        before this column existed (_LEGACY_ROUNDS_HEADER).
    status: None where the CSV holds "" (a dojo scored but not in the
        phase's diet, e.g. a held-out dojo).
    """

    phase: str
    round_index: int
    step: int
    elapsed_seconds: float
    dojo: str
    test_loss: float
    normalized_test_loss: float | None
    status: DojoStatus | None
    quarantined: bool


# The rounds CSV header is derived from RoundRow; the reader accepts exactly it
_ROUNDS_HEADER = tuple(field.name for field in fields(RoundRow))
# Rounds CSVs written before normalized_test_loss existed; still readable
_LEGACY_ROUNDS_HEADER = tuple(
    name for name in _ROUNDS_HEADER if name != "normalized_test_loss"
)


def append_round_rows(path: Path, rows: Sequence[RoundRow]) -> None:
    """Append rows to a rounds CSV, writing the header on first use.

    Inputs: path (the rounds CSV; parent directories are created), rows.
    Output: none.
    Side effects: creates path with a header if absent, then appends.
    Exceptions: ValueError if path exists with another header (nothing is
        appended); OSError on write failure.

    Example:
        >>> append_round_rows(run_directory / "rounds.csv", rows)
    """
    append_csv_rows(path, _ROUNDS_HEADER, [_round_row_cells(row) for row in rows])


def read_rounds_csv(path: Path) -> list[RoundRow]:
    """Parse a rounds CSV written by append_round_rows.

    Inputs: path (Path) to the rounds CSV.
    Output: list[RoundRow], in file order.
    Side effects: reads the file.
    Exceptions: FileNotFoundError if path is absent; ValueError if the
        header is neither _ROUNDS_HEADER nor _LEGACY_ROUNDS_HEADER (a file
        from before normalized_test_loss; its rows read with None there) or
        a cell does not parse (the message names the line number).

    Example:
        >>> rows = read_rounds_csv(Path("runs/a/rounds.csv"))
        >>> rows[0].dojo, rows[0].test_loss, rows[0].normalized_test_loss
        ('pick', 1.37, 0.5)
    """
    result: list[RoundRow] = []
    with path.open(newline="") as file:
        reader = csv.reader(file)
        # Validate the header before trusting any column position
        header = _rounds_header_of(path, next(reader, None))
        # Parse each data row; line 1 is the header
        for line_number, cells in enumerate(reader, start=2):
            result.append(_parse_round_row(path, line_number, header, cells))
    return result


def _round_row_cells(row: RoundRow) -> list[object]:
    """row's cells in field order: DojoStatus as its value, None status as
    "", everything else as is (csv.writer stringifies)."""
    cells: list[object] = []
    for field in fields(RoundRow):
        value = getattr(row, field.name)
        if isinstance(value, DojoStatus):
            value = value.value
        elif value is None:
            value = ""
        cells.append(value)
    return cells


def _rounds_header_of(path: Path, found: Sequence[str] | None) -> tuple[str, ...]:
    """Which rounds-CSV header a file uses: _ROUNDS_HEADER or
    _LEGACY_ROUNDS_HEADER. Raises ValueError naming path for anything else
    (None = empty file)."""
    if found is not None and tuple(found) == _LEGACY_ROUNDS_HEADER:
        return _LEGACY_ROUNDS_HEADER
    require_header(path, found, _ROUNDS_HEADER)
    return _ROUNDS_HEADER


def _parse_round_row(
    path: Path, line_number: int, header: tuple[str, ...], cells: Sequence[str]
) -> RoundRow:
    """One data row -> RoundRow; the inverse of _round_row_cells. Cells are
    read by header name, so a legacy row (no normalized_test_loss column)
    reads with normalized_test_loss None. "" status -> None; "True"/"False"
    -> quarantined. Raises ValueError naming path and line_number on a
    wrong cell count, an unparseable number, an unknown status, or a
    quarantined cell other than "True"/"False"."""
    if len(cells) != len(header):
        raise ValueError(
            f"{path}:{line_number}: expected {len(header)} cells, got {len(cells)}"
        )
    cell = dict(zip(header, cells))
    normalized = cell.get("normalized_test_loss")
    try:
        return RoundRow(
            phase=cell["phase"],
            round_index=int(cell["round_index"]),
            step=int(cell["step"]),
            elapsed_seconds=float(cell["elapsed_seconds"]),
            dojo=cell["dojo"],
            test_loss=float(cell["test_loss"]),
            normalized_test_loss=None if normalized is None else float(normalized),
            status=DojoStatus(cell["status"]) if cell["status"] else None,
            quarantined=_parse_bool_cell(cell["quarantined"]),
        )
    except ValueError as error:
        raise ValueError(f"{path}:{line_number}: {error}") from error


def _parse_bool_cell(cell: str) -> bool:
    """ "True" -> True, "False" -> False (as csv.writer wrote them);
    ValueError otherwise."""
    if cell == "True":
        return True
    if cell == "False":
        return False
    raise ValueError(f"quarantined cell must be True or False, got {cell!r}")
