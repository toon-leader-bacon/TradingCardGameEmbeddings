"""Observer hooks on a training run, plus a reader for the rounds CSV that
CsvRunListener writes (the module that writes the format also reads it)."""

import csv
import logging
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

from src.training.recording.reports import CheckpointRecord, DojoStatus, RoundReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoundRow:
    """One row of a rounds CSV: one dojo's VALIDATION loss in one round.

    The single definition of the rounds-CSV format: the header is the field
    names in declaration order, CsvRunListener writes RoundRows through
    _round_row_cells, and read_rounds_csv parses them back through
    _parse_round_row (its inverse). Adding a column means adding a field
    here and its parse in _parse_round_row (a missed parse fails loudly:
    RoundRow is built without that argument).

    validation_loss: the dojo's raw mean VALIDATION loss, in its own units.
    normalized_validation_loss: validation_loss / the dojo's baseline loss
        (1.0 = learned nothing); None only when read from a rounds CSV
        written before this column existed (_PRE_NORMALIZED_HEADER).
    status: None where the CSV holds "" (a dojo scored but not in the
        phase's diet, e.g. a held-out dojo).
    """

    phase: str
    round_index: int
    step: int
    elapsed_seconds: float
    dojo: str
    validation_loss: float
    normalized_validation_loss: float | None
    status: DojoStatus | None
    quarantined: bool


# The rounds CSV header is derived from RoundRow
_ROUNDS_HEADER = tuple(field.name for field in fields(RoundRow))

# Rounds CSVs written before the 2026-11-30 split rename named the loss
# columns after the old TEST split, which is today's VALIDATION. The header
# names the format: a current file never has a test_loss column, so a file
# that has one is legacy, and its columns are read under today's names
_SPLIT_NAMING_1_COLUMNS = {
    "validation_loss": "test_loss",
    "normalized_validation_loss": "normalized_test_loss",
}
_SPLIT_NAMING_1_HEADER = tuple(
    _SPLIT_NAMING_1_COLUMNS.get(name, name) for name in _ROUNDS_HEADER
)
# Older still: written before normalized_test_loss existed
_PRE_NORMALIZED_HEADER = tuple(
    name for name in _SPLIT_NAMING_1_HEADER if name != "normalized_test_loss"
)
# Every header read_rounds_csv accepts -> today's name of each column
_READABLE_HEADERS: dict[tuple[str, ...], tuple[str, ...]] = {
    _ROUNDS_HEADER: _ROUNDS_HEADER,
    _SPLIT_NAMING_1_HEADER: _ROUNDS_HEADER,
    _PRE_NORMALIZED_HEADER: tuple(
        name for name in _ROUNDS_HEADER if name != "normalized_validation_loss"
    ),
}
_CHECKPOINTS_HEADER = ("phase", "round_index", "step", "path", "encoder_path")


class RunListener(Protocol):
    def on_round_end(self, report: RoundReport) -> None:
        """Called after each round's evaluation. Side effects: listener-defined
        (must not mutate the model). Exceptions: the Trainer logs and skips
        them, so a listener bug cannot stop a run."""
        ...

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Called after a checkpoint is written. Same contract as on_round_end."""
        ...


class LoggingRunListener:
    """Logs each round's per-dojo VALIDATION losses (raw and normalized) and each
    checkpoint path."""

    def on_round_end(self, report: RoundReport) -> None:
        """Log per-dojo losses, e.g. "color_mask=1.2345 (0.62x baseline)";
        held-out dojos follow in their own "untrained heads" group, since
        their loss is a never-trained head's.
        Input: RoundReport. Output: None. Side effects: emits log lines.
        Exceptions: none."""
        losses = _format_losses(report, lambda name: name not in report.held_out)
        untrained = _format_losses(report, lambda name: name in report.held_out)
        if untrained:
            losses += f" | untrained heads (held out): {untrained}"
        saturated = sorted(
            name
            for name, status in report.statuses.items()
            if status is DojoStatus.SATURATED
        )
        logger.info(
            "[%s] round %d (step %d) validation loss: %s | saturated: %s | quarantined: %s",
            report.phase,
            report.round_index,
            report.step,
            losses,
            saturated,
            sorted(report.quarantined),
        )

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Log the checkpoint path. Input: CheckpointRecord. Output: None.
        Side effects: emits a log line. Exceptions: none."""
        logger.info("checkpoint written: %s", record.path)


def _format_losses(report: RoundReport, include: Callable[[str], bool]) -> str:
    """Private helper - single consumer is LoggingRunListener.

    Inputs: report; include (dojo name -> whether to list it).
    Output: "name=loss (Nx baseline), ..." for the included dojos, in
        per_dojo_validation_loss order; "" if none.
    Side effects: none. Exceptions: none.
    """
    return ", ".join(
        f"{name}={split_loss.loss:.4f} ({split_loss.normalized:.2f}x baseline)"
        for name, split_loss in report.per_dojo_validation_loss.items()
        if include(name)
    )


class CsvRunListener:
    """Appends every round's per-dojo VALIDATION losses, and every checkpoint, to
    two CSV files that can be tailed or loaded with pandas during an
    overnight run.

    `rounds_path` gets one row per (round, dojo): a RoundRow.
    Long (one row per dojo) rather than wide (one column per dojo), since a
    phase's dojo set can differ from the next phase's. `checkpoints_path`
    (default: rounds_path with "_checkpoints" appended to its stem) gets
    one row per checkpoint, columns _CHECKPOINTS_HEADER. Each file starts
    with a header row on first write and is appended to thereafter, so a
    run can resume writing into an existing log without truncating it.

    Constructing a listener has no side effect: parent directories are
    created on first write.
    """

    def __init__(self, rounds_path: Path, checkpoints_path: Path | None = None) -> None:
        self._rounds_path = rounds_path
        self._checkpoints_path = checkpoints_path or rounds_path.with_name(
            rounds_path.stem + "_checkpoints" + rounds_path.suffix
        )

    def on_round_end(self, report: RoundReport) -> None:
        """Append one CSV row per dojo scored this round.

        Input: RoundReport. Output: None.
        Side effects: appends to rounds_path, creating it (and its parent
            directories, with a header) on first call.
        Exceptions: OSError on write failure; ValueError if rounds_path
            exists with a different header (e.g. written before
            elapsed_seconds existed). The Trainer logs and skips both, same
            as any other listener call.
        """
        rows = [_round_row_cells(row) for row in _round_rows_of(report)]
        _append_rows(self._rounds_path, _ROUNDS_HEADER, rows)

    def on_checkpoint(self, record: CheckpointRecord) -> None:
        """Append one CSV row for this checkpoint.

        Input: CheckpointRecord. Output: None.
        Side effects: appends to checkpoints_path, creating it (and its
            parent directories, with a header) on first call.
        Exceptions: same as on_round_end.
        """
        report = record.report
        row = [
            report.phase,
            report.round_index,
            report.step,
            record.path,
            record.encoder_path,
        ]
        _append_rows(self._checkpoints_path, _CHECKPOINTS_HEADER, [row])


def read_rounds_csv(path: Path) -> list[RoundRow]:
    """Parse a rounds CSV written by CsvRunListener.

    Inputs: path (Path) to the rounds CSV.
    Output: list[RoundRow], in file order.
    Side effects: reads the file.
    Exceptions: FileNotFoundError if path is absent; ValueError if the
        header is not one of _READABLE_HEADERS or a cell does not parse
        (the message names the line number). A legacy header's test_loss
        columns (split naming 1, before 2026-11-30) read as today's
        validation_loss ones; a file from before normalized_test_loss reads
        with normalized_validation_loss None.

    Example:
        >>> rows = read_rounds_csv(Path("runs/a/rounds.csv"))
        >>> rows[0].dojo, rows[0].validation_loss, rows[0].normalized_validation_loss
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


def _round_rows_of(report: RoundReport) -> list[RoundRow]:
    """One RoundRow per dojo scored in report, in per_dojo_validation_loss order;
    status None for a dojo the report has no status for."""
    return [
        RoundRow(
            phase=report.phase,
            round_index=report.round_index,
            step=report.step,
            elapsed_seconds=report.elapsed_seconds,
            dojo=name,
            validation_loss=split_loss.loss,
            normalized_validation_loss=split_loss.normalized,
            status=report.statuses.get(name),
            quarantined=name in report.quarantined,
        )
        for name, split_loss in report.per_dojo_validation_loss.items()
    ]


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


def trim_round_rows(
    path: Path, phases: Sequence[str], phase: str, round_index: int
) -> int:
    """Drop the rows of a round CSV (first columns phase, round_index:
    rounds.csv, checkpoints.csv, scores.csv) past phase's round_index, for
    a resumed run that trains those rounds again.

    Inputs: path (absent: nothing to do), phases (the plan's names, in
        order), phase (one of them), round_index (the last round kept).
    Output: rows dropped. Side effects: rewrites path (through a
        temporary file) when any is dropped.
    Exceptions: ValueError for a header without phase, round_index or a
        row naming a phase outside phases; OSError.

    Example:
        >>> trim_round_rows(run / "rounds.csv", ["resident"], "resident", 4)
        0
    """
    if not path.exists():
        return 0
    with path.open(newline="") as file:
        rows = list(csv.reader(file))
    if not rows or tuple(rows[0][:2]) != ("phase", "round_index"):
        raise ValueError(f"{path} does not start with phase, round_index columns")
    last = (_phase_position(phases, phase, path), round_index)
    kept = [rows[0]] + [
        row
        for row in rows[1:]
        if (_phase_position(phases, row[0], path), int(row[1])) <= last
    ]
    dropped = len(rows) - len(kept)
    if dropped:
        temporary = path.with_name(path.name + ".trimming")
        with temporary.open("w", newline="") as file:
            csv.writer(file).writerows(kept)
        temporary.replace(path)
    return dropped


def _phase_position(phases: Sequence[str], phase: str, path: Path) -> int:
    """phase's place in phases. Private helper - single consumer is
    trim_round_rows. Exceptions: ValueError naming path for another phase."""
    if phase not in phases:
        raise ValueError(f"{path} names phase {phase!r}, not one of {list(phases)}")
    return list(phases).index(phase)


def _append_rows(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    """Append rows to a CSV, first creating parent directories and writing
    `header` if the file is new; if it exists, its first row must equal
    `header`. Raises ValueError on a header mismatch (nothing appended),
    OSError on write failure."""
    header = tuple(header)
    if path.exists():
        with path.open(newline="") as file:
            _require_header(path, next(csv.reader(file), None), header)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(header)
        writer.writerows(rows)


def _require_header(
    path: Path, found: Sequence[str] | None, expected: Sequence[str]
) -> None:
    """Raise ValueError naming path unless found == expected (None = empty
    file)."""
    if found is None or tuple(found) != tuple(expected):
        raise ValueError(
            f"{path} has header {found}, expected {list(expected)}; "
            "write to a new file instead"
        )


def _rounds_header_of(path: Path, found: Sequence[str] | None) -> tuple[str, ...]:
    """A rounds-CSV file's columns under today's names: found must be one
    of _READABLE_HEADERS (a legacy one's columns are renamed). Raises
    ValueError naming path for anything else (None = empty file)."""
    if found is not None and tuple(found) in _READABLE_HEADERS:
        return _READABLE_HEADERS[tuple(found)]
    _require_header(path, found, _ROUNDS_HEADER)
    return _ROUNDS_HEADER


def _parse_round_row(
    path: Path, line_number: int, header: tuple[str, ...], cells: Sequence[str]
) -> RoundRow:
    """One data row -> RoundRow; the inverse of _round_row_cells. Cells are
    read by header name (today's names, from _rounds_header_of), so a row
    without a normalized_validation_loss column reads with it None. ""
    status -> None; "True"/"False" -> quarantined. Raises ValueError
    naming path and line_number on a wrong cell count, an unparseable
    number, an unknown status, or a quarantined cell other than
    "True"/"False"."""
    if len(cells) != len(header):
        raise ValueError(
            f"{path}:{line_number}: expected {len(header)} cells, got {len(cells)}"
        )
    cell = dict(zip(header, cells))
    normalized = cell.get("normalized_validation_loss")
    try:
        return RoundRow(
            phase=cell["phase"],
            round_index=int(cell["round_index"]),
            step=int(cell["step"]),
            elapsed_seconds=float(cell["elapsed_seconds"]),
            dojo=cell["dojo"],
            validation_loss=float(cell["validation_loss"]),
            normalized_validation_loss=(
                None if normalized is None else float(normalized)
            ),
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
