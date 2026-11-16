"""CSV writing shared by the run recorders: CsvTable (one file written row
by row, for rows that must survive a crash: the run sampler) and
append_csv_rows (append to a file whose header must match: the rounds and
checkpoints CSVs)."""

import csv
import threading
from pathlib import Path
from typing import Iterable, Mapping, Sequence


class CsvTable:
    """A CSV with a fixed header, written under a lock and flushed every
    row; thread-safe. Floats are written to 6 decimals."""

    def __init__(self, path: Path, fields: list[str]) -> None:
        """Inputs: path (must not exist; its directory must), fields (the
            header, in order).
        Output: none. Side effects: creates the file and writes the header.
        Exceptions: FileExistsError if path exists; OSError.

        Example:
            >>> table = CsvTable(directory / "steps.csv", ["t", "dojo"])
        """
        self._fields = list(fields)
        self._lock = threading.Lock()
        self._handle = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self._fields)
        self._writer.writeheader()
        self._handle.flush()
        self._closed = False

    @property
    def fields(self) -> list[str]:
        """The header, in order. Inputs: none. Output: list[str] (a copy).
        Side effects: none. Exceptions: none."""
        return list(self._fields)

    def write(self, row: Mapping[str, object]) -> None:
        """Write one row and flush; a closed table drops it.

        Inputs: row (keys among fields; a missing key is written empty).
        Output: none. Side effects: appends to the file.
        Exceptions: ValueError for a key not in fields; OSError.

        Example:
            >>> table.write({"t": 1.5, "dojo": "contrastive.mtg"})
        """
        formatted = {
            key: f"{value:.6f}" if isinstance(value, float) else value
            for key, value in row.items()
        }
        with self._lock:
            if self._closed:
                return
            self._writer.writerow(formatted)
            self._handle.flush()

    def close(self) -> None:
        """Close the file; idempotent. Inputs: none. Output: none.
        Side effects: closes the handle. Exceptions: none.

        Example:
            >>> table.close()
        """
        with self._lock:
            if not self._closed:
                self._closed = True
                self._handle.close()


def append_csv_rows(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    """Append rows to a CSV, first creating parent directories and writing
    header if the file is new; if it exists, its first row must equal
    header, so a run can resume writing into its log without truncating it.

    Inputs: path, header, rows (cells; csv.writer stringifies them).
    Output: none.
    Side effects: creates or appends to path.
    Exceptions: ValueError on a header mismatch (nothing appended); OSError
        on write failure.

    Example:
        >>> append_csv_rows(path, ("phase", "step"), [["frozen", 100]])
    """
    header = tuple(header)
    if path.exists():
        with path.open(newline="") as file:
            require_header(path, next(csv.reader(file), None), header)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(header)
        writer.writerows(rows)


def require_header(
    path: Path, found: Sequence[str] | None, expected: Sequence[str]
) -> None:
    """Raise unless a CSV's first row is the expected header.

    Inputs: path (for the message), found (the first row; None = empty
        file), expected. Output: none. Side effects: none.
    Exceptions: ValueError naming path unless found == expected.

    Example:
        >>> require_header(path, ["phase", "step"], ("phase", "step"))
    """
    if found is None or tuple(found) != tuple(expected):
        raise ValueError(
            f"{path} has header {found}, expected {list(expected)}; "
            "write to a new file instead"
        )
