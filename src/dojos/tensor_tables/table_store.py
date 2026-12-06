"""TableStore: a disk cache of stamped tensor tables, one entry per name.

Each entry is a directory <directory>/<name>/ holding the table (written
by the table itself, StoredTable.save) and stamp.json (its TableStamp).
A request whose stamp equals the stored one loads; anything else (no
entry, another stamp, an unreadable entry) builds and replaces the
entry. An entry is written whole through replace_directory
(src/utils/directory_swap.py), so an interrupted write never leaves a
matching stamp over a partial table.

One entry per name, so a run with another holdout or snapshot rebuilds
the entry rather than keeping both. Not safe for two processes writing
the same name at once. On Windows a table whose load memory-maps its
files keeps them open, so replacing that entry in the same process fails
with OSError; such a table should copy what it reads.
"""

import logging
import re
from pathlib import Path
from typing import Callable, Protocol, Self, TypeVar

from src.data_refinement.snapshots.stamps import SNAPSHOT_ROOT
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.utils.directory_swap import STAGING_SUFFIX, replace_directory

_logger = logging.getLogger(__name__)

# Where a run's TableStore lives (derived data: ignored by git, rebuilt)
TABLE_STORE_ROOT = SNAPSHOT_ROOT / "tensor_tables"

# An entry's files: the table's own path, and its stamp
_TABLE_PATH_NAME = "table"
_STAMP_FILE_NAME = "stamp.json"

# Entry names become directory names: dojo and table names such as
# "card_average.mtg" or "teacher_neighbours.fab"
_ENTRY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class StoredTable(Protocol):
    """A table the TableStore can keep: it writes itself to a path and
    reads itself back."""

    def save(self, path: Path) -> None:
        """Write the table at path (a file or a directory the table
        creates; path does not exist yet).

        Inputs: path. Output: none.
        Side effects: writes under path.
        Exceptions: OSError on a write failure.
        """
        ...

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a table save wrote at path.

        Inputs: path. Output: the table.
        Side effects: reads under path.
        Exceptions: OSError for a missing or unreadable path; ValueError
            for contents of another shape. The store rebuilds on either.
        """
        ...


TableT = TypeVar("TableT", bound=StoredTable)


class TableStore:
    """The run's cache of stamped tables under one directory."""

    def __init__(self, directory: Path) -> None:
        """Inputs: directory (created on the first write).
        Output: none. Side effects: none. Exceptions: none.

        Example:
            >>> store = TableStore(TABLE_STORE_ROOT)
        """
        self._directory = directory

    def tables_for(
        self,
        name: str,
        stamp: TableStamp,
        kind: type[TableT],
        build: Callable[[], TableT],
    ) -> TableT:
        """The table stored under name if its stamp equals stamp, else
        build()'s table, stored under name.

        Inputs: name (an entry name: letters, digits, ".", "_", "-",
            starting with a letter or digit, not ending ".tmp"), stamp (what the table must
            have been built from), kind (the table's type; loads through
            kind.load), build (makes the table when the entry does not
            match).
        Output: TableT.
        Side effects: reads the entry; on a miss calls build and replaces
            the entry (the store's directory is created);
            logs one line naming why a stored entry was not used.
        Exceptions: ValueError for a bad name; TypeError if build returns
            something other than a kind; OSError on a write failure;
            whatever build raises.

        Example:
            >>> tables = store.tables_for(
            ...     "card_average.mtg", stamp, SplitTables, lambda: tensorizer.tables(declaration)
            ... )
        """
        # Validate the name
        _require_entry_name(name)
        entry = self._directory / name

        # Load the stored table when its stamp matches
        stored_stamp = _stored_stamp_of(entry)
        if stored_stamp == stamp:
            stored = _loaded_table(entry, kind)
            if stored is not None:
                return stored
        else:
            _log_stamp_miss(name, stored_stamp, stamp)

        # Build, check the type, and replace the entry
        result = build()
        if not isinstance(result, kind):
            raise TypeError(
                f"table {name!r}: build returned {type(result).__name__}, "
                f"not {kind.__name__}"
            )
        replace_directory(entry, lambda staging: _write_entry(staging, result, stamp))
        return result


def _write_entry(staging: Path, table: StoredTable, stamp: TableStamp) -> None:
    """Fill a staging directory: the table, then its stamp.

    Private helper - single consumer is tables_for (through
    replace_directory).
    Inputs: staging (an empty directory), table, stamp.
    Output: none.
    Side effects: writes staging/table (table.save) and staging/stamp.json.
    Exceptions: OSError on a write failure.
    """
    table.save(staging / _TABLE_PATH_NAME)
    (staging / _STAMP_FILE_NAME).write_text(stamp.to_json(), encoding="utf-8")


def _require_entry_name(name: str) -> None:
    """Raise unless name is a usable entry name (_ENTRY_NAME).

    Private helper - single consumer is tables_for.
    Inputs: name. Output: none. Side effects: none.
    Exceptions: ValueError naming the bad name.
    """
    if _ENTRY_NAME.fullmatch(name) is None or name.endswith(STAGING_SUFFIX):
        raise ValueError(
            f"table name {name!r} is not an entry name (letters, digits, '.', "
            f"'_', '-', starting with a letter or digit, not ending {STAGING_SUFFIX!r}: "
            "another entry's staging directory)"
        )


def _stored_stamp_of(entry: Path) -> TableStamp | None:
    """The stamp entry holds, or None when it holds none that parses (no
    entry, no stamp.json, or text TableStamp.from_json refuses).

    Private helper - single consumer is tables_for.
    Inputs: entry. Output: TableStamp | None.
    Side effects: reads entry/stamp.json.
    Exceptions: none (an unreadable stamp is a miss).
    """
    try:
        text = (entry / _STAMP_FILE_NAME).read_text(encoding="utf-8")
        return TableStamp.from_json(text)
    except (OSError, ValueError, TypeError):
        return None


def _loaded_table(entry: Path, kind: type[TableT]) -> TableT | None:
    """kind.load of entry's table, or None (logged) when it raises OSError
    or ValueError, so a damaged entry is rebuilt rather than fatal.

    Private helper - single consumer is tables_for.
    Inputs: entry, kind. Output: TableT | None.
    Side effects: reads the table; logs a warning on a failed load.
    Exceptions: none beyond what kind.load raises outside OSError and
        ValueError.
    """
    try:
        return kind.load(entry / _TABLE_PATH_NAME)
    except (OSError, ValueError) as error:
        _logger.warning(
            "table %s: stored table unreadable, rebuilding (%s)", entry.name, error
        )
        return None


def _log_stamp_miss(name: str, stored: TableStamp | None, wanted: TableStamp) -> None:
    """Log why name's entry is rebuilt: no stored entry, or the fields
    that changed (TableStamp.changed_fields).

    Private helper - single consumer is tables_for.
    Inputs: name, stored (None when there was no usable stamp), wanted.
    Output: none. Side effects: one info log line. Exceptions: none.
    """
    if stored is None:
        _logger.info("table %s: no stored table, building", name)
        return
    changed = ", ".join(stored.changed_fields(wanted))
    _logger.info("table %s: stamp changed (%s), rebuilding", name, changed)
