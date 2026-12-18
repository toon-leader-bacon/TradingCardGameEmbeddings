"""A run config file's raw document: read it, apply --set overrides.

The file (YAML) is the edge: read_config_document returns its raw
mapping and apply_overrides edits that mapping from "dotted.key=value"
strings; each run config's parser (../run_config.py,
../resident/resident_run_config.py) turns it into frozen types. Nothing
past a parser sees the raw mapping, except the copy a driver writes into
its run directory.
"""

import copy
from pathlib import Path
from typing import Any, Sequence

import yaml

# The raw, untyped YAML mapping. Exists only between the file and
# parse_run_config (and in the run directory's written copy).
ConfigDocument = dict[str, Any]


def read_config_document(path: Path) -> ConfigDocument:
    """Read a YAML run config into its raw mapping.

    Inputs: path (Path) to a YAML file whose top level is a mapping.
    Output: ConfigDocument.
    Side effects: reads the file.
    Exceptions: FileNotFoundError; ValueError if the top level is not a
        mapping; yaml.YAMLError on malformed YAML.

    Example:
        >>> document = read_config_document(Path("configs/training/gpu_smoke.yaml"))
    """
    with path.open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    return raw


def apply_overrides(
    document: ConfigDocument, overrides: Sequence[str]
) -> ConfigDocument:
    """Return a copy of document with each "dotted.key=value" override set.

    A path segment that is an integer indexes a list (phases.0.max_rounds).
    The value is parsed as YAML, so "3" is an int, "fp16" a string and
    "[a, b]" a list. The final key may be new (to set an optional field);
    every intermediate key must already exist.

    Inputs: document (ConfigDocument, not modified), overrides (Sequence[str]).
    Output: a new ConfigDocument.
    Side effects: none.
    Exceptions: ValueError for an override with no "=", or whose path
        walks through a missing key, a non-container, or a list index out
        of range.

    Example:
        >>> apply_overrides(document, ["phases.0.max_rounds=3", "hardware.precision=fp32"])
    """
    result = copy.deepcopy(document)
    # Apply each override in order, so a later one wins
    for override in overrides:
        path, value = _split_override(override)
        container, last_key = _walk_to_parent(result, path)
        _set_in_container(container, last_key, value, ".".join(path))
    return result


def _split_override(override: str) -> tuple[list[str], Any]:
    """Split "a.0.b=value" into its path and YAML-parsed value.

    Inputs: override (str). Output: (["a", "0", "b"], value).
    Side effects: none.
    Exceptions: ValueError without "=" or with an empty path segment.
    """
    key, separator, raw_value = override.partition("=")
    if not separator:
        raise ValueError(f"override {override!r} must look like key.path=value")
    path = key.strip().split(".")
    if not all(path):
        raise ValueError(f"override {override!r} has an empty key segment")
    return path, yaml.safe_load(raw_value)


def _walk_to_parent(
    document: ConfigDocument, path: list[str]
) -> tuple[dict[str, Any] | list[Any], str]:
    """Follow every segment but the last; return (container, last segment).

    Iterative (a loop over segments), not recursive.
    Inputs: document, path (non-empty). Output: (container, last segment).
    Side effects: none.
    Exceptions: ValueError for a missing key, an out-of-range or
        non-integer list index, or a scalar in the way.
    """
    current: Any = document
    for depth, segment in enumerate(path[:-1]):
        where = ".".join(path[: depth + 1])
        if isinstance(current, dict):
            if segment not in current:
                raise ValueError(f"override path {where!r} does not exist")
            current = current[segment]
        elif isinstance(current, list):
            current = current[_list_index(segment, len(current), where)]
        else:
            raise ValueError(f"override path {where!r} goes through a scalar")
    if not isinstance(current, (dict, list)):
        raise ValueError(f"override path {'.'.join(path)!r} goes through a scalar")
    return current, path[-1]


def _set_in_container(
    container: dict[str, Any] | list[Any], key: str, value: Any, where: str
) -> None:
    """container[key] = value, key parsed as an index for a list.

    Inputs: container, key, value, where (the full override path, for the
        message). Output: none.
    Side effects: mutates container.
    Exceptions: ValueError for a non-integer or out-of-range list index.
    """
    if isinstance(container, list):
        container[_list_index(key, len(container), where)] = value
    else:
        container[key] = value


def _list_index(segment: str, length: int, where: str) -> int:
    """segment as an index into a list of that length.

    Inputs: segment, length, where (for the message). Output: int.
    Side effects: none.
    Exceptions: ValueError if segment is not a non-negative integer below
        length.
    """
    if not segment.isdigit() or int(segment) >= length:
        raise ValueError(f"override path {where!r}: no list index {segment!r}")
    return int(segment)
