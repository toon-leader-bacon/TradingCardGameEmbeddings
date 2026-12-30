"""A torch.profiler pass over training steps, read by the step's named
ranges (step_ranges.py): per range and per step, host time, ATen leaf op
counts and device kernels (counts and time), and each range's top
kernels and ops. scripts/profile_step.py writes it.

Parsing (timed_events_of, the boundary): each CPU profiler event becomes
a TimedEvent: a step window (torch's "ProfilerStep#k"), a range (its
RangeLabel parsed once here), a leaf op (an "aten::" event with no
"aten::" child: the ops that do the work, a CPU proxy for kernel
launches) or other. Every event but a window keeps the device kernels
launched from it (torch hangs each kernel off the CPU event that
launched it, by correlation id).

Attribution (step_profile_of): an event inside a step window belongs to
the innermost range open at its start, or to ROOT_LABEL when none is.
Only the step's own threads count: the windows' thread, and any other
thread for its events that start inside BACKWARD (autograd's device
workers run there while the step waits); a background thread's events
(a stager, a feeder's prefetch) are left out.

Tallies (every figure a mean per profiled step): a range's total
host_ms is its wall time (ROOT_LABEL's: the windows'), its own host_ms
that less its direct children's wall time; a range's own leaf ops,
kernels and device time are its own events', its total adds its
descendants'. So ROOT_LABEL's own row is the step's work outside every
named range (the trainer's bookkeeping between steps included).
"""

import csv
import enum
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

from torch.autograd import DeviceType
from torch.autograd.profiler_util import FunctionEvent

from src.training.resident.step_ranges import (
    ROOT_LABEL,
    RangeLabel,
    StepRange,
    range_label_of,
)

# The top entries kept per range and kind
TOP_PER_RANGE = 10

RANGES_CSV = "ranges.csv"
TOP_CSV = "top.csv"
STEPS_CSV = "steps.csv"

# torch names each window "ProfilerStep#k" in a trace, "ProfilerStep*" in events()
_WINDOW_PREFIX = "ProfilerStep"
_ATEN_PREFIX = "aten::"
_US_PER_MS = 1000.0


class EventKind(enum.Enum):
    """What a profiler event is to a step profile."""

    STEP = "step"
    RANGE = "range"
    LEAF_OP = "leaf_op"
    OTHER = "other"


class KernelTime(NamedTuple):
    """One device kernel launched from an event: name, duration (us)."""

    name: str
    duration_us: float


class TimedEvent(NamedTuple):
    """One CPU profiler event: name, kind, label (its RangeLabel when
    kind is RANGE, else None), thread, start and end (us, the profile's
    clock), self_us (its own host time, children excluded), kernels
    (launched from it)."""

    name: str
    kind: EventKind
    label: RangeLabel | None
    thread: int
    start_us: float
    end_us: float
    self_us: float
    kernels: tuple[KernelTime, ...]


@dataclass(frozen=True)
class Tally:
    """Per-step means: host_ms (wall time, as the module docstring
    defines own and total), leaf_ops, kernels, device_ms (the kernels'
    time)."""

    host_ms: float
    leaf_ops: float
    kernels: float
    device_ms: float


@dataclass(frozen=True)
class RangeTally:
    """One range's row: label, calls (per step), own and total Tally
    (module docstring)."""

    label: RangeLabel
    calls: float
    own: Tally
    total: Tally


class TopKind(enum.Enum):
    """A top entry's kind: a device kernel (ranked by device time) or a
    leaf op (by host self time)."""

    KERNEL = "kernel"
    OP = "op"


@dataclass(frozen=True)
class TopEntry:
    """One of a range's heaviest kernels or leaf ops (its own events'):
    label, kind, name, count and ms (per step)."""

    label: RangeLabel
    kind: TopKind
    name: str
    count: float
    ms: float


@dataclass(frozen=True)
class StepProfile:
    """A profile by range: steps (profiled windows), ranges (ROOT_LABEL
    first, then by total host time), top (by range, kind, then ms),
    per_step (each window's Tally: its wall time and every counted
    event's ops and kernels, in order)."""

    steps: int
    ranges: tuple[RangeTally, ...]
    top: tuple[TopEntry, ...]
    per_step: tuple[Tally, ...]


def timed_events_of(events: Iterable[FunctionEvent]) -> list[TimedEvent]:
    """The profiler's CPU events as TimedEvents (device-side events are
    dropped: their kernels already hang off the CPU event that launched
    them).

    Inputs: events (a profile's events()). Output: list of TimedEvent.
    Side effects: none. Exceptions: none.

    Example:
        >>> timed = timed_events_of(profiler.events())
    """
    result: list[TimedEvent] = []
    for event in events:
        if event.device_type != DeviceType.CPU:
            continue
        label = range_label_of(event.name)
        kind = _kind_of(event, label)
        kernels = (
            ()
            if kind is EventKind.STEP
            else tuple(KernelTime(k.name, float(k.duration)) for k in event.kernels)
        )
        result.append(
            TimedEvent(
                event.name,
                kind,
                label,
                event.thread,
                float(event.time_range.start),
                float(event.time_range.end),
                float(event.self_cpu_time_total),
                kernels,
            )
        )
    return result


def step_profile_of(events: Sequence[TimedEvent]) -> StepProfile:
    """The profile by range (module docstring: attribution, tallies).

    Inputs: events (TimedEvents of one profiled stretch).
    Output: StepProfile.
    Side effects: none.
    Exceptions: ValueError when events hold no step window.

    Example:
        >>> step_profile_of(timed_events_of(profiler.events())).steps
        5
    """
    windows = sorted(
        (e for e in events if e.kind is EventKind.STEP), key=lambda e: e.start_us
    )
    if not windows:
        raise ValueError(f"the profile holds no step window ({_WINDOW_PREFIX}#k)")
    steps = len(windows)

    # Each counted event to its innermost open range
    owned = _owned_by_range(events, windows)

    # Each range's own and total tallies, its top entries, each step's sums
    ranges = _range_tallies(owned, windows)
    top = _top_entries(owned, steps)
    per_step = _per_step_tallies(owned, windows)
    return StepProfile(steps, ranges, top, per_step)


def write_step_profile(profile: StepProfile, directory: Path) -> None:
    """Write profile's CSVs into directory: RANGES_CSV (a row per range:
    calls, own and total host_ms, leaf_ops, kernels, device_ms, per step),
    TOP_CSV (each range's top kernels and ops), STEPS_CSV (a row per
    profiled step).

    Inputs: profile, directory (existing). Output: none.
    Side effects: writes (overwrites) the three files.
    Exceptions: OSError.

    Example:
        >>> write_step_profile(profile, Path("data/profiles/mixed_graph"))
    """
    fields = ("host_ms", "leaf_ops", "kernels", "device_ms")
    # CSV rows: a header of names, then values of mixed types
    ranges: list[list[object]] = [
        [
            "range",
            "calls",
            *(f"{scope}_{field}" for scope in ("own", "total") for field in fields),
        ]
    ]
    for row in profile.ranges:
        ranges.append(
            [row.label.text, _rounded(row.calls)]
            + [_rounded(getattr(row.own, field)) for field in fields]
            + [_rounded(getattr(row.total, field)) for field in fields]
        )
    top: list[list[object]] = [["range", "kind", "name", "count", "ms"]]
    for entry in profile.top:
        top.append(
            [
                entry.label.text,
                entry.kind.value,
                entry.name,
                _rounded(entry.count),
                _rounded(entry.ms),
            ]
        )
    per_step: list[list[object]] = [["step", *fields]]
    for index, tally in enumerate(profile.per_step):
        per_step.append([index, *(_rounded(getattr(tally, f)) for f in fields)])
    for name, rows in ((RANGES_CSV, ranges), (TOP_CSV, top), (STEPS_CSV, per_step)):
        with open(directory / name, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(rows)


def formatted_ranges(profile: StepProfile) -> str:
    """The ranges as a plain-text table, per step: calls, total host ms,
    own and total leaf ops, own and total kernels, own device ms, then
    the label, whole (a bank's by its shape name, indented).

    Inputs: profile. Output: str. Side effects: none. Exceptions: none.

    Example:
        >>> print(formatted_ranges(profile))
    """
    header = (
        f"{'calls':>6} {'host ms':>9} {'ops':>8} {'ops tot':>8}"
        f" {'kern':>7} {'kern tot':>8} {'dev ms':>8}  range"
    )
    lines = [header]
    # The label last and whole: bank shape names are long and share prefixes
    for row in profile.ranges:
        name = row.label.text if row.label.bank is None else f"  {row.label.bank}"
        lines.append(
            f"{row.calls:>6.1f} {row.total.host_ms:>9.3f}"
            f" {row.own.leaf_ops:>8.1f} {row.total.leaf_ops:>8.1f}"
            f" {row.own.kernels:>7.1f} {row.total.kernels:>8.1f}"
            f" {row.own.device_ms:>8.3f}  {name}"
        )
    return "\n".join(lines)


class _Owned(NamedTuple):
    """A counted event (not a window) with the step it falls in and its
    owner: for a range event, its own label (its wall time is its own);
    for any other, the innermost range open at its start (ROOT_LABEL
    when none)."""

    event: TimedEvent
    step: int
    owner: RangeLabel


def _owned_by_range(
    events: Sequence[TimedEvent], windows: Sequence[TimedEvent]
) -> list[_Owned]:
    """Every counted event inside a window (module docstring: the step's
    threads only), with its owner: the latest-starting range of the
    window that contains its start (ranges nest, never overlap
    otherwise, so that is the innermost).

    Private helper - single consumer is step_profile_of.
    Inputs: events, windows (sorted by start). Output: list of _Owned.
    Side effects: none. Exceptions: none.
    """
    result: list[_Owned] = []
    step_thread = windows[0].thread
    starts = [w.start_us for w in windows]
    ranges = sorted(
        (e for e in events if e.kind is EventKind.RANGE and e.thread == step_thread),
        key=lambda e: e.start_us,
    )
    range_starts = [r.start_us for r in ranges]

    # Each event to its window, then to its innermost open range
    for event in events:
        if event.kind is EventKind.STEP:
            continue
        step = bisect_right(starts, event.start_us) - 1
        if step < 0 or event.start_us > windows[step].end_us:
            continue
        if event.label is not None:
            if event.thread == step_thread:
                result.append(_Owned(event, step, event.label))
            continue
        owner = _innermost(ranges, range_starts, event.start_us)
        if event.thread != step_thread and owner.part is not StepRange.BACKWARD:
            continue
        result.append(_Owned(event, step, owner))
    return result


def _innermost(
    ranges: Sequence[TimedEvent], starts: Sequence[float], at_us: float
) -> RangeLabel:
    """The label of the latest-starting range that contains at_us;
    ROOT_LABEL when none does.

    Private helper - single consumer is _owned_by_range.
    Inputs: ranges (sorted by start, labelled), starts (theirs), at_us.
    Output: RangeLabel. Side effects: none. Exceptions: none.
    """
    for index in range(bisect_right(starts, at_us) - 1, -1, -1):
        candidate = ranges[index]
        if candidate.label is None:
            continue
        if candidate.end_us >= at_us:
            return candidate.label
        # Ranges only nest: no range before a closed top-level one is open
        if candidate.label.parent == ROOT_LABEL:
            break
    return ROOT_LABEL


class _Sums:
    """Running sums for one label: calls, wall_us (its ranges' wall
    time), leaf_ops, kernels, device_us."""

    def __init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: none."""
        self.calls = 0
        self.wall_us = 0.0
        self.leaf_ops = 0
        self.kernels = 0
        self.device_us = 0.0

    def add_work(self, event: TimedEvent) -> None:
        """Count event's leaf op (when it is one) and its kernels.

        Inputs: event. Output: none. Side effects: these sums.
        Exceptions: none.
        """
        self.leaf_ops += event.kind is EventKind.LEAF_OP
        self.kernels += len(event.kernels)
        self.device_us += sum(k.duration_us for k in event.kernels)


def _range_tallies(
    owned: Sequence[_Owned], windows: Sequence[TimedEvent]
) -> tuple[RangeTally, ...]:
    """Each label's own and total Tally (module docstring), per step;
    ROOT_LABEL first, then by total host time.

    Private helper - single consumer is step_profile_of.
    Inputs: owned, windows. Output: RangeTally per label.
    Side effects: none. Exceptions: none.
    """
    steps = len(windows)
    own: defaultdict[RangeLabel, _Sums] = defaultdict(_Sums)
    total: defaultdict[RangeLabel, _Sums] = defaultdict(_Sums)
    root = own[ROOT_LABEL]
    root.calls = steps
    root.wall_us = sum(w.end_us - w.start_us for w in windows)

    # Wall time and calls by range; work by owner and every ancestor
    for item in owned:
        event = item.event
        if event.kind is EventKind.RANGE:
            sums = own[item.owner]
            sums.calls += 1
            sums.wall_us += event.end_us - event.start_us
        for label in _lineage(item.owner):
            total[label].add_work(event)
        own[item.owner].add_work(event)

    # Own host time: wall less the direct children's wall
    children_wall: defaultdict[RangeLabel, float] = defaultdict(float)
    for label, sums in own.items():
        if label.parent is not None:
            children_wall[label.parent] += sums.wall_us
    rows = [
        RangeTally(
            label,
            sums.calls / steps,
            _tally_of(sums.wall_us - children_wall[label], sums, steps),
            _tally_of(sums.wall_us, total[label], steps),
        )
        for label, sums in own.items()
    ]
    rows.sort(key=lambda r: (r.label != ROOT_LABEL, -r.total.host_ms))
    return tuple(rows)


def _lineage(label: RangeLabel) -> list[RangeLabel]:
    """label and each of its ancestors, up to ROOT_LABEL (a loop: one
    level of nesting today, any depth tomorrow).

    Private helper - single consumer is _range_tallies.
    Inputs: label. Output: list. Side effects: none. Exceptions: none.
    """
    result: list[RangeLabel] = []
    current: RangeLabel | None = label
    while current is not None:
        result.append(current)
        current = current.parent
    return result


def _tally_of(wall_us: float, work: _Sums, steps: int) -> Tally:
    """A Tally per step: wall_us as host time, work's counts and device
    time.

    Private helper - single consumer is _range_tallies.
    Inputs: wall_us, work, steps (>= 1). Output: Tally.
    Side effects: none. Exceptions: none.
    """
    return Tally(
        wall_us / _US_PER_MS / steps,
        work.leaf_ops / steps,
        work.kernels / steps,
        work.device_us / _US_PER_MS / steps,
    )


def _top_entries(owned: Sequence[_Owned], steps: int) -> tuple[TopEntry, ...]:
    """Each label's TOP_PER_RANGE heaviest kernels (by device time) and
    leaf ops (by host self time), its own events', per step.

    Private helper - single consumer is step_profile_of.
    Inputs: owned, steps. Output: tuple of TopEntry.
    Side effects: none. Exceptions: none.
    """
    # (label, kind, name) -> [count, us]
    sums: defaultdict[tuple[RangeLabel, TopKind, str], list[float]] = defaultdict(
        lambda: [0.0, 0.0]
    )
    for item in owned:
        event = item.event
        if event.kind is EventKind.LEAF_OP:
            entry = sums[(item.owner, TopKind.OP, event.name)]
            entry[0] += 1
            entry[1] += event.self_us
        for kernel in event.kernels:
            entry = sums[(item.owner, TopKind.KERNEL, kernel.name)]
            entry[0] += 1
            entry[1] += kernel.duration_us

    # The heaviest of each label and kind
    grouped: defaultdict[tuple[RangeLabel, TopKind], list[TopEntry]] = defaultdict(list)
    for (label, kind, name), (count, us) in sums.items():
        grouped[(label, kind)].append(
            TopEntry(label, kind, name, count / steps, us / _US_PER_MS / steps)
        )
    result: list[TopEntry] = []
    for key in sorted(grouped, key=lambda k: (k[0].text, k[1].value)):
        ranked = sorted(grouped[key], key=lambda e: (-e.ms, e.name))
        result.extend(ranked[:TOP_PER_RANGE])
    return tuple(result)


def _per_step_tallies(
    owned: Sequence[_Owned], windows: Sequence[TimedEvent]
) -> tuple[Tally, ...]:
    """Each window's sums: its wall time, its counted events' leaf ops,
    kernels and device time.

    Private helper - single consumer is step_profile_of.
    Inputs: owned, windows (sorted). Output: Tally per window.
    Side effects: none. Exceptions: none.
    """
    sums = [_Sums() for _ in windows]
    for item in owned:
        sums[item.step].add_work(item.event)
    return tuple(
        _tally_of(window.end_us - window.start_us, step_sums, 1)
        for window, step_sums in zip(windows, sums, strict=True)
    )


def _kind_of(event: FunctionEvent, label: RangeLabel | None) -> EventKind:
    """A CPU event's kind (module docstring: parsing).

    Private helper - single consumer is timed_events_of.
    Inputs: event, label (its parsed name). Output: EventKind.
    Side effects: none. Exceptions: none.
    """
    if event.name.startswith(_WINDOW_PREFIX):
        return EventKind.STEP
    if label is not None:
        return EventKind.RANGE
    if event.name.startswith(_ATEN_PREFIX) and not any(
        child.name.startswith(_ATEN_PREFIX) for child in event.cpu_children
    ):
        return EventKind.LEAF_OP
    return EventKind.OTHER


def _rounded(value: float) -> float:
    """value to 4 decimals, for the CSVs.

    Private helper - single consumer is write_step_profile.
    Inputs: value. Output: float. Side effects: none. Exceptions: none.
    """
    return round(float(value), 4)
