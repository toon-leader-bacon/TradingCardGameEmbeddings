"""A dummy second thread at the planner's duty cycle (experiment
2026-12-22_planner_contention, steps 2 and 3).

Four loads, each `work_ms` busy then `idle_ms` asleep (time.sleep releases
the GIL), repeated until stopped:
    spin  pure-Python arithmetic: holds the GIL (released only at the
          interpreter's switch interval); touches almost no memory.
    copy  np.copyto of 32 MB slices streamed over two 256 MB arrays: the
          copy releases the GIL; streams DRAM (an upper bound on the
          planner's memory traffic).
    sort  step 3: copy a 256 KB float64 array and sort it in place, again
          and again: both release the GIL; the data stays in the core's
          L2 cache (512 KB), so it shares a core's time, not DRAM.
    trickle  step 3: one 8 MB slice of the copy per cycle (~0.6 ms), so
          ~1.2 GB/s on average: the copier at a tenth of its rate.

Run as a script, it is the pilot: the main thread's pure-Python throughput
for 2 s alone and beside each load (copy, sort and trickle should leave it
near alone; spin should take a share), and each load's duty.

Usage (from the project root): python experiments/2026-12-22_planner_contention/analysis/dummy_load.py
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

_SLICE = 32 * 2**20  # bytes per copy (~2.4 ms at 14 GB/s)
_SPAN = 256 * 2**20  # bytes per array
_TRICKLE = 8 * 2**20  # bytes per cycle for trickle
_SORTED = 32 * 2**10  # float64 elements sorted per call (256 KB)
_KINDS = ("spin", "copy", "sort", "trickle")


@dataclass
class DutyCounts:
    """What the dummy thread did: cycles, busy and idle seconds, bytes."""

    cycles: int = 0
    busy_s: float = 0.0
    idle_s: float = 0.0
    copied_bytes: int = 0

    def summary(self) -> str:
        """One line for the console log."""
        total = max(self.busy_s + self.idle_s, 1e-9)
        per = max(self.cycles, 1)
        gbps = self.copied_bytes / max(self.busy_s, 1e-9) / 1e9
        return (
            f"dummy: {self.cycles} cycles, busy {self.busy_s / per * 1e3:.2f} ms"
            f" idle {self.idle_s / per * 1e3:.2f} ms per cycle"
            f" (duty {self.busy_s / total:.2f}), copy {gbps:.1f} GB/s"
        )


@dataclass
class DummyLoad:
    """A daemon thread running one load at a fixed duty cycle."""

    kind: str  # one of _KINDS
    work_ms: float
    idle_ms: float
    counts: DutyCounts = field(default_factory=DutyCounts)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the thread (once)."""
        if self.kind not in _KINDS:
            raise ValueError(f"unknown dummy load {self.kind!r}")
        self._thread = threading.Thread(target=self._run, name="dummy", daemon=True)
        self._thread.start()

    def stop(self) -> DutyCounts:
        """Stop the thread and return its counts."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self.counts

    def _run(self) -> None:
        copies = self.kind in ("copy", "trickle")
        src = np.ones(_SPAN, dtype=np.uint8) if copies else None
        dst = np.zeros(_SPAN, dtype=np.uint8) if copies else None
        base = np.random.default_rng(0).random(_SORTED)
        work = np.empty_like(base)
        offset = 0
        while not self._stop.is_set():
            start = time.perf_counter()
            end = start + self.work_ms / 1e3
            if self.kind == "trickle" and src is not None and dst is not None:
                np.copyto(dst[offset : offset + _TRICKLE], src[offset : offset + _TRICKLE])
                self.counts.copied_bytes += _TRICKLE
                offset = (offset + _TRICKLE) % _SPAN
            elif self.kind == "sort":
                while time.perf_counter() < end:
                    np.copyto(work, base)
                    work.sort()
            elif src is not None and dst is not None:
                while time.perf_counter() < end:
                    np.copyto(dst[offset : offset + _SLICE], src[offset : offset + _SLICE])
                    self.counts.copied_bytes += _SLICE
                    offset = (offset + _SLICE) % _SPAN
            else:
                x = 0
                while time.perf_counter() < end:
                    for _ in range(200):
                        x += 1
            busy_end = time.perf_counter()
            time.sleep(self.idle_ms / 1e3)
            self.counts.busy_s += busy_end - start
            self.counts.idle_s += time.perf_counter() - busy_end
            self.counts.cycles += 1


def _python_rate(seconds: float) -> float:
    """Pure-Python loop iterations per second on this thread."""
    n, end = 0, time.perf_counter() + seconds
    while time.perf_counter() < end:
        for _ in range(200):
            n += 1
    return n / seconds


def main() -> None:
    """The pilot: main-thread Python throughput alone and beside each load."""
    alone = _python_rate(2.0)
    print(f"alone: {alone / 1e6:.1f} M it/s")
    for kind in _KINDS:
        load = DummyLoad(kind, work_ms=4.4, idle_ms=1.9)
        load.start()
        time.sleep(0.2)
        rate = _python_rate(2.0)
        counts = load.stop()
        print(f"beside {kind}: {rate / 1e6:.1f} M it/s ({rate / alone:.2f} of alone)")
        print("  " + counts.summary())


if __name__ == "__main__":
    main()
