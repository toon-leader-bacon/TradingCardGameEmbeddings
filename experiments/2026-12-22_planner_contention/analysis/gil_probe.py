"""A GIL sampler (experiment 2026-12-22_planner_contention, step 3).

A daemon thread sleeps a random 1-3 ms in 0.5 ms steps (time.sleep releases the GIL; the
random period keeps the wakes from locking to the load's phase), wakes, and
records how late it got the GIL back: `late_ms` = the time from its
deadline to its first bytecode after waking. A wake is late for two
reasons: the timer (on this machine sleeps run in ~0.5 ms steps, and a
whole-step sleep still overshoots by ~0.5 ms on some wakes with nothing
else running) and another thread holding the GIL. The GIL
is held by one thread at a time, so with the wakes at random times the
held share is estimated as

    held = 1 - P(late <= ON_TIME_MS | load) / P(late <= ON_TIME_MS | alone)

(a wake during a hold is late by the hold's remainder; holds shorter than
ON_TIME_MS are missed). The sampler itself holds the GIL for microseconds
per wake.

Run as a script, it is the calibration: the sampler beside a main thread
that alternates known holds (pure Python) with known releases (1 MB numpy
copies), 2 s each at the 5 ms switch interval, against the share it
should find.

Usage (from the project root): python experiments/2026-12-22_planner_contention/analysis/gil_probe.py
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

ON_TIME_MS = 0.05  # a wake at most this late found the GIL free


@dataclass
class GilSampler:
    """A daemon thread recording each wake's lateness (ms) and time
    (time.perf_counter seconds)."""

    min_ms: float = 1.0
    max_ms: float = 3.0
    seed: int = 0
    late_ms: list[float] = field(default_factory=list)
    woke_s: list[float] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the thread (once)."""
        self._thread = threading.Thread(target=self._run, name="gil_probe", daemon=True)
        self._thread.start()

    def stop(self) -> list[float]:
        """Stop the thread; the samples."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self.late_ms

    def _run(self) -> None:
        rng = np.random.default_rng(self.seed)
        samples, times = self.late_ms, self.woke_s
        while not self._stop.is_set():
            # Whole timer steps (0.5 ms here) wake on time when nothing holds the GIL
            steps = rng.integers(round(self.min_ms / 0.5), round(self.max_ms / 0.5) + 1)
            period = steps * 0.5e-3
            deadline = time.perf_counter() + period
            time.sleep(period)
            woke = time.perf_counter()
            samples.append((woke - deadline) * 1e3)
            times.append(woke)


def on_time_share(samples: list[float]) -> float:
    """The share of wakes at most ON_TIME_MS late."""
    late = np.asarray(samples)
    return float(np.mean(late <= ON_TIME_MS)) if late.size else float("nan")


def held_share(samples: list[float], alone_on_time: float) -> float:
    """The estimated share of time another thread held the GIL."""
    return 1.0 - on_time_share(samples) / alone_on_time


def held_summary(samples: list[float], alone_on_time: float) -> str:
    """One line: samples, held share, on-time share, mean lateness."""
    late = np.asarray(samples)
    if late.size == 0:
        return "gil: no samples"
    return (
        f"gil: {late.size} samples, held {held_share(samples, alone_on_time):.3f},"
        f" on time {on_time_share(samples):.3f} (alone {alone_on_time:.3f}),"
        f" mean late {float(np.mean(late)):.3f} ms"
    )


def alone_on_time(seconds: float = 3.0) -> float:
    """The sampler's on-time share with the main thread asleep."""
    sampler = GilSampler(seed=1)
    sampler.start()
    time.sleep(seconds)
    return on_time_share(sampler.stop())


def _held_for(hold_ms: float, free_ms: float, seconds: float) -> None:
    """The main thread holds the GIL (pure Python), then releases it (1 MB
    numpy copies), repeated, each length uniform in [0.5, 1.5] x its mean
    (hold_ms, free_ms: irregular, as real loads are; a strictly periodic
    load aliases with the 0.5 ms timer step); hold_ms 0 copies only."""
    rng = np.random.default_rng(2)
    src = np.ones(2**20, dtype=np.uint8)
    dst = np.zeros_like(src)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        hold, free = rng.uniform(0.5, 1.5, 2) * (hold_ms, free_ms)
        stop = time.perf_counter() + hold / 1e3
        while time.perf_counter() < stop:
            pass
        stop = time.perf_counter() + free / 1e3
        while time.perf_counter() < stop:
            np.copyto(dst, src)


def main() -> None:
    """The calibration: held share against main-thread loads of known share."""
    alone = alone_on_time()
    print(f"alone on time: {alone:.3f}")
    loads = [(0, 1), (1, 0), (0.2, 0.2), (0.5, 0.5), (2, 2), (1, 3), (3, 1), (0.5, 1.5),
             (0.3, 0.9), (1.5, 0.5), (0.1, 0.3)]
    for hold, free in loads:
        sampler = GilSampler()
        sampler.start()
        _held_for(hold, free, 2.0)
        samples = sampler.stop()
        expected = hold / (hold + free)
        print(f"hold {hold} free {free} ms (share {expected:.2f}): "
              f"{held_summary(samples, alone)}")


if __name__ == "__main__":
    main()
