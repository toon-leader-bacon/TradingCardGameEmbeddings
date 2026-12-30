"""Compose-ahead spike, real part (plans/compose_ahead.md, step 0).

Runs scripts/run_resident_training.py on a config with patches, by mode:
- timing:  each CUDAGraph.replay's host time and GPU time (events around it),
           and the run's other host time between replays; no extra thread.
- gil:     as timing, plus a pure-Python counter thread; its counts split
           into time inside replay() and outside (does replay release the GIL
           in the real step?).
- capture: a thread querying and waiting on CUDA events for the whole run
           (the planner's CUDA calls), with every torch.cuda.graph capture in
           capture_error_mode "thread_local".
Writes <out>.json at exit.

Run (project root): python spike_real.py <mode> <config.yaml> <out_prefix>
"""

import atexit
import functools
import json
import runpy
import sys
import threading
import time

import torch


class _Counter(threading.Thread):
    """Counts in a pure-Python loop until stopped. A spinning thread slows
    every GIL hand-off of the main thread (a run's loading stalled behind
    one), so it runs only over replays COUNT_FROM..COUNT_TO."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.count = 0
        self.stopped = False

    def run(self) -> None:
        while not self.stopped:
            self.count += 1


COUNT_FROM, COUNT_TO = 50, 250


class _Poller(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.polls = 0
        self.error: str | None = None
        self.events: list[torch.cuda.Event] = []

    def run(self) -> None:
        stream = torch.cuda.Stream()
        for _ in range(3):
            event = torch.cuda.Event()
            event.record(stream)
            self.events.append(event)
        try:
            while True:
                for event in self.events:
                    event.query()
                self.events[0].synchronize()
                self.polls += 1
                time.sleep(0.001)
        except BaseException as error:  # noqa: B902 - reported
            self.error = repr(error)[:300]


def main() -> None:
    mode, config, out = sys.argv[1], sys.argv[2], sys.argv[3]
    stats = {
        "mode": mode,
        "replays": 0,
        "host_s_in_replay": 0.0,
        "first_replay_at": None,
        "last_replay_end": None,
        "counter_in_replay": 0,
        "counter_outside": 0,
        "s_outside_between_replays": 0.0,
    }
    pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    counter = _Counter() if mode == "gil" else None
    poller = _Poller() if mode == "capture" else None
    last = {"end": None, "count": 0}

    original_replay = torch.cuda.CUDAGraph.replay

    def timed_replay(self):  # noqa: ANN001 - patch
        # The counter runs over replays COUNT_FROM..COUNT_TO only
        if counter is not None and stats["replays"] == COUNT_FROM:
            counter.start()
            time.sleep(0.05)
            last["end"], last["count"] = time.perf_counter(), counter.count
            stats["s_outside_between_replays"] = 0.0
            stats["counter_outside"] = 0
            stats["host_s_counted"] = 0.0
        counting = counter is not None and COUNT_FROM <= stats["replays"] < COUNT_TO
        if counter is not None and stats["replays"] == COUNT_TO:
            counter.stopped = True
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        start = time.perf_counter()
        count_start = counter.count if counter else 0
        if last["end"] is not None and (counting or counter is None):
            stats["s_outside_between_replays"] += start - last["end"]
            stats["counter_outside"] += count_start - last["count"]
        result = original_replay(self)
        end = time.perf_counter()
        after.record()
        count_end = counter.count if counter else 0
        stats["replays"] += 1
        stats["host_s_in_replay"] += end - start
        if counting:
            stats["counter_in_replay"] += count_end - count_start
            stats["host_s_counted"] += end - start
        stats["first_replay_at"] = stats["first_replay_at"] or start
        stats["last_replay_end"] = end
        last["end"], last["count"] = end, count_end
        if len(pairs) < 2000:
            pairs.append((before, after))
        return result

    torch.cuda.CUDAGraph.replay = timed_replay
    if mode == "capture":
        torch.cuda.graph = functools.partial(
            torch.cuda.graph, capture_error_mode="thread_local"
        )

    def report() -> None:
        try:
            torch.cuda.synchronize()
            gpu = [b.elapsed_time(a) for b, a in pairs]
            stats["gpu_ms_per_replay_mean"] = sum(gpu) / len(gpu) if gpu else None
            stats["gpu_ms_samples"] = len(gpu)
        except BaseException as error:  # noqa: B902 - reported
            stats["gpu_error"] = repr(error)[:300]
        n = max(stats["replays"], 1)
        stats["host_ms_in_replay_mean"] = 1000 * stats["host_s_in_replay"] / n
        stats["host_ms_outside_mean"] = 1000 * stats["s_outside_between_replays"] / n
        if counter is not None:
            stats["counter_rate_in_replay"] = stats["counter_in_replay"] / max(
                stats.get("host_s_counted", 0.0), 1e-9
            )
            stats["counter_rate_outside"] = stats["counter_outside"] / max(
                stats["s_outside_between_replays"], 1e-9
            )
            stats["counter_rate_idle"] = idle_rate
        if poller is not None:
            stats["poller_polls"] = poller.polls
            stats["poller_error"] = poller.error
        with open(out + ".json", "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)

    atexit.register(report)

    # The counter's idle rate, on a twin thread before the run starts
    idle_rate = None
    if counter is not None:
        twin = _Counter()
        twin.start()
        time.sleep(0.3)
        c0, t0 = twin.count, time.perf_counter()
        time.sleep(2.0)
        idle_rate = (twin.count - c0) / (time.perf_counter() - t0)
        twin.stopped = True
        twin.join()
    if poller is not None:
        poller.start()

    sys.argv = ["scripts/run_resident_training.py", config]
    runpy.run_path("scripts/run_resident_training.py", run_name="__main__")


if __name__ == "__main__":
    main()
