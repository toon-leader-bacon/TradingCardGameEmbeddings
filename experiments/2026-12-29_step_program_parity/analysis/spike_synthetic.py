"""Compose-ahead spike, synthetic part (plans/compose_ahead.md, step 0).

On a small captured graph (many small kernels, ~10 ms of GPU work):
1. A pure-Python counter thread's rate idle, and while the main thread sits
   in CUDAGraph.replay() (does replay release the GIL?).
2. Host time in replay() against GPU time (events around it).
3. Capture while a poller thread queries and waits on CUDA events (the
   planner's only CUDA calls), in capture_error_mode "global" (torch's
   default) and "thread_local".

Run: python spike_synthetic.py  (prints a JSON summary)
"""

import json
import threading
import time

import torch

DEVICE = torch.device("cuda")
KERNELS = 600


class Counter(threading.Thread):
    """Counts in a pure-Python loop until stopped."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.count = 0
        self.stopped = False

    def run(self) -> None:
        while not self.stopped:
            self.count += 1


class Poller(threading.Thread):
    """Queries and waits on events recorded on a side stream, ~every 0.5 ms
    (the planner's bays' landed events)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stopped = False
        self.polls = 0
        self.error: BaseException | None = None
        stream = torch.cuda.Stream(DEVICE)
        self.events = []
        for _ in range(4):
            event = torch.cuda.Event()
            event.record(stream)
            self.events.append(event)
        torch.cuda.synchronize()

    def run(self) -> None:
        try:
            while not self.stopped:
                for event in self.events:
                    event.query()
                self.events[0].synchronize()
                self.polls += 1
                time.sleep(0.0005)
        except BaseException as error:  # noqa: B902 - reported
            self.error = error


def step(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """KERNELS small matmuls and adds."""
    for _ in range(KERNELS // 2):
        x = torch.tanh(x @ w)
    return x


def captured(x, w, mode: str):
    """A warmed-up graph of step, captured in mode."""
    side = torch.cuda.Stream(DEVICE)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step(x, w)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode=mode):
        step(x, w)
    return graph


def counter_rate(seconds: float, during=None) -> tuple[float, dict]:
    """The counter's counts a second, idle or while during() loops."""
    counter = Counter()
    counter.start()
    time.sleep(0.2)
    start_count, start = counter.count, time.perf_counter()
    extra: dict = {}
    if during is None:
        time.sleep(seconds)
    else:
        extra = during(seconds)
    rate = (counter.count - start_count) / (time.perf_counter() - start)
    counter.stopped = True
    counter.join()
    return rate, extra


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(512, 512, device=DEVICE)
    w = torch.randn(512, 512, device=DEVICE) / 512**0.5
    result: dict = {"device": torch.cuda.get_device_name(0), "kernels": KERNELS}

    graph = captured(x, w, "global")
    torch.cuda.synchronize()

    def replays(seconds: float) -> dict:
        host, gpu, n = 0.0, [], 0
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            before, after = torch.cuda.Event(True), torch.cuda.Event(True)
            before.record()
            t0 = time.perf_counter()
            graph.replay()
            host += time.perf_counter() - t0
            after.record()
            gpu.append((before, after))
            n += 1
            torch.cuda.synchronize()
        gpu_ms = sum(b.elapsed_time(a) for b, a in gpu) / n
        return {"replays": n, "host_ms_in_replay": 1000 * host / n, "gpu_ms": gpu_ms}

    def busy_python(seconds: float) -> dict:
        end = time.perf_counter() + seconds
        k = 0
        while time.perf_counter() < end:
            k += 1
        return {}

    result["replay_alone"] = replays(2.0)
    idle, _ = counter_rate(2.0)
    in_replay, extra = counter_rate(3.0, replays)
    in_python, _ = counter_rate(2.0, busy_python)
    result["counter_idle_per_s"] = idle
    result["counter_during_replay_per_s"] = in_replay
    result["counter_during_main_python_per_s"] = in_python
    result["replay_beside_counter"] = extra

    # Capture beside a polling thread, in each mode
    for mode in ("thread_local", "global"):
        poller = Poller()
        poller.start()
        time.sleep(0.05)
        outcome = "captured"
        try:
            g = captured(x, w, mode)
            g.replay()
            torch.cuda.synchronize()
        except BaseException as error:  # noqa: B902 - reported
            outcome = f"capture raised: {type(error).__name__}: {str(error)[:200]}"
        poller.stopped = True
        poller.join()
        result[f"capture_{mode}"] = {
            "outcome": outcome,
            "poller_polls": poller.polls,
            "poller_error": None if poller.error is None else repr(poller.error)[:200],
        }
        try:
            torch.cuda.synchronize()
        except BaseException as error:  # noqa: B902 - reported
            result[f"capture_{mode}"]["after"] = repr(error)[:200]
            break
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
