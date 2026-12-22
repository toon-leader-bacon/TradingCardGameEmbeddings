"""GpuSleep: a measured GPU spin, for tests that show the host does not
wait for the GPU (queue a spin, do the host work, compare the host time
with the spin's measured length)."""

import torch

# Asked; the spin runs shorter at high clocks, so tests read measured_ms
SLEEP_MS = 200.0
_SPIN_CHUNK = 1_000_000_000
_PROBE_CYCLES = 10_000_000
_PROBES = 3
# ~44 ms at this GPU's fastest measured spin rate: a floor for when a
# busy GPU (other test workers) stretches every calibration probe
_MIN_CYCLES = 100_000_000
# ~0.9 s at the fastest rate: a cap, so a bad probe never spins for minutes
_MAX_CYCLES = 2_000_000_000
# A probe shorter than this did not spin (seen under parallel GPU load)
_MIN_PROBE_MS = 1.0


class GpuSleep:
    """A GPU spin queued on the current stream, with events around it:
    its real length is read after a synchronize (the spin's rate varies
    with the GPU's clocks, so the asked length is only a guide)."""

    def __init__(self, milliseconds: float) -> None:
        """Queue the spin. Inputs: milliseconds (asked). Side effects:
        synchronizes to calibrate, then queues the spin and its
        events on the current stream. Exceptions: none (needs CUDA)."""
        # Warm the spin kernel: its first launch loads it, which a
        # calibration would count as spin time
        torch.cuda._sleep(1)
        rate = _cycles_per_ms()
        cycles = min(max(rate * milliseconds, _MIN_CYCLES), _MAX_CYCLES)
        self._start, self._end = (
            torch.cuda.Event(enable_timing=True) for _ in range(2)
        )
        self._start.record()
        # In chunks: a spin of 2**31 cycles or more runs no time at all
        cycles = int(cycles)
        while cycles > 0:
            torch.cuda._sleep(min(cycles, _SPIN_CHUNK))
            cycles -= _SPIN_CHUNK
        self._end.record()

    def measured_ms(self) -> float:
        """The spin's real length. Inputs: none. Output: milliseconds.
        Side effects: waits for the spin's end. Exceptions: none."""
        self._end.synchronize()
        return float(self._start.elapsed_time(self._end))


def _cycles_per_ms() -> float:
    """The spin's rate now: the fastest of _PROBES short probes (another
    process's work on the GPU only makes a probe slower), ignoring a
    probe that did not spin; 0 when none did (the caller's floor holds).

    Private helper - single caller is GpuSleep.
    Inputs: none. Output: cycles per millisecond. Side effects:
    synchronizes. Exceptions: none.
    """
    result = 0.0
    for _ in range(_PROBES):
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        torch.cuda._sleep(_PROBE_CYCLES)
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
        if elapsed >= _MIN_PROBE_MS:
            result = max(result, _PROBE_CYCLES / elapsed)
    return result
