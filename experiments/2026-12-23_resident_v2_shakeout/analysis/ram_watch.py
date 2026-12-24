"""Run a command under a RAM watchdog: every 2 s, log free RAM and the
child's working set; stop the child if free RAM falls below a floor.

    python experiments/2026-12-23_resident_v2_shakeout/analysis/ram_watch.py \
        --csv <out.csv> --floor-gb 4 -- <command ...>

Exit status: the child's, or 99 when the watchdog stopped it.
"""

import argparse
import ctypes
import ctypes.wintypes as wintypes
import subprocess
import sys
import time

_GIB = 2**30


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD),
        ("load", wintypes.DWORD),
        ("total_phys", ctypes.c_ulonglong),
        ("avail_phys", ctypes.c_ulonglong),
        ("total_page", ctypes.c_ulonglong),
        ("avail_page", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("avail_virtual", ctypes.c_ulonglong),
        ("avail_extended", ctypes.c_ulonglong),
    ]


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("page_faults", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("quota_peak_paged", ctypes.c_size_t),
        ("quota_paged", ctypes.c_size_t),
        ("quota_peak_nonpaged", ctypes.c_size_t),
        ("quota_nonpaged", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t),
        ("peak_pagefile", ctypes.c_size_t),
    ]


def _free_gib() -> float:
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_phys / _GIB


def _working_set_gib(pid: int) -> tuple[float, float]:
    handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)
    if not handle:
        return 0.0, 0.0
    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        handle, ctypes.byref(counters), counters.cb
    )
    ctypes.windll.kernel32.CloseHandle(handle)
    return counters.working_set / _GIB, counters.pagefile / _GIB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", required=True)
    parser.add_argument("--floor-gb", type=float, default=4.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command

    child = subprocess.Popen(command)
    with open(args.csv, "w", encoding="utf-8") as out:
        out.write("time,free_gb,child_ws_gb,child_private_gb\n")
        while child.poll() is None:
            free = _free_gib()
            working, private = _working_set_gib(child.pid)
            out.write(f"{time.strftime('%H:%M:%S')},{free:.2f},{working:.2f},{private:.2f}\n")
            out.flush()
            if free < args.floor_gb:
                out.write(f"# stopped: free {free:.2f} GiB below {args.floor_gb}\n")
                child.kill()
                child.wait()
                return 99
            time.sleep(2)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
