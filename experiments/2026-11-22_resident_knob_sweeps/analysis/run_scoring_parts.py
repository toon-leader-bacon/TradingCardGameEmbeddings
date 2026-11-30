"""Run a score_encoders config as several smaller processes (workaround for
the scorer's memory growth with encoder count; src/evaluation/TODO.md).

    python <experiment>/analysis/run_scoring_parts.py <config.yaml> <part size> [--final]

Run from the project root. Writes, under
data/runs/2026-11-22_resident_knob_sweeps/scoring/, parts/<config stem>_partN.yaml (same settings, a slice of the
encoders), runs each in turn with the scorer, and logs per part: exit code,
seconds, free RAM at start and its minimum during the part (sampled every
2 s through GlobalMemoryStatusEx). Stops at the first failing part.
"""

import ctypes
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

HERE = Path("data/runs/2026-11-22_resident_knob_sweeps/scoring").resolve()
PY = "G:/Projects/venvs/tcg-rocm/Scripts/python.exe"


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def free_gb() -> float:
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.ullAvailPhys / 2**30


def main() -> int:
    config_path, size = Path(sys.argv[1]), int(sys.argv[2])
    final = "--final" in sys.argv[3:]
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    encoders = document["encoders"]
    parts = [encoders[i : i + size] for i in range(0, len(encoders), size)]
    log = HERE / f"{config_path.stem}{'_final' if final else ''}_parts.log"
    for index, part in enumerate(parts, start=1):
        part_doc = dict(document, encoders=part)
        part_path = HERE / "parts" / f"{config_path.stem}_part{index}.yaml"
        part_path.write_text(
            yaml.safe_dump(part_doc, sort_keys=False), encoding="utf-8"
        )
        console = (
            HERE
            / f"{config_path.stem}{'_final' if final else ''}_part{index}_console.log"
        )
        command = [PY, "scripts/score_encoders.py", str(part_path)] + (
            ["--final"] if final else []
        )
        start_free, low = free_gb(), [free_gb()]
        done = threading.Event()

        def sample() -> None:
            while not done.wait(2.0):
                low[0] = min(low[0], free_gb())

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        began = time.time()
        with console.open("w", encoding="utf-8") as handle:
            code = subprocess.call(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env={**__import__("os").environ, "PYTHONPATH": "."},
            )
        done.set()
        sampler.join()
        labels = [entry["label"] for entry in part]
        line = (
            f"part {index}/{len(parts)} exit {code} {time.time() - began:.0f} s "
            f"free RAM start {start_free:.1f} GB min {low[0]:.1f} GB "
            f"(job about {start_free - low[0]:.1f} GB) encoders {labels}"
        )
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + line + "\n")
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
