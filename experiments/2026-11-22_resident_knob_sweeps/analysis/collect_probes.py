"""Join every probe's run outputs into results/probes.csv (one row per
probe and round) and results/probe_summary.csv (one row per probe).

    PYTHONPATH=. python experiments/2026-11-22_resident_knob_sweeps/analysis/collect_probes.py

Probes come from configs/<batch>/probes.csv (make_probe_configs.py); each
run is read from data/runs/2026-11-22_resident_knob_sweeps/<batch>/<probe>/.
A probe with no run directory is listed as "not run"; one without
latest/ as "failed or running".

The ranking statistic (NOTEBOOK.md, Method, "The ranking statistic"):
rank_stat = the macro mean of TEST deck_auc.heldout_anchor over the
trained games except Dominion (13 games), per round. The summary's
`final_rank_stat` (the final round's) is the one every rule uses;
`best_rank_stat` (the maximum over rounds) is a secondary column only.

Other columns, per round:
- mean.<scalar>: the trainer's macro means over all 14 trained games;
- <held-out game>.<scalar>: each TEST-tier held-out game (Gundam);
- test_loss_norm: mean normalized TEST loss over sources (rounds.csv);
- train_seconds (round_totals.csv), round_wall_seconds (between the
  log's round summary lines: training plus scoring and checkpoints),
  elapsed_wall_seconds (from the run's first log line);
- wall/host/gpu ms per step: medians of the round's timing.csv windows.
Per probe: head_parameters (latest/encoder.pt), vram peak and reserved
(samples.csv), x_build_seconds and the structure counts (run.log).
"""

import csv
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import yaml

from src.schema.game_id import GameId
from src.training.common.recording.encoder_files import load_checkpoint_holdout

EXPERIMENT = Path(__file__).resolve().parents[1]
RUNS_ROOT = Path("data/runs/2026-11-22_resident_knob_sweeps")
RESULTS = EXPERIMENT / "results"

RANK_SCALAR = "deck_auc.heldout_anchor"
RANK_EXCLUDED = {GameId.DOMINION.value}
MEAN_GAME = "mean"

_TIMESTAMP = re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+[+-]\d\d:\d\d)")
_ROUND_SUMMARY = re.compile(r"round (\d+): \d+ steps, ")
_X_BUILT = re.compile(r"X built: .* in ([\d.]+) s")
_STRUCTURE = re.compile(
    r": (\S+) (train|test): (\d+) kept, (\d+) dropped, largest (\d+)"
)


@dataclass
class ProbeRun:
    """One probe's run, as read from its directory."""

    batch: str
    probe: str
    knob: str
    value: str
    status: str = "not run"
    rounds: list[dict[str, object]] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)


# --- Reading one run --------------------------------------------------------


def read_csv(path: Path) -> list[dict[str, str]]:
    """The file's rows, or [] when it does not exist."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def held_out_games(run_dir: Path) -> set[str]:
    """Every held-out game of the run's holdout (latest/holdout.json)."""
    holdout = load_checkpoint_holdout(run_dir / "latest")
    return {game.value for game in holdout.held_out_games}


def round_scores(run_dir: Path, held_out: set[str]) -> dict[int, dict[str, object]]:
    """round -> {steps, rank_stat, mean.<scalar>..., <held-out>.<scalar>...}."""
    result: dict[int, dict[str, object]] = {}
    anchors: dict[int, list[float]] = {}
    for row in read_csv(run_dir / "scores.csv"):
        index, game, scalar = int(row["round_index"]), row["game"], row["scalar"]
        value = float(row["value"]) if row["value"] not in ("", "nan") else float("nan")
        entry = result.setdefault(index, {"steps": int(row["steps"])})
        if game == MEAN_GAME:
            entry[f"mean.{scalar}"] = value
        elif game in held_out:
            entry[f"{game}.{scalar}"] = value
        elif scalar == RANK_SCALAR and game not in RANK_EXCLUDED:
            anchors.setdefault(index, []).append(value)
    for index, values in anchors.items():
        result[index]["rank_stat"] = statistics.fmean(values)
        result[index]["rank_games"] = len(values)
    return result


def log_facts(run_dir: Path) -> dict[str, object]:
    """From run.log: start, round summary times, X build seconds and the
    structure counts."""
    start: datetime | None = None
    round_ends: dict[int, datetime] = {}
    x_build = 0.0
    kept = dropped = 0
    empty_sources: list[str] = []
    path = run_dir / "run.log"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stamp_match = _TIMESTAMP.match(line)
            if not stamp_match:
                continue
            stamp = datetime.fromisoformat(stamp_match.group(1))
            start = start or stamp
            if summary := _ROUND_SUMMARY.search(line):
                round_ends[int(summary.group(1))] = stamp
            elif built := _X_BUILT.search(line):
                x_build += float(built.group(1))
            elif structure := _STRUCTURE.search(line):
                source, split = structure.group(1), structure.group(2)
                kept_here, dropped_here = int(structure.group(3)), int(
                    structure.group(4)
                )
                if split == "train":
                    kept += kept_here
                    dropped += dropped_here
                if kept_here == 0:
                    empty_sources.append(f"{source}.{split}")
    return {
        "start": start,
        "round_ends": round_ends,
        "x_build_seconds": round(x_build, 1),
        "train_groups_kept": kept,
        "train_groups_dropped": dropped,
        "empty_sources": " ".join(empty_sources),
    }


def timing_medians(run_dir: Path) -> dict[int, dict[str, float]]:
    """round -> median wall, host and GPU-stream ms per step over its windows."""
    windows: dict[int, list[dict[str, str]]] = {}
    for row in read_csv(run_dir / "timing.csv"):
        windows.setdefault(int(row["round_index"]), []).append(row)
    return {
        index: {
            name: statistics.median(float(row[name]) for row in rows)
            for name in (
                "wall_ms_per_step",
                "host_ms_per_step",
                "gpu_stream_ms_per_step",
            )
        }
        for index, rows in windows.items()
    }


def head_parameters(run_dir: Path) -> int | None:
    """Trainable (embedding head) parameter count from latest/encoder.pt."""
    path = run_dir / "latest" / "encoder.pt"
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return sum(t.numel() for key, t in state.items() if ".embedding_head." in key)


def read_run(probe: ProbeRun) -> None:
    """Fill probe's status, rounds and summary from its run directory."""
    run_dir = RUNS_ROOT / probe.batch / probe.probe
    if not run_dir.exists():
        return
    if not (run_dir / "latest").exists():
        probe.status = "failed or running"
        return
    held_out = held_out_games(run_dir)
    scores = round_scores(run_dir, held_out)
    facts = log_facts(run_dir)
    timing = timing_medians(run_dir)
    totals = {int(r["round_index"]): r for r in read_csv(run_dir / "round_totals.csv")}
    losses: dict[int, list[float]] = {}
    for loss_row in read_csv(run_dir / "rounds.csv"):
        losses.setdefault(int(loss_row["round_index"]), []).append(
            float(loss_row["normalized_test_loss"])
        )

    # One row per round
    start = facts["start"]
    round_ends = facts["round_ends"]
    assert isinstance(round_ends, dict)
    previous_end = start
    for index in sorted(totals):
        end = round_ends.get(index)
        row: dict[str, object] = {"round_index": index, **scores.get(index, {})}
        row["train_seconds"] = round(float(totals[index]["seconds"]), 1)
        if end is not None and isinstance(start, datetime):
            row["round_wall_seconds"] = round((end - previous_end).total_seconds(), 1)
            row["elapsed_wall_seconds"] = round((end - start).total_seconds(), 1)
            previous_end = end
        if index in losses:
            row["test_loss_norm"] = statistics.fmean(losses[index])
        row.update(timing.get(index, {}))
        probe.rounds.append(row)

    # The probe's summary
    samples = read_csv(run_dir / "samples.csv")
    final = probe.rounds[-1] if probe.rounds else {}
    ranked = [r for r in probe.rounds if "rank_stat" in r]
    best = max(ranked, key=lambda r: _float(r["rank_stat"])) if ranked else {}
    probe.status = (
        "finished" if max_rounds_of(run_dir) == len(probe.rounds) else "partial"
    )
    probe.summary = {
        "rounds": len(probe.rounds),
        "final_rank_stat": final.get("rank_stat"),
        "best_rank_stat": best.get("rank_stat"),
        "best_round": best.get("round_index"),
        **{
            key: value
            for key, value in final.items()
            if key.startswith("mean.") or key.split(".")[0] in held_out
        },
        "final_test_loss_norm": final.get("test_loss_norm"),
        "run_wall_seconds": final.get("elapsed_wall_seconds"),
        "train_seconds": round(
            sum(_float(r["train_seconds"]) for r in probe.rounds), 1
        ),
        "median_wall_ms_per_step": _median_of(probe.rounds, "wall_ms_per_step"),
        "median_gpu_ms_per_step": _median_of(probe.rounds, "gpu_stream_ms_per_step"),
        "vram_peak_gib": max(
            (float(s["vram_peak_gib"]) for s in samples), default=None
        ),
        "vram_reserved_gib": max(
            (float(s["vram_reserved_gib"]) for s in samples), default=None
        ),
        "head_parameters": head_parameters(run_dir),
        "x_build_seconds": facts["x_build_seconds"],
        "train_groups_kept": facts["train_groups_kept"],
        "train_groups_dropped": facts["train_groups_dropped"],
        "empty_sources": facts["empty_sources"],
    }


def max_rounds_of(run_dir: Path) -> int | None:
    """schedule.max_rounds from the run's resident_config.yaml, or None."""
    path = run_dir / "resident_config.yaml"
    if not path.exists():
        return None
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return int(document["schedule"]["max_rounds"])


def _float(value: object) -> float:
    """A row value as a float (rows hold floats and ints as objects)."""
    assert isinstance(value, (int, float)), value
    return float(value)


def _median_of(rows: list[dict[str, object]], key: str) -> float | None:
    """The median of rows' key where present, or None."""
    values = [_float(r[key]) for r in rows if key in r]
    return statistics.median(values) if values else None


# --- All probes -------------------------------------------------------------


def probes() -> list[ProbeRun]:
    """Every probe listed in configs/*/probes.csv, in batch then file order."""
    result = []
    for listing in sorted((EXPERIMENT / "configs").glob("*/probes.csv")):
        for row in read_csv(listing):
            result.append(
                ProbeRun(row["batch"], row["probe"], row["knob"], row["value"])
            )
    return result


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows with the union of their keys as the header (first-seen order)."""
    header: list[str] = []
    for row in rows:
        header += [key for key in row if key not in header]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _ids(probe: ProbeRun) -> dict[str, object]:
    """The probe's identifying columns."""
    return {
        "batch": probe.batch,
        "probe": probe.probe,
        "knob": probe.knob,
        "value": probe.value,
    }


def main() -> None:
    all_probes = probes()
    for probe in all_probes:
        read_run(probe)
    per_round = [{**_ids(p), **r} for p in all_probes for r in p.rounds]
    summary = [{**_ids(p), "status": p.status, **p.summary} for p in all_probes]
    write_rows(RESULTS / "probes.csv", per_round)
    write_rows(RESULTS / "probe_summary.csv", summary)
    counts: dict[str, int] = {}
    for probe in all_probes:
        counts[probe.status] = counts.get(probe.status, 0) + 1
    print(f"{len(all_probes)} probes: {counts}; wrote {RESULTS}")


if __name__ == "__main__":
    main()
