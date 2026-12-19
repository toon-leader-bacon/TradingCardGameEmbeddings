"""Measure every card's chunk tree, as plans/chunk_forest.md part 1
defines it (NOTEBOOK.md, Method). Reads the card binders only; writes
raw per-card and per-key tables plus run_info.json (provenance) to the
run directory under data/runs/. summarise.py turns those into results/.

    PYTHONPATH=. python experiments/2026-12-19_chunk_forest_shape/analysis/measure.py \
        --config experiments/2026-12-19_chunk_forest_shape/configs/measure.yaml

Tree (the plan's definition):
- depth 0: the root, serialize_card_to_json(card);
- depth 1: one node per top-level key, field_text(key, value);
- deeper: a dict value has one child per key; a list holding any dict or
  list has one child per element; scalars, lists of scalars and empty
  containers are leaves. A top-level key holding ".", "[" or "]" is not
  expanded (the plan keeps its spelling).
- a deeper node's text is field_text(concrete path, value); its key is
  the path with list indices as [*]. Segments below depth 1 escape
  "\\", ".", "[" and "]" with a backslash.

The control: depth 0 must equal WholeCardChunker's chunk and depth 1
FieldChunker's chunks, text for text, on every card.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_chunking.card_text import (
    field_text,
    serialize_card_to_json,
)
from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.data_refinement.card_chunking.chunkers import chunker_of
from src.schema.card import GenericCard
from src.schema.game_id import GameId

SPECIAL = (".", "[", "]")
MAX_LEVEL_COLUMNS = 12


@dataclass(frozen=True)
class Node:
    """One node of a card's tree."""

    depth: int
    top_key: str | None
    wildcard_key: str | None
    concrete_text: str
    wildcard_text: str
    is_leaf: bool


def escaped(segment: str) -> str:
    """A JSON key as a path segment below depth 1."""
    out = segment.replace("\\", "\\\\")
    for character in SPECIAL:
        out = out.replace(character, "\\" + character)
    return out


def is_expandable(value: Any) -> bool:
    """Whether value has children: a non-empty dict, or a list holding
    any dict or list."""
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return any(isinstance(item, (dict, list)) for item in value)
    return False


def children_of(value: Any) -> list[tuple[str, str, Any]]:
    """(concrete suffix, wildcard suffix, child value) per child."""
    if isinstance(value, dict):
        return [("." + escaped(k), "." + escaped(k), v) for k, v in value.items()]
    return [(f"[{i}]", "[*]", v) for i, v in enumerate(value)]


def tree_of(raw: dict, root_text: str) -> list[Node]:
    """The nodes of a card whose raw_content is raw, breadth-first."""
    nodes = [Node(0, None, None, root_text, root_text, not raw)]
    frontier: list[tuple[int, str, str, str, Any, bool]] = []
    for key, value in raw.items():
        expandable = is_expandable(value) and not any(c in key for c in SPECIAL)
        frontier.append((1, key, key, key, value, expandable))
    while frontier:
        following = []
        for depth, top, concrete, wildcard, value, expandable in frontier:
            nodes.append(
                Node(
                    depth,
                    top,
                    wildcard,
                    field_text(concrete, value),
                    field_text(wildcard, value),
                    not expandable,
                )
            )
            if expandable:
                for c_suffix, w_suffix, child in children_of(value):
                    following.append(
                        (
                            depth + 1,
                            top,
                            concrete + c_suffix,
                            wildcard + w_suffix,
                            child,
                            is_expandable(child),
                        )
                    )
        frontier = following
    return nodes


def recursive_shape(raw: dict) -> tuple[int, int, int]:
    """(nodes, leaves, deepest depth) of raw's tree, counted depth-first
    from the definition, independently of tree_of (the structure check)."""

    def walk(value: Any, depth: int, expandable: bool) -> tuple[int, int, int]:
        if not expandable:
            return 1, 1, depth
        items = value.values() if isinstance(value, dict) else value
        nodes, leaves, deepest = 1, 0, depth
        for child in items:
            n, leaf, d = walk(child, depth + 1, is_expandable(child))
            nodes, leaves, deepest = nodes + n, leaves + leaf, max(deepest, d)
        return nodes, leaves, deepest

    if not raw:
        return 1, 1, 0
    nodes, leaves, deepest = 1, 0, 0
    for key, value in raw.items():
        expandable = is_expandable(value) and not any(c in key for c in SPECIAL)
        n, leaf, d = walk(value, 1, expandable)
        nodes, leaves, deepest = nodes + n, leaves + leaf, max(deepest, d)
    return nodes, leaves, deepest


FIXTURE = {
    "name": "Bolt",
    "a.b": {"x": 1},
    "x[1]": {"y": 2},
    "attacks": [{"name": "Zap", "cost": ["Fire", "Colorless"]}, "plain"],
    "legal": {"std": "yes", "odd.key": [1, 2], "b[k]\\": 3, "empty": {}},
    "tags": ["x", "y"],
    "grid": [[[1], 2]],
}
FIXTURE_TEXTS = [
    '"name":"Bolt"',
    '"a.b":{"x":1}',
    '"x[1]":{"y":2}',
    '"attacks":[{"name":"Zap","cost":["Fire","Colorless"]},"plain"]',
    '"legal":{"std":"yes","odd.key":[1,2],"b[k]\\\\":3,"empty":{}}',
    '"tags":["x","y"]',
    '"grid":[[[1],2]]',
    '"attacks[0]":{"name":"Zap","cost":["Fire","Colorless"]}',
    '"attacks[1]":"plain"',
    '"legal.std":"yes"',
    '"legal.odd\\\\.key":[1,2]',
    '"legal.b\\\\[k\\\\]\\\\\\\\":3',
    '"legal.empty":{}',
    '"grid[0]":[[1],2]',
    '"attacks[0].name":"Zap"',
    '"attacks[0].cost":["Fire","Colorless"]',
    '"grid[0][0]":[1]',
    '"grid[0][1]":2',
]


def check_fixture() -> None:
    """A hand-written card covering the definition's cases (top-level
    keys holding "." and "[", a list mixing a dict and a scalar, nested
    lists, lists of scalars, an empty dict, nested keys needing escapes
    of ".", "[", "]" and a backslash), its node texts written out by
    hand; raises if tree_of disagrees."""
    nodes = tree_of(FIXTURE, "<root>")
    texts = [n.concrete_text for n in nodes[1:]]
    if texts != FIXTURE_TEXTS:
        raise AssertionError(f"fixture tree differs:\n{texts}\n{FIXTURE_TEXTS}")
    keys = {n.wildcard_key for n in nodes if n.depth == 3}
    if keys != {"attacks[*].name", "attacks[*].cost", "grid[*][*]"}:
        raise AssertionError(f"fixture wildcard keys differ: {keys}")
    if recursive_shape(FIXTURE) != (len(nodes), sum(n.is_leaf for n in nodes), 3):
        raise AssertionError("fixture recursive shape differs")


def digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def frontier_size(
    level_counts: Counter, leaf_counts: Counter, depth: int, max_depth: int
) -> int:
    """Nodes at depth plus leaves reached sooner; depth -1 = every leaf."""
    if depth < 0 or depth > max_depth:
        return sum(leaf_counts.values())
    return level_counts[depth] + sum(n for d, n in leaf_counts.items() if d < depth)


class GameTally:
    """Per-game accumulators over distinct texts and keys."""

    def __init__(self) -> None:
        self.concrete: dict[int, set[bytes]] = defaultdict(set)
        self.wildcard: dict[int, set[bytes]] = defaultdict(set)
        self.concrete_chars: Counter = Counter()
        self.nodes: Counter = Counter()
        self.keys: dict[str, dict] = {}
        self.top_level_special: Counter = Counter()
        self.deep_special: Counter = Counter()
        self.top_level_keys: set[str] = set()
        self.deep_keys: set[str] = set()
        self.control_mismatches = 0
        self.control_examples: list[str] = []
        self.structure_mismatches = 0
        self.structure_examples: list[str] = []
        self.width_shrinks = 0

    def key_entry(self, key: str, depth: int) -> dict:
        return self.keys.setdefault(
            key,
            {
                "depth": depth,
                "cards": 0,
                "nodes": 0,
                "max_per_card": 0,
                "cards_repeated": 0,
                "leaves_per_card": [],
            },
        )


def measure_card(
    card: GenericCard, tally: GameTally, game: GameId, depths: list[int]
) -> dict:
    whole = chunker_of(ChunkerKind.WHOLE_CARD).chunks_of(card)
    fields = chunker_of(ChunkerKind.FIELD).chunks_of(card)
    nodes = tree_of(card.raw_content, serialize_card_to_json(card))
    depth_one = [n.concrete_text for n in nodes if n.depth == 1]
    if depth_one != [c.text for c in fields] or (
        whole and nodes[0].concrete_text != whole[0].text
    ):
        tally.control_mismatches += 1
        if len(tally.control_examples) < 5:
            tally.control_examples.append(str(card.nocab_uuid))

    levels: Counter = Counter()
    leaves: Counter = Counter()
    per_key: Counter = Counter()
    leaves_under_top: Counter = Counter()
    chars = 0
    for node in nodes:
        levels[node.depth] += 1
        tally.nodes[node.depth] += 1
        if node.is_leaf:
            leaves[node.depth] += 1
            if node.top_key is not None:
                leaves_under_top[node.top_key] += 1
        h = digest(node.concrete_text)
        if h not in tally.concrete[node.depth]:
            tally.concrete[node.depth].add(h)
            tally.concrete_chars[node.depth] += len(node.concrete_text)
        tally.wildcard[node.depth].add(digest(node.wildcard_text))
        chars += len(node.concrete_text)
        if node.wildcard_key is not None:
            per_key[(node.wildcard_key, node.depth)] += 1
            if node.depth == 1:
                tally.top_level_keys.add(node.wildcard_key)
                if any(c in node.wildcard_key for c in SPECIAL):
                    tally.top_level_special[node.wildcard_key] += 1
            else:
                tally.deep_keys.add(node.wildcard_key)
                if "\\" in node.wildcard_key:
                    tally.deep_special[node.wildcard_key] += 1
    for (key, depth), count in per_key.items():
        entry = tally.key_entry(key, depth)
        entry["cards"] += 1
        entry["nodes"] += count
        entry["max_per_card"] = max(entry["max_per_card"], count)
        entry["cards_repeated"] += count > 1
        if depth == 1:
            entry["leaves_per_card"].append(leaves_under_top[key])

    max_depth = max(levels)
    shape = (len(nodes), sum(leaves.values()), max_depth)
    if shape != recursive_shape(card.raw_content):
        tally.structure_mismatches += 1
        if len(tally.structure_examples) < 5:
            tally.structure_examples.append(str(card.nocab_uuid))
    widths = [frontier_size(levels, leaves, d, max_depth) for d in range(max_depth + 2)]
    tally.width_shrinks += any(b < a for a, b in zip(widths, widths[1:]))
    row = {
        "game": game.value,
        "nocab_uuid": str(card.nocab_uuid),
        "name": card.name,
        "max_depth": max_depth,
        "nodes": len(nodes),
        "leaves": sum(leaves.values()),
        "chars": chars,
        "repeated_key_max": max((c for (_, d), c in per_key.items()), default=0),
    }
    for depth in depths:
        row[f"frontier_{depth}" if depth >= 0 else "frontier_all_leaves"] = (
            frontier_size(levels, leaves, depth, max_depth)
        )
    for depth in range(MAX_LEVEL_COLUMNS):
        row[f"level_{depth}"] = levels.get(depth, 0)
    return row


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out or Path("data/runs") / config["experiment"] / config["run"]
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    info = {
        "started": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "git": git_state(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "libraries": {"pyyaml": yaml.__version__},
        "exit_status": "running",
        "games": {},
    }
    try:
        check_fixture()
        measure_all(config, out, info)
        info["exit_status"] = 0
    except BaseException as error:
        info["exit_status"] = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        info["ended"] = datetime.now(timezone.utc).isoformat()
        info["seconds"] = round(time.time() - started, 1)
        (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"done in {info['seconds']} s -> {out}")
    return 0


def measure_all(config: dict, out: Path, info: dict) -> None:
    """Measure every configured game; write the raw tables into out."""
    (out / "run_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    directory = Path(config["cards_directory"])
    paths = sorted(
        p
        for p in directory.glob("*.jsonl")
        if not p.name.endswith(".alias_ledger.jsonl")
    )
    if config["games"] != "all":
        paths = [p for p in paths if p.stem in config["games"]]
    card_rows: list[dict] = []
    key_rows: list[dict] = []
    distinct_rows: list[dict] = []
    for path in paths:
        game = GameId(path.stem)
        game_started = time.time()
        binder = CardBinder.load([path])
        unknown = CardBinder.unknown_card_uuid(game)
        tally = GameTally()
        cards = 0
        for card in binder.all_cards(game):
            if card.nocab_uuid == unknown:
                continue
            card_rows.append(measure_card(card, tally, game, config["frontier_depths"]))
            cards += 1
        for depth in sorted(tally.nodes):
            distinct_rows.append(
                {
                    "game": game.value,
                    "depth": depth,
                    "nodes": tally.nodes[depth],
                    "distinct_concrete": len(tally.concrete[depth]),
                    "distinct_wildcard": len(tally.wildcard[depth]),
                    "distinct_concrete_chars": tally.concrete_chars[depth],
                    "wildcard_keys": sum(
                        1 for e in tally.keys.values() if e["depth"] == depth
                    ),
                }
            )
        for key, entry in tally.keys.items():
            leaves = sorted(entry.pop("leaves_per_card"))
            row = {
                "game": game.value,
                "key": key,
                **entry,
                "top_level_special": key in tally.top_level_special,
                "deep_escaped": key in tally.deep_special,
                "spelt_like_top_level_key": entry["depth"] > 1
                and key in tally.top_level_keys,
            }
            if leaves:
                rank = max(0, math.ceil(0.99 * len(leaves)) - 1)
                row["leaves_p99"] = leaves[min(len(leaves) - 1, rank)]
                row["leaves_max"] = leaves[-1]
            key_rows.append(row)
        info["games"][game.value] = {
            "cards": cards,
            "binder_version": binder.version_for(game),
            "control_mismatches": tally.control_mismatches,
            "control_examples": tally.control_examples,
            "structure_mismatches": tally.structure_mismatches,
            "structure_examples": tally.structure_examples,
            "width_shrinks": tally.width_shrinks,
            "top_level_keys_with_special": sorted(tally.top_level_special),
            "top_level_keys_shadowed_by_deep_paths": sorted(
                tally.top_level_keys & tally.deep_keys
            ),
            "seconds": round(time.time() - game_started, 1),
        }
        print(
            f"{game.value}: {cards} cards, {sum(tally.nodes.values())} nodes, "
            f"{info['games'][game.value]['seconds']} s, mismatches {tally.control_mismatches}",
            flush=True,
        )
        del binder, tally

    write_csv(out / "cards.csv.gz", card_rows)
    write_csv(out / "keys.csv", key_rows)
    write_csv(out / "distinct_nodes.csv", distinct_rows)


if __name__ == "__main__":
    sys.exit(main())
