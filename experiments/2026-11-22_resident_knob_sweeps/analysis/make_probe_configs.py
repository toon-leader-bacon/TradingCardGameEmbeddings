"""Write one launch config per probe: configs/base.yaml plus the probe's
changes, into configs/<batch>/<probe>.yaml, each with its own
run_directory (data/runs/2026-11-22_resident_knob_sweeps/<batch>/<probe>).

    PYTHONPATH=. python <experiment>/analysis/make_probe_configs.py --batch 0
    PYTHONPATH=. python <experiment>/analysis/make_probe_configs.py --batch 2 \
        --head-lr 1e-3 --temperature 0.07

Each batch folder also gets probes.csv (batch, probe, knob, value), which
collect_probes.py joins to the runs. Batch 2 is centred on (head_lr,
temperature): the base's, or batch 1's winning cell after the
re-centring rule (NOTEBOOK.md, Method). Every probe changes only what
its name says, as the Method tables define it.
A config is refused if it does not parse (parse_resident_config), so a
typo fails here, not in the night's queue.
"""

import argparse
import copy
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from src.training.resident_training.resident_config import parse_resident_config

EXPERIMENT = Path(__file__).resolve().parents[1]
BASE_CONFIG = EXPERIMENT / "configs" / "base.yaml"
RUNS_ROOT = "data/runs/2026-11-22_resident_knob_sweeps"

BASE_B = 1024
BASE_LR = 3.0e-4
BASE_TEMPERATURE = 0.07

# The variant ladder (Method, "Input variant ladder"): slot i = LADDER[i]
LADDER: list[dict[str, Any]] = [
    {"name": "canonical", "weight": 1, "steps": []},
    {"name": "low", "weight": 1, "steps": [{"mask_random_keys": 1}]},
    {"name": "medium", "weight": 1, "steps": ["mask_deck_fields"]},
    {
        "name": "high",
        "weight": 1,
        "steps": ["mask_deck_fields", {"mask_random_keys": 1}, "shuffle_keys"],
    },
    {"name": "shuffle", "weight": 1, "steps": ["shuffle_keys"]},
    {"name": "low2", "weight": 1, "steps": [{"mask_random_keys": 2}]},
    {
        "name": "low_shuffle",
        "weight": 1,
        "steps": [{"mask_random_keys": 1}, "shuffle_keys"],
    },
    {
        "name": "high2",
        "weight": 1,
        "steps": ["mask_deck_fields", {"mask_random_keys": 2}, "shuffle_keys"],
    },
]
LADDER_SLOTS = {1: [0], 2: [0, 2], 4: [0, 1, 2, 3], 8: list(range(8))}

Config = dict[str, Any]
Change = Callable[[Config], None]


@dataclass(frozen=True)
class Probe:
    """One run: its name, the knob it probes and that knob's value (for
    collect_probes.py), and the in-place changes made to a copy of the
    base document."""

    name: str
    knob: str
    value: str
    changes: tuple[Change, ...]


# --- The changes -----------------------------------------------------------


def set_key(dotted: str, value: Any) -> Change:
    """A change setting document[dotted] (dotted path of dict keys)."""

    def change(config: Config) -> None:
        *parents, last = dotted.split(".")
        node = config
        for key in parents:
            node = node[key]
        node[last] = value

    return change


def drop_sources(names: tuple[str, ...]) -> Change:
    """Remove the named sources ("<game>.<kind>"): sources the --check
    found empty at this probe's structure (NOTEBOOK.md, Prerequisite 6)."""

    def change(config: Config) -> None:
        config["sources"] = [
            s for s in config["sources"] if f"{s['game']}.{s['positives']}" not in names
        ]

    return change


# Sources the 2026-11-22 --check found with no group left, per probe
EMPTY_AT_CHECK: dict[str, tuple[str, ...]] = {
    "cos0.99": (
        "slay_the_spire_2.teacher_neighbours",
        "star_wars_unlimited.teacher_neighbours",
        "dominion.teacher_neighbours",
    ),
    "cos0.95": ("dominion.teacher_neighbours",),
}


def drop_kind(kind: str) -> Change:
    """Remove every source of a kind, its positives: entry, and the
    teacher block once no teacher_neighbours source is left."""

    def change(config: Config) -> None:
        config["sources"] = [s for s in config["sources"] if s["positives"] != kind]
        config["positives"].pop(kind, None)
        if kind == "teacher_neighbours":
            config.pop("teacher", None)

    return change


def scale_kind(kind: str, factor: float) -> Change:
    """Multiply every source weight of a kind by factor."""

    def change(config: Config) -> None:
        for source in config["sources"]:
            if source["positives"] == kind:
                source["weight"] = source["weight"] * factor

    return change


def game_weights(weight_of: Callable[[float], float]) -> Change:
    """Re-weight every game: each source's weight becomes
    weight_of(its game's base decks weight) times its share of the base
    (decks 1, teacher 1, self pairs 1/4), so the within-game mix holds."""

    def change(config: Config) -> None:
        base_of = {
            s["game"]: s["weight"]
            for s in config["sources"]
            if s["positives"] == "decks"
        }
        for source in config["sources"]:
            game_base = base_of[source["game"]]
            source["weight"] = source["weight"] / game_base * weight_of(game_base)

    return change


def batch_size(b: int, centre_lr: float) -> Change:
    """B at k = 2 (groups_per_batch = B / 2), head_lr scaled by sqrt(B / 1,024)."""

    def change(config: Config) -> None:
        config["sampler"]["groups_per_batch"] = b // 2
        config["optimizer"]["head_lr"] = centre_lr * math.sqrt(b / BASE_B)

    return change


def group_size(k: int) -> Change:
    """k at fixed B; self pairs off at k >= 8 (they need V >= k)."""

    def change(config: Config) -> None:
        config["sampler"]["cards_per_group"] = k
        config["sampler"]["groups_per_batch"] = BASE_B // k
        if k > len(config["inputs"]["recipes"]):
            drop_kind("self_pairs")(config)

    return change


def variant_count(v: int) -> Change:
    """V from the ladder; V = 1 also turns self pairs off."""

    def change(config: Config) -> None:
        config["inputs"]["recipes"] = [
            copy.deepcopy(LADDER[i]) for i in LADDER_SLOTS[v]
        ]
        if v == 1:
            drop_kind("self_pairs")(config)

    return change


def self_pair_ratio(data: float, self_pairs: float) -> Change:
    """DATA:self_pairs = data:self_pairs (base 8:1): self-pair weight per
    game = (decks + teacher weight) * self_pairs / data."""

    def change(config: Config) -> None:
        data_weight: dict[str, float] = {}
        for source in config["sources"]:
            if source["positives"] != "self_pairs":
                data_weight[source["game"]] = (
                    data_weight.get(source["game"], 0) + source["weight"]
                )
        for source in config["sources"]:
            if source["positives"] == "self_pairs":
                source["weight"] = data_weight[source["game"]] * self_pairs / data

    return change


def decks_teacher(decks: float, teacher: float) -> Change:
    """decks : teacher within each game, the game's data total kept."""
    total = decks + teacher

    def change(config: Config) -> None:
        scale_kind("decks", 2 * decks / total)(config)
        scale_kind("teacher_neighbours", 2 * teacher / total)(config)

    return change


def tag(value: float) -> str:
    """A number as a short file-name tag: 3e-4 -> 3e-4, 0.07 -> 0.07."""
    text = f"{value:g}"
    return text.replace("e-0", "e-").replace("+", "")


# --- The batches -----------------------------------------------------------


def batch_0() -> list[Probe]:
    """The base on seeds 0-4."""
    return [
        Probe(f"base_s{seed}", "seed", str(seed), (set_key("seed", seed),))
        for seed in range(5)
    ]


def batch_1() -> list[Probe]:
    """The learning-rate x temperature grid, less the base cell (batch 0's s0)."""
    result = []
    for lr in (3e-5, 1e-4, 3e-4, 1e-3, 3e-3):
        for temperature in (0.0175, 0.035, 0.07, 0.14, 0.28):
            if (lr, temperature) == (BASE_LR, BASE_TEMPERATURE):
                continue
            changes = (
                set_key("optimizer.head_lr", lr),
                set_key("loss.temperature", temperature),
            )
            name = f"lr{tag(lr)}_t{tag(temperature)}"
            result.append(
                Probe(
                    name, "head_lr x temperature", f"{lr:g} x {temperature:g}", changes
                )
            )
    return result


def batch_2(lr: float) -> list[Probe]:
    """One knob at a time around the centre (lr here; the caller sets the
    centre's lr and temperature on every probe first)."""
    result: list[Probe] = []
    result += [
        Probe(f"B{b}", "batch size B", str(b), (batch_size(b, lr),))
        for b in (128, 256, 512, 2048, 4096, 8192)
    ]
    result += [
        Probe(f"k{k}", "group size k", str(k), (group_size(k),)) for k in (4, 8, 16)
    ]
    result.append(
        Probe("self_off", "DATA:self_pairs", "off", (drop_kind("self_pairs"),))
    )
    result += [
        Probe(f"self_{d}to{s}", "DATA:self_pairs", f"{d}:{s}", (self_pair_ratio(d, s),))
        for d, s in ((16, 1), (4, 1), (2, 1), (1, 1), (1, 4))
    ]
    result.append(
        Probe(
            "decks_only",
            "decks:teacher",
            "decks only",
            (decks_teacher(1, 0), drop_kind("teacher_neighbours")),
        )
    )
    result += [
        Probe(
            f"decks_teacher_{d}to{t}",
            "decks:teacher",
            f"{d}:{t}",
            (decks_teacher(d, t),),
        )
        for d, t in ((4, 1), (1, 4))
    ]
    result.append(
        Probe(
            "teacher_only",
            "decks:teacher",
            "teacher only",
            (decks_teacher(0, 1), drop_kind("decks")),
        )
    )
    result += [
        Probe(
            f"topk{k}",
            "teacher top_k",
            str(k),
            (set_key("teacher.neighbours", {"kind": "top_k", "k": k}),),
        )
        for k in (4, 8, 16, 64, 128)
    ]
    result += [
        Probe(
            f"cos{tag(c)}",
            "teacher cosine_threshold",
            f"{c:g}",
            (
                set_key(
                    "teacher.neighbours",
                    {
                        "kind": "cosine_threshold",
                        "min_cosine": c,
                        "max_neighbours": 128,
                    },
                ),
            ),
        )
        for c in (0.99, 0.95, 0.9, 0.8, 0.6, 0.4)
    ]
    kl = set_key("positives.teacher_neighbours.loss", "teacher_kl")
    result.append(Probe("teacher_kl", "teacher loss", "teacher_kl", (kl,)))
    result.append(
        Probe(
            "teacher_kl_w2048",
            "teacher loss x width",
            "teacher_kl x 2048",
            (kl, set_key("model.mlp_hidden_dim", 2048)),
        )
    )
    result.append(
        Probe(
            "weighted_neighbours",
            "weighted_neighbours",
            "on",
            (set_key("positives.teacher_neighbours.weighted_neighbours", True),),
        )
    )
    result += [
        Probe(f"width{w}", "width", str(w), (set_key("model.mlp_hidden_dim", w),))
        for w in (128, 256, 1024, 2048, 4096)
    ]
    result += [
        Probe(f"depth{d}", "depth", str(d), (set_key("model.mlp_num_blocks", d),))
        for d in (1, 2, 6, 12)
    ]
    result += [
        Probe(
            f"out{o}",
            "output dimension",
            str(o),
            (set_key("model.card_embedding_size", o),),
        )
        for o in (64, 128, 512, 1024)
    ]
    result += [
        Probe(f"tdim{d}", "teacher dim", str(d), (set_key("teacher.method.dim", d),))
        for d in (32, 64, 256, 512)
    ]
    # proportional to cards: the base weights are about sqrt(cards), so their square
    result.append(
        Probe(
            "balance_cards",
            "game balance",
            "cards",
            (game_weights(lambda w: w * w / 16),),
        )
    )
    result.append(
        Probe(
            "balance_uniform",
            "game balance",
            "uniform",
            (game_weights(lambda w: 50.0),),
        )
    )
    result += [
        Probe(f"V{v}", "variants V", str(v), (variant_count(v),)) for v in (1, 2, 8)
    ]
    result += [
        Probe(
            f"width{w}_lr{tag(lr * f)}",
            "width x head_lr",
            f"{w} x {lr * f:.3g}",
            (set_key("model.mlp_hidden_dim", w), set_key("optimizer.head_lr", lr * f)),
        )
        for w in (128, 4096)
        for f in (1 / 3, 3)
    ]
    return result


def batch_3(lr: float) -> list[Probe]:
    """Follow-ups to batch 2 around the same centre (NOTEBOOK.md Log,
    2026-11-25): (A) depth x training length, (B) more seeds on three
    decision points, (C) the two open edges, (D) two flat knobs on a
    deeper head. Listed in run order."""
    result: list[Probe] = []
    # (A) depth x training length: rounds of 10k steps, cosine over the whole run
    for depth in (3, 6, 12):
        for rounds in (20, 30):
            name = (
                f"steps{rounds * 10}k"
                if depth == 3
                else f"depth{depth}_steps{rounds * 10}k"
            )
            result.append(
                Probe(
                    name,
                    "depth x steps",
                    f"{depth} x {rounds * 10}k",
                    (
                        set_key("model.mlp_num_blocks", depth),
                        set_key("schedule.max_rounds", rounds),
                    ),
                )
            )
    result.append(
        Probe(
            "depth24",
            "depth x steps",
            "24 x 100k",
            (set_key("model.mlp_num_blocks", 24),),
        )
    )
    # (B) seeds 1 and 2 of three batch 2 probes
    repeats: list[tuple[str, str, str, tuple[Change, ...]]] = [
        ("depth6", "depth", "6", (set_key("model.mlp_num_blocks", 6),)),
        (
            "decks_only",
            "decks:teacher",
            "decks only",
            (decks_teacher(1, 0), drop_kind("teacher_neighbours")),
        ),
        ("self_2to1", "DATA:self_pairs", "2:1", (self_pair_ratio(2, 1),)),
    ]
    for name, knob, value, changes in repeats:
        for seed in (1, 2):
            result.append(
                Probe(
                    f"{name}_s{seed}",
                    knob,
                    f"{value} seed {seed}",
                    (*changes, set_key("seed", seed)),
                )
            )
    # (C) the two edges where batch 1's best value sat at the end of its range
    result.append(
        Probe(
            "t0.00875",
            "temperature",
            "0.00875",
            (set_key("loss.temperature", 0.00875),),
        )
    )
    result.append(
        Probe(
            f"lr{tag(lr * 3)}",
            "head_lr",
            f"{lr * 3:.3g}",
            (set_key("optimizer.head_lr", lr * 3),),
        )
    )
    # (D) flat knobs on a deeper head
    result.append(
        Probe(
            "decks_only_depth12",
            "decks:teacher x depth",
            "decks only x 12",
            (
                decks_teacher(1, 0),
                drop_kind("teacher_neighbours"),
                set_key("model.mlp_num_blocks", 12),
            ),
        )
    )
    result.append(
        Probe(
            "B4096_depth6",
            "batch size B x depth",
            "4096 x 6",
            (batch_size(4096, lr), set_key("model.mlp_num_blocks", 6)),
        )
    )
    # (E) added after decks_only_depth12 (Log, 2026-11-25): seed 1 of both
    # sides of the teacher x depth comparison
    depth12 = set_key("model.mlp_num_blocks", 12)
    result.append(
        Probe("depth12_s1", "depth", "12 seed 1", (depth12, set_key("seed", 1)))
    )
    result.append(
        Probe(
            "decks_only_depth12_s1",
            "decks:teacher x depth",
            "decks only x 12 seed 1",
            (
                decks_teacher(1, 0),
                drop_kind("teacher_neighbours"),
                depth12,
                set_key("seed", 1),
            ),
        )
    )
    return result


def batch_4(lr: float) -> list[Probe]:
    """The closing batch (NOTEBOOK.md Log, 2026-11-25): (A) width x depth,
    the corners widths 1024 and 2048 x depths 6 and 12, the two
    parameter-matched pairs first; (B) self-pair ratio on the depth-12
    default. Listed in run order."""
    result: list[Probe] = []
    # (A) width x depth; width 1024 x 12 and 2048 x 12 match widths 2048 and
    # 4096 at depth 3 in head parameters
    for width, depth in ((1024, 12), (2048, 12), (1024, 6), (2048, 6)):
        result.append(
            Probe(
                f"width{width}_depth{depth}",
                "width x depth",
                f"{width} x {depth}",
                (
                    set_key("model.mlp_hidden_dim", width),
                    set_key("model.mlp_num_blocks", depth),
                ),
            )
        )
    # (B) self-pair ratio at depth 12 (the base is 8:1)
    depth12 = set_key("model.mlp_num_blocks", 12)
    result.append(
        Probe(
            "self_2to1_depth12",
            "DATA:self_pairs x depth",
            "2:1 x 12",
            (self_pair_ratio(2, 1), depth12),
        )
    )
    result.append(
        Probe(
            "self_2to1_depth12_s1",
            "DATA:self_pairs x depth",
            "2:1 x 12 seed 1",
            (self_pair_ratio(2, 1), depth12, set_key("seed", 1)),
        )
    )
    result.append(
        Probe(
            "self_4to1_depth12",
            "DATA:self_pairs x depth",
            "4:1 x 12",
            (self_pair_ratio(4, 1), depth12),
        )
    )
    return result


# --- Writing ---------------------------------------------------------------


def rounded(value: Any) -> Any:
    """value with every float rounded to 4 significant digits (4.8, not
    4.800000000000001), dicts and lists walked with an explicit stack."""
    result = copy.deepcopy(value)
    stack: list[Any] = [result]
    while stack:
        node = stack.pop()
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, item in list(items):
            if isinstance(item, float):
                node[key] = float(f"{item:.4g}")
            elif isinstance(item, (dict, list)):
                stack.append(item)
    return result


def write_batch(name: str, probes: list[Probe], centre: tuple[float, float]) -> None:
    """Write configs/<name>/<probe>.yaml for each probe, checked by
    parse_resident_config; refuses a duplicate probe name."""
    base = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    names = [probe.name for probe in probes]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate probe names in {name}: {names}")
    out_dir = EXPERIMENT / "configs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for probe in probes:
        config = copy.deepcopy(base)
        config["optimizer"]["head_lr"], config["loss"]["temperature"] = centre
        for change in probe.changes:
            change(config)
        if probe.name in EMPTY_AT_CHECK:
            drop_sources(EMPTY_AT_CHECK[probe.name])(config)
        config["run_directory"] = f"{RUNS_ROOT}/{name}/{probe.name}"
        config = rounded(config)
        parse_resident_config(copy.deepcopy(config))
        path = out_dir / f"{probe.name}.yaml"
        path.write_text(
            yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=100),
            encoding="utf-8",
        )
    with (out_dir / "probes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("batch", "probe", "knob", "value"))
        writer.writerows(
            (name, probe.name, probe.knob, probe.value) for probe in probes
        )
    print(f"{name}: {len(probes)} configs and probes.csv in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, choices=(0, 1, 2, 3, 4), required=True)
    parser.add_argument(
        "--head-lr", type=float, default=BASE_LR, help="batch 2's centre"
    )
    parser.add_argument(
        "--temperature", type=float, default=BASE_TEMPERATURE, help="batch 2's centre"
    )
    args = parser.parse_args()
    base_centre = (BASE_LR, BASE_TEMPERATURE)
    if args.batch == 0:
        write_batch("batch0", batch_0(), base_centre)
    elif args.batch == 1:
        write_batch("batch1", batch_1(), base_centre)
    elif args.batch == 2:
        write_batch("batch2", batch_2(args.head_lr), (args.head_lr, args.temperature))
    elif args.batch == 3:
        write_batch("batch3", batch_3(args.head_lr), (args.head_lr, args.temperature))
    else:
        write_batch("batch4", batch_4(args.head_lr), (args.head_lr, args.temperature))


if __name__ == "__main__":
    main()
