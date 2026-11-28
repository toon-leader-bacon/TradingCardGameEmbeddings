"""Q6's slot layout: a fixed, cross-game layout of key-class slots, each
with its own width. NOTEBOOK.md, Method, "Q6".

Every field goes to the slot of its key's class (`results/key_classes.csv`,
the Q3 pre-registration; a key with no class, or not listed, goes to
"other"). Widths, written before any Q6 run:
- dense: per class, the median over its keys in `results/field_density.csv`
  of the participation ratio (PR at 200 samples where measured, else at
  20); width = 4 x that median (PR runs 2-4x below k90 where both are
  measured), rounded up to a power of two, clamped to [16, 256]; a class
  with no measured key gets 16;
- flat: every class the same width, the dense total divided by the class
  count (rounded), so both layouts have about the same total width.

    python experiments/2026-11-27_card_granularity/analysis/field_slots.py
        # writes results/slot_widths.csv and results/slot_other_share.csv
"""

import csv
import math
from dataclasses import dataclass
from enum import StrEnum

from granular_units import EXPERIMENT

RESULTS = EXPERIMENT / "results"
OTHER = "other"
MIN_WIDTH, MAX_WIDTH = 16, 256
PR_TO_WIDTH = 4


class SlotWidths(StrEnum):
    DENSE = "dense"
    FLAT = "flat"


@dataclass(frozen=True)
class SlotLayout:
    """classes[i] is slot i, widths[i] its projected width."""

    classes: tuple[str, ...]
    widths: tuple[int, ...]
    _by_game_key: dict  # (game, key) -> class

    def slot_of(self, game: str | None, key: str) -> int:
        found = self._by_game_key.get((game, key), OTHER)
        return self.classes.index(found)

    @property
    def total(self) -> int:
        return sum(self.widths)


def _key_classes() -> dict[tuple[str, str], str]:
    with (RESULTS / "key_classes.csv").open(encoding="utf-8") as handle:
        return {(r["game"], r["key"]): (r["class"] or OTHER) for r in csv.DictReader(handle)}


def _dense_widths(classes: list[str], by_game_key: dict) -> list[int]:
    ratios: dict[str, list[float]] = {c: [] for c in classes}
    with (RESULTS / "field_density.csv").open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            pr = r["pr_200"] or r["pr_20"]
            if pr:
                ratios[by_game_key.get((r["game"], r["key"]), OTHER)].append(float(pr))
    widths = []
    for c in classes:
        values = sorted(ratios[c])
        if not values:
            widths.append(MIN_WIDTH)
            continue
        middle = len(values) // 2
        median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
        width = 2 ** math.ceil(math.log2(PR_TO_WIDTH * median))
        widths.append(min(MAX_WIDTH, max(MIN_WIDTH, width)))
    return widths


def slot_layout(kind: SlotWidths) -> SlotLayout:
    by_game_key = _key_classes()
    classes = sorted(set(by_game_key.values()) | {OTHER})
    dense = _dense_widths(classes, by_game_key)
    if kind == SlotWidths.DENSE:
        widths = dense
    else:
        widths = [round(sum(dense) / len(classes))] * len(classes)
    return SlotLayout(tuple(classes), tuple(widths), by_game_key)


def main() -> None:
    dense, flat = slot_layout(SlotWidths.DENSE), slot_layout(SlotWidths.FLAT)
    with (RESULTS / "slot_widths.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "dense", "flat"])
        for c, d, f in zip(dense.classes, dense.widths, flat.widths):
            writer.writerow([c, d, f])
        writer.writerow(["total", dense.total, flat.total])
    print(list(zip(dense.classes, dense.widths)), dense.total, flat.total)
    # Share of each game's card fields that land in "other" (prediction (b))
    from granular_units import binder_cards

    other = dense.classes.index(OTHER)
    with (RESULTS / "slot_other_share.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["game", "fields", "other_share"])
        for game, raws in binder_cards().items():
            slots = [dense.slot_of(game, k) for raw in raws for k in raw]
            writer.writerow([game, len(slots), sum(s == other for s in slots) / max(1, len(slots))])


if __name__ == "__main__":
    main()
