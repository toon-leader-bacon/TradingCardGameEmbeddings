"""Encode every unit table this experiment reads, once, into
data/runs/2026-11-27_card_granularity/units/ (granular_units.unit_table):

- field:       every distinct `"key":value` text;
- value:       every distinct value text;
- key, key_human: every distinct key, as written and humanised;
- sentence:    every distinct part of a long field (`"key":part`);
- card:        every whole card's text (today's X, the whitened mean);
- card_mmm:    every whole card's mean ⊕ max ⊕ min.

Every game but Gwent. Also writes results/unit_counts.csv (per game:
cards, field slots, distinct texts per table, long fields).

    PYTHONPATH=. python experiments/2026-11-27_card_granularity/analysis/build_units.py
"""

import csv
import logging
import time

from granular_units import (
    EXPERIMENT,
    FrozenStages,
    TokenCounter,
    binder_cards,
    card_text,
    field_units,
    humanised_key,
    key_text,
    require_same_card_text,
    sentence_units,
    unit_table,
    value_units,
)

_logger = logging.getLogger("build_units")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    started = time.perf_counter()
    cards = binder_cards()
    require_same_card_text(next(iter(cards.values()))[0])
    counter = TokenCounter()
    texts: dict[str, set[str]] = {
        name: set() for name in ("field", "value", "key", "key_human", "sentence", "card")
    }
    rows = []
    for game, raws in cards.items():
        per_game = {name: set() for name in texts}
        slots = long_fields = sentence_slots = 0
        for raw in raws:
            fields = field_units(raw, counter)
            sentences = sentence_units(raw, counter)
            per_game["field"].update(fields.texts)
            per_game["value"].update(value_units(raw).texts)
            per_game["key"].update(key_text(k) for k in raw)
            per_game["key_human"].update(humanised_key(k) for k in raw)
            per_game["sentence"].update(t for t, is_long in zip(sentences.texts, sentences.long) if is_long)
            per_game["card"].add(card_text(raw))
            slots += len(fields.texts)
            long_fields += sum(fields.long)
            sentence_slots += len(sentences.texts)
        for name, found in per_game.items():
            texts[name] |= found
        rows.append(
            {
                "game": game,
                "cards": len(raws),
                "field_slots": slots,
                "long_field_slots": long_fields,
                "sentence_slots": sentence_slots,
                **{f"distinct_{name}": len(found) for name, found in per_game.items()},
            }
        )
        _logger.info("%s: %d cards, %d field slots, %d long", game, len(raws), slots, long_fields)
    with (EXPERIMENT / "results" / "unit_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _logger.info("distinct texts: %s", {n: len(t) for n, t in texts.items()})

    del cards, counter  # only the texts are needed from here
    stages = FrozenStages()
    for name in ("key", "key_human", "field", "value", "sentence", "card"):
        began = time.perf_counter()
        table = unit_table(name, texts[name], stages)
        _logger.info("%s: %d vectors in %.0f s", name, len(table.texts), time.perf_counter() - began)
    began = time.perf_counter()
    table = unit_table("card_mmm", texts["card"], stages, kind="mean_max_min")
    _logger.info("card_mmm: %d vectors in %.0f s", len(table.texts), time.perf_counter() - began)
    _logger.info("done in %.0f s", time.perf_counter() - started)


if __name__ == "__main__":
    main()
