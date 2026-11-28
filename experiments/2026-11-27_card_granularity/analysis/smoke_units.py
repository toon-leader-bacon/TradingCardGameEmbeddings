"""Smoke test of the Q5 unit builder and set head on a few cards per
arm, before any pilot: shapes, padding, unit counts against the card's
fields, token rows against a direct encode, value+key sums, and a finite
SetHead output. Prints one line per arm; raises on the first failure.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/smoke_units.py [arm ...]
"""

import random
import sys

import torch

from granular_arms import ARMS, UnitBuilder, Units, set_head
from granular_training import TABLES_FOR
from granular_units import (
    FrozenStages,
    TokenCounter,
    binder_cards,
    card_text,
    compact,
    field_units,
    key_text,
    saved_table,
    sentence_units,
)
from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead

DEVICE = torch.device("cuda")


def main() -> None:
    rng = random.Random(0)
    cards = binder_cards(["mtg", "pokemon", "dominion"])
    games = [[None] + rng.sample(raws, 12) for raws in cards.values()]
    counter = TokenCounter()
    wanted = set(sys.argv[1:])  # arm names; none = every arm
    stages = FrozenStages()
    for name, arm in ARMS.items():
        if wanted and name not in wanted:
            continue
        tables = {t: saved_table(t) for t in TABLES_FOR[arm.units]}
        builder = UnitBuilder(arm, tables, stages, counter, DEVICE)
        stores = builder.build_many(games, games=list(cards))
        assert all(s.values is stores[0].values for s in stores), "games must share values"
        for raws, store in zip(games, stores):
            packed = store.packed(torch.arange(len(raws), device=DEVICE))
            assert packed.shape[-1] == 769 and packed.shape[0] == len(raws)
            weight = packed[..., 768]
            assert float(weight[0].abs().sum()) == 0, "sentinel must have no units"
            for i, raw in enumerate(raws[1:], start=1):
                real = int((weight[i] > 0).sum())
                if arm.units in (Units.FIELD, Units.VALUE_KEY):
                    assert real == len(raw), (name, real, len(raw))
                if arm.units == Units.SENTENCE:
                    assert real == len(sentence_units(raw, counter).texts)
                if arm.units == Units.CARD:
                    expected = tables["card"].vectors_of([card_text(raw)]).float().to(DEVICE)
                    assert torch.allclose(packed[i, 0, :768].float(), expected[0], atol=1e-3)
                if arm.units == Units.VALUE_KEY:
                    key, value = next(iter(raw.items()))
                    expected = (tables["value"].vectors_of([compact(value)]).float()
                                + tables["key"].vectors_of([key_text(key)]).float())[0].to(DEVICE)
                    assert torch.allclose(packed[i, 0, :768].float(), expected, atol=2e-2)
            if arm.units in (Units.TOKEN, Units.HYBRID):
                for raw in raws[1:4]:
                    texts, long = _fields(raw, counter)
                    wanted = [card_text(raw)] if arm.units == Units.TOKEN else [t for t, l in zip(texts, long) if l]
                    for text in wanted:
                        direct, lengths = stages.token_states([text], device="cuda")
                        start, count = builder._tokens_of[text]
                        assert count == int(lengths[0]), (name, count, int(lengths[0]))
                        at = builder._table_size + start
                        stored = store.values[at : at + count].float()
                        # batching changes fp16 states slightly (up to ~0.25 abs);
                        # misplaced rows would show as low cosine
                        cosine = torch.nn.functional.cosine_similarity(stored, direct.float(), dim=1)
                        similarity = (torch.nn.functional.normalize(stored, dim=1)
                                      @ torch.nn.functional.normalize(direct.float(), dim=1).T)
                        aligned = (similarity.argmax(1) == torch.arange(count, device=DEVICE)).float().mean()
                        assert float(aligned) >= 0.98 and float(cosine.mean()) >= 0.995, (
                            name, float(aligned), float(cosine.mean()))
        mlp = ResidualMlpEmbeddingHead(768, 256, hidden_dim=512, num_blocks=3).to(DEVICE)
        head = set_head(arm, mlp).to(DEVICE)
        if hasattr(head, "attention"):
            torch.nn.init.normal_(head.attention.queries, std=3.0)
        for store, raws, game in zip(stores, games, cards):
            rows = torch.arange(1, len(raws), device=DEVICE)
            padded = head(store.packed(rows).float())
            assert padded.shape == (len(raws) - 1, 256) and torch.isfinite(padded).all(), name
            sentinel = head(store.packed(torch.arange(1, device=DEVICE)).float())
            assert torch.isfinite(sentinel).all(), (name, "sentinel row")
            # extra padding units change nothing
            wider = torch.nn.functional.pad(store.packed(rows).float(), (0, 0, 0, 3))
            assert float((head(wider) - padded).abs().max()) < 1e-4, (name, "padding changes the output")
            if arm.slots:
                layout = builder._layout
                for i, raw in enumerate(raws[1:], start=1):
                    got = store.packed(torch.tensor([i], device=DEVICE))[0, : len(raw), 768].tolist()
                    want = [layout.slot_of(game, k) + 1 for k in raw]
                    assert got == want, (name, game, got, want)
            if head.supports_ragged:
                gap = float((padded - head(store.ragged(rows))).abs().max())
                assert gap < 1e-4, (name, "ragged differs from padded", gap)
        print(f"{name}: ok; max units {[s.max_units for s in stores]}, values rows {stores[0].values.shape[0]}")


def _fields(raw, counter):
    found = field_units(raw, counter)
    return found.texts, found.long


if __name__ == "__main__":
    main()
