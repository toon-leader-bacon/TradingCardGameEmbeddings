"""Q1 (field density) and Q2 (short-field resolution). NOTEBOOK.md,
Method, "Q1 and Q2". Reads the cached unit tables (build_units.py); the
no-specials variant (CLS and SEP left out of the mean) encodes the
sampled texts again.

Writes:
- results/field_density.csv: one row per (game, key) and one per game's
  whole card: distinct values, value length statistics, PR / k90 / k95 at
  200 samples (keys with >= 200 distinct values) and at 20 samples (>= 20),
  each with and without specials;
- results/field_density_correlations.csv: Spearman rho of each PR with
  each length statistic, the keys and length range covered, and the
  "fields differ" ratio (largest PR / smallest);
- results/field_density.png;
- results/short_field_resolution.csv (Q2), with and without specials.

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/field_density.py
"""

import csv
import random
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from granular_units import (  # noqa: E402
    EXPERIMENT,
    FrozenStages,
    TokenCounter,
    binder_cards,
    card_text,
    compact,
    field_text,
    saved_table,
)

RESULTS = EXPERIMENT / "results"
SAMPLES = (200, 20)
SEED = 0
BACKGROUND = 20_000
WHOLE_CARD = "<whole card>"
NUMERIC = [
    ("mtg", "cmc"), ("mtg", "power"), ("hearthstone", "cost"), ("hearthstone", "health"),
    ("pokemon", "hp"), ("flesh_and_blood", "pitch"), ("flesh_and_blood", "defense"),
    ("lorcana", "cost"), ("one_piece", "power"),
]
CATEGORICAL = [
    ("mtg", "rarity"), ("mtg", "colors"), ("hearthstone", "cardClass"),
    ("pokemon", "types"), ("lorcana", "ink"),
]
LENGTH_STATISTICS = ("value_chars_mean", "value_chars_sd", "field_tokens_mean",
                     "field_tokens_sd", "distinct")


def spectrum(vectors: torch.Tensor) -> torch.Tensor:
    """Eigenvalues (descending) of the sample covariance of vectors."""
    x = vectors.double()
    x = x - x.mean(0, keepdim=True)
    return torch.linalg.svdvals(x).pow(2) / max(x.shape[0] - 1, 1)


def participation_ratio(eigenvalues: torch.Tensor) -> float:
    return float(eigenvalues.sum() ** 2 / eigenvalues.pow(2).sum())


def components_for(eigenvalues: torch.Tensor, share: float) -> int:
    cumulative = eigenvalues.cumsum(0) / eigenvalues.sum()
    return int((cumulative < share).sum()) + 1


def measures(vectors: torch.Tensor, suffix: str) -> dict:
    eigen = spectrum(vectors.float())
    return {f"pr{suffix}": participation_ratio(eigen), f"k90{suffix}": components_for(eigen, 0.9),
            f"k95{suffix}": components_for(eigen, 0.95)}


class NoSpecials:
    """Vectors without CLS/SEP, encoded once per distinct text."""

    def __init__(self, stages: FrozenStages) -> None:
        self._stages = stages
        self._memo: dict[str, torch.Tensor] = {}

    def prepare(self, texts) -> None:
        missing = sorted({t for t in texts if t not in self._memo}, key=len)
        if missing:
            encoded = self._stages.pooled_without_specials(missing)
            self._memo.update(zip(missing, encoded))

    def vectors_of(self, texts) -> torch.Tensor:
        self.prepare(texts)
        return torch.stack([self._memo[t] for t in texts])


def sampled_keys(cards: dict[str, list[dict]]) -> list[dict]:
    """Per (game, key): its distinct field texts, values, and samples."""
    rng = random.Random(SEED)
    result = []
    for game, raws in cards.items():
        by_key: dict[str, dict[str, object]] = defaultdict(dict)
        slots: dict[str, int] = defaultdict(int)
        for raw in raws:
            for key, value in raw.items():
                by_key[key][field_text(key, value)] = value
                slots[key] += 1
        for key, values in by_key.items():
            texts = sorted(values)
            samples = {n: rng.sample(texts, n) for n in SAMPLES if len(texts) >= n}
            result.append({"game": game, "key": key, "values": values, "texts": texts,
                           "share": slots[key] / len(raws), "samples": samples})
    return result


def density_rows(keys: list[dict], fields, no_specials: NoSpecials, cards, card_table) -> list[dict]:
    counter = TokenCounter()
    no_specials.prepare(t for k in keys for s in k["samples"].values() for t in s)
    rows = []
    for entry in keys:
        texts, values = entry["texts"], entry["values"]
        chars = [len(compact(values[t])) for t in texts]
        tokens = counter.many(texts)
        row = {"game": entry["game"], "key": entry["key"], "card_share": entry["share"],
               "distinct": len(texts),
               "value_chars_mean": statistics.fmean(chars), "value_chars_sd": statistics.pstdev(chars),
               "field_tokens_mean": statistics.fmean(tokens), "field_tokens_sd": statistics.pstdev(tokens)}
        for n, sample in entry["samples"].items():
            row.update(measures(fields.vectors_of(sample), f"_{n}"))
            row.update(measures(no_specials.vectors_of(sample), f"_{n}_nospecials"))
        rows.append(row)
    # Whole cards per game, for scale
    rng = random.Random(SEED)
    for game, raws in cards.items():
        texts = sorted({card_text(r) for r in raws})
        row = {"game": game, "key": WHOLE_CARD, "card_share": 1.0, "distinct": len(texts)}
        for n in SAMPLES:
            if len(texts) >= n:
                row.update(measures(card_table.vectors_of(rng.sample(texts, n)), f"_{n}"))
        rows.append(row)
    return rows


def correlation_rows(rows: list[dict]) -> list[dict]:
    result = []
    for n in SAMPLES:
        for variant in ("", "_nospecials"):
            target = f"pr_{n}{variant}"
            eligible = [r for r in rows if r["key"] != WHOLE_CARD and target in r]
            if len(eligible) < 3:
                continue
            chars = [r["value_chars_mean"] for r in eligible]
            prs = [r[target] for r in eligible]
            base = {"target": target, "keys": len(eligible),
                    "value_chars_min": min(chars), "value_chars_max": max(chars)}
            result.append({**base, "statistic": "fields_differ_ratio", "value": max(prs) / min(prs),
                           "p_value": ""})
            for stat in LENGTH_STATISTICS:
                rho = spearmanr([r[stat] for r in eligible], prs)
                result.append({**base, "statistic": f"spearman_rho:{stat}",
                               "value": float(rho.statistic), "p_value": float(rho.pvalue)})
    return result


def plot(rows: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, n in zip(axes, SAMPLES):
        target = f"pr_{n}"
        keys = [r for r in rows if r["key"] != WHOLE_CARD and target in r]
        cards = [r for r in rows if r["key"] == WHOLE_CARD and target in r]
        axis.scatter([r["value_chars_mean"] for r in keys], [r[target] for r in keys], s=14,
                     color="#2a6fbb", label=f"keys with >= {n} distinct values")
        nospecial = f"pr_{n}_nospecials"
        axis.scatter([r["value_chars_mean"] for r in keys], [r[nospecial] for r in keys], s=8,
                     marker="x", color="#999999", label="same keys, CLS/SEP left out")
        for r in keys:
            if r[target] >= sorted(x[target] for x in keys)[-8]:
                axis.annotate(f"{r['game']}.{r['key']}", (r["value_chars_mean"], r[target]), fontsize=6)
        if cards:
            axis.axhspan(min(r[target] for r in cards), max(r[target] for r in cards),
                         color="#e8a33d", alpha=0.2, label="whole cards (range over games)")
        axis.set_xscale("log")
        axis.set_xlabel("mean value length (characters, log)")
        axis.set_ylabel(f"participation ratio, {n} sampled vectors")
        axis.set_title(f"{n} samples per key (PR can be at most {n - 1})")
        axis.legend(fontsize=7)
    figure.suptitle("Field density: effective dimension of a key's field vectors against length")
    figure.tight_layout()
    figure.savefig(RESULTS / "field_density.png", dpi=150)


def resolution_rows(cards, fields, values, no_specials: NoSpecials) -> list[dict]:
    """Q2. Three centrings, for both specials settings: none; background
    (the mean of BACKGROUND sampled distinct field texts, encoded the same
    way); key (the key's own mean vector: per-field centring)."""
    rng = random.Random(SEED)
    sample = rng.sample(list(fields.texts), BACKGROUND)
    centres = {True: fields.vectors_of(sample).float().mean(0),
               False: no_specials.vectors_of(sample).float().mean(0)}
    rows = []
    for specials, table in ((True, fields), (False, no_specials)):
        x = table.vectors_of(sample[:4000]).float()
        for centring in ("none", "background"):
            z = x - centres[specials] if centring == "background" else x
            z = torch.nn.functional.normalize(z, dim=1)
            rows.append({"game": "-", "key": "random pairs of field texts", "form": "field",
                         "kind": "baseline", "specials": specials, "centring": centring,
                         "values": 2000, "adjacent": float((z[:2000] * z[2000:]).sum(1).mean())})
    for kind, keys in (("numeric", NUMERIC), ("categorical", CATEGORICAL)):
        for game, key in keys:
            distinct = {}
            for raw in cards.get(game, []):
                if key in raw:
                    distinct[field_text(key, raw[key])] = raw[key]
            items = []
            for text, value in distinct.items():
                try:
                    number = float(value) if kind == "numeric" else None
                except (TypeError, ValueError):
                    continue
                items.append((text, value, number))
            if kind == "numeric":
                items.sort(key=lambda i: i[2])
            for form in ("field", "value"):
                texts = [i[0] for i in items] if form == "field" else [compact(i[1]) for i in items]
                for specials in (True, False):
                    table = (fields if form == "field" else values) if specials else no_specials
                    x = table.vectors_of(texts).float()
                    for centring in ("none", "background", "key"):
                        if centring == "background":
                            z = x - centres[specials]
                        elif centring == "key":
                            z = x - x.mean(0)
                        else:
                            z = x
                        z = torch.nn.functional.normalize(z, dim=1)
                        c = z @ z.T
                        upper = torch.triu(torch.ones_like(c, dtype=torch.bool), 1)
                        row = {"game": game, "key": key, "form": form, "kind": kind,
                               "specials": specials, "centring": centring, "values": len(items),
                               "mean_pair": float(c[upper].mean())}
                        if kind == "numeric":
                            numbers = torch.tensor([i[2] for i in items])
                            # the most common gap between consecutive values (1 for cmc,
                            # 10 for hp, 1,000 for One Piece power); robust to outliers
                            # such as MTG's Gleemax (cmc 1,000,000)
                            gaps = (numbers[1:] - numbers[:-1]).tolist()
                            step = max(set(gaps), key=gaps.count)
                            gap = (numbers[:, None] - numbers[None, :]).abs()
                            adjacent, distant = upper & (gap == step), upper & (gap >= 5 * step)
                            row.update(step=step,
                                       adjacent=float(c[adjacent].mean()) if adjacent.any() else "",
                                       distant=float(c[distant].mean()) if distant.any() else "",
                                       rho_gap_cosine=float(spearmanr(gap[upper], c[upper]).statistic))
                        rows.append(row)
    return rows


def write(path, rows: list[dict]) -> None:
    fieldnames = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    import sys

    q2_only = "--q2-only" in sys.argv
    cards = binder_cards()
    fields = saved_table("field")
    values = saved_table("value")
    card_table = saved_table("card")
    no_specials = NoSpecials(FrozenStages())
    if q2_only:
        write(RESULTS / "short_field_resolution.csv", resolution_rows(cards, fields, values, no_specials))
        return
    keys = sampled_keys(cards)
    rows = density_rows(keys, fields, no_specials, cards, card_table)
    write(RESULTS / "field_density.csv", rows)
    write(RESULTS / "field_density_correlations.csv", correlation_rows(rows))
    plot(rows)
    write(RESULTS / "short_field_resolution.csv", resolution_rows(cards, fields, values, no_specials))


if __name__ == "__main__":
    main()
