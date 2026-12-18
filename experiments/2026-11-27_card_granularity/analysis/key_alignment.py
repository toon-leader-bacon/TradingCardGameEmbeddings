"""Q3: do same-meaning keys of different games sit near each other in
the frozen encoder? NOTEBOOK.md, Method, "Q3".

Step 1 (`--classes-only`, the pre-registration) writes
results/key_classes.csv: every (game, key) on >= 1% of a game's cards
and its class by the notebook's name rules, before any embedding is
read. Step 2 reads the key tables (as written, humanised) and writes
results/key_alignment.csv (per key, form, candidate set and scorer: the 5
nearest and the hits) and results/key_alignment_summary.csv (hit rates
against chance, per class and overall).

Candidate sets: all (other games' keys), different_name, no_shared_substring
(no common substring of SUBSTRING or more characters between the humanised
names, spaces removed; H2 is judged here, humanised form).
Scorers: encoder (cosine of the key's frozen embedding) and trigram
(character-trigram Jaccard of the humanised names, the lexical baseline).

    PYTHONPATH=".;experiments/2026-11-27_card_granularity/analysis" \
        python experiments/2026-11-27_card_granularity/analysis/key_alignment.py [--classes-only]
"""

import argparse
import csv
from collections import Counter
from math import comb

import torch

from granular_units import EXPERIMENT, binder_cards, humanised_key, key_text, saved_table

RESULTS = EXPERIMENT / "results"
MIN_SHARE = 0.01
TOP = 5
SUBSTRING = 4
CANDIDATE_SETS = ("all", "different_name", "no_shared_substring")

_ATTACK = {"attack", "power", "atk", "ap", "bp", "dp", "might", "strength", "damage"}
_HEALTH = {"health", "hp", "toughness", "defense", "def", "willpower", "life"}
_COLOUR = {"ink", "aspects", "cardClass", "classes", "domains"}
_TRIBE = {"traits", "special_traits", "races", "family", "classifications"}
_TEXT = {"text", "oracle_text", "textbox", "description", "rules", "abilities"}


def key_class(key: str) -> str:
    """The notebook's rules, first match wins."""
    if "cost" in key or key == "cmc":
        return "cost"
    if key in _HEALTH:
        return "health"
    if key in _ATTACK or key.endswith("_bp") or "power" in key:
        return "attack"
    if "color" in key or key in _COLOUR:
        return "colour"
    if "type" in key:
        return "type"
    if key in _TRIBE:
        return "tribe"
    if key in _TEXT or "effect" in key or "description" in key:
        return "text"
    if key in ("level", "rank"):
        return "level"
    if key in ("name", "rarity", "set"):
        return key
    return ""


def listed_keys() -> list[tuple[str, str, str]]:
    """(game, key, class) for keys on >= MIN_SHARE of the game's cards."""
    result = []
    for game, raws in binder_cards().items():
        counts = Counter(k for r in raws for k in r)
        for key, count in sorted(counts.items()):
            if count >= MIN_SHARE * len(raws):
                result.append((game, key, key_class(key)))
    return result


def top5_chance(candidates: int, members: int) -> float:
    picks = min(TOP, candidates)
    return 1 - comb(candidates - members, picks) / comb(candidates, picks)


def trigrams(text: str) -> set[str]:
    padded = f"  {text} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def trigram_similarity(names: list[str]) -> torch.Tensor:
    grams = [trigrams(humanised_key(n)) for n in names]
    size = len(names)
    result = torch.zeros((size, size))
    for i in range(size):
        for j in range(size):
            union = grams[i] | grams[j]
            result[i, j] = len(grams[i] & grams[j]) / len(union) if union else 0.0
    return result


def in_pool(keys, i: int, j: int, candidates: str) -> bool:
    game, key, _ = keys[i]
    other_game, other_key, _ = keys[j]
    if other_game == game:
        return False
    if candidates == "different_name":
        return other_key != key
    if candidates == "no_shared_substring":
        return not shares_substring(key, other_key)
    return True


def shares_substring(a: str, b: str) -> bool:
    """Any common substring of SUBSTRING or more characters between the
    humanised names, spaces removed (`colors`/`color`, `type`/`types`)."""
    x = humanised_key(a).replace(" ", "")
    y = humanised_key(b).replace(" ", "")
    # Correction (Log, Q3 results): a name shorter than SUBSTRING has no
    # 4-character piece, so `hp`/`hp` slipped through; such a name counts as
    # shared when it appears whole in the other
    shorter, longer = sorted((x, y), key=len)
    if len(shorter) < SUBSTRING:
        return shorter in longer
    return any(x[i : i + SUBSTRING] in y for i in range(len(x) - SUBSTRING + 1))


def hits(keys, similarity: torch.Tensor, label: dict) -> tuple[list[dict], dict]:
    """Per class-member key and candidate set: top-1 and top-5 hits."""
    detail, tallies = [], {}
    for i, (game, key, cls) in enumerate(keys):
        if not cls:
            continue
        for candidates in CANDIDATE_SETS:
            pool = [j for j in range(len(keys)) if in_pool(keys, i, j, candidates)]
            members = sum(1 for j in pool if keys[j][2] == cls)
            if members == 0:
                continue  # nothing in this set could be a hit: not judged
            order = sorted(pool, key=lambda j: (-float(similarity[i, j]), j))
            top1 = keys[order[0]][2] == cls
            top5 = any(keys[j][2] == cls for j in order[:TOP])
            tallies.setdefault((candidates, cls), []).append(
                (top1, top5, members / len(pool), top5_chance(len(pool), members))
            )
            detail.append({
                **label, "candidates": candidates, "game": game, "key": key, "class": cls,
                "pool": len(pool), "members": members, "top1": top1, "top5": top5,
                "nearest": "; ".join(f"{keys[j][0]}.{keys[j][1]}={float(similarity[i, j]):.3f}"
                                     for j in order[:TOP]),
            })
    return detail, tallies


def summarise(tallies: dict, label: dict) -> list[dict]:
    rows = []
    for candidates in CANDIDATE_SETS:
        entries = [(cls, t) for (c, cls), ts in tallies.items() if c == candidates for t in ts]
        for cls in sorted({c for c, _ in entries}) + ["<all classes>"]:
            chosen = [t for c, t in entries if cls in ("<all classes>", c)]
            if not chosen:
                continue
            n = len(chosen)
            rows.append({
                **label, "candidates": candidates, "class": cls, "keys": n,
                "top1": sum(t[0] for t in chosen) / n,
                "top1_chance": sum(t[2] for t in chosen) / n,
                "top5": sum(t[1] for t in chosen) / n,
                "top5_chance": sum(t[3] for t in chosen) / n,
            })
    return rows


def write(path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes-only", action="store_true")
    args = parser.parse_args()
    keys = listed_keys()
    if args.classes_only:
        write(RESULTS / "key_classes.csv", [{"game": g, "key": k, "class": c} for g, k, c in keys])
        return
    names = [k for _, k, _ in keys]
    detail, summary = [], []
    scorers = []
    for form, render, table_name in (("as_written", key_text, "key"),
                                      ("humanised", humanised_key, "key_human")):
        table = saved_table(table_name)
        vectors = torch.nn.functional.normalize(table.vectors_of([render(n) for n in names]).float(), dim=1)
        scorers.append(({"form": form, "scorer": "encoder"}, vectors @ vectors.T))
    scorers.append(({"form": "humanised", "scorer": "trigram"}, trigram_similarity(names)))
    for label, similarity in scorers:
        found, tallies = hits(keys, similarity, label)
        detail += found
        summary += summarise(tallies, label)
    write(RESULTS / "key_alignment.csv", detail)
    write(RESULTS / "key_alignment_summary.csv", summary)


if __name__ == "__main__":
    main()
