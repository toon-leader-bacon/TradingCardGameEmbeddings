"""Shared prototype pieces for this experiment: how a card becomes units
at each granularity, the frozen stages that encode a unit text, and a
deduplicated table of unit vectors cached on disk.

Experiment-local (NOTEBOOK.md, Method, Terms). A full implementation goes
through `architect` and the design recipe; this file is the prototype the
results are judged on.

Granularities (one card -> its unit texts):
- field:    one `"key":value` text per top-level key;
- value:    the value's JSON alone, paired with the key text (`"key"`);
- sentence: as field, but a long field (> LONG_FIELD_TOKENS tokens) gives
            one `"key":part` text per part: a list element, a dict item,
            or a sentence/line of a string;
- tokens:   the whitened token states of a text (whole card, or a long
            field's text in the hybrid arm).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import yaml
from transformers import AutoTokenizer

from src.encoder_model.card_serialization import serialize_card_to_json
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.model_parsing import parse_model
from src.training.common.model_building import build_model

EXPERIMENT = Path("experiments/2026-11-27_card_granularity")
RUNS = Path("data/runs/2026-11-27_card_granularity")
UNITS = RUNS / "units"
# The knob-sweeps model every arm's units come from (same whitening as X)
MODEL_CONFIG = Path("experiments/2026-11-27_transfer_levers/configs/games10_d0.yaml")
CHECKPOINT = "answerdotai/ModernBERT-base"
LONG_FIELD_TOKENS = 32
ENCODE_CHUNK = 512
WIDTH = 768
# Gwent is VALIDATION and spent once: no part of this experiment reads it
EXCLUDED_GAMES = frozenset({"gwent"})
CARDS = Path("data/final/cards")

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


# ----- unit texts -----


def compact(value) -> str:
    """value as serialize_card_to_json writes it (compact, non-ASCII kept)."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def field_text(key: str, value) -> str:
    """`"key":value`, exactly as the key-value pair reads inside the card text."""
    return f"{compact(key)}:{compact(value)}"


def key_text(key: str) -> str:
    """The key as written in the card text: `"mana_cost"`."""
    return compact(key)


def humanised_key(key: str) -> str:
    """`convertedRetreatCost` -> `converted retreat cost`; `mana_cost` -> `mana cost`."""
    return _CAMEL.sub(" ", key).replace("_", " ").lower().strip()


def value_parts(value) -> list:
    """A long field's parts: list elements, dict items, sentences or lines
    of a string; anything else is one part."""
    if isinstance(value, list) and len(value) > 1:
        return list(value)
    if isinstance(value, dict) and len(value) > 1:
        return [{k: v} for k, v in value.items()]
    if isinstance(value, str):
        parts = [p.strip() for p in _SENTENCE_BREAK.split(value) if p.strip()]
        return parts or [value]
    return [value]


class TokenCounter:
    """Tokens of a text under the encoder's tokenizer, no special tokens."""

    def __init__(self) -> None:
        self._tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
        self._memo: dict[str, int] = {}

    def __call__(self, text: str) -> int:
        count = self._memo.get(text)
        if count is None:
            count = len(self._tokenizer(text, add_special_tokens=False)["input_ids"])
            self._memo[text] = count
        return count

    def many(self, texts: Sequence[str]) -> list[int]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._memo]
        if missing:
            ids = self._tokenizer(missing, add_special_tokens=False)["input_ids"]
            self._memo.update(zip(missing, (len(i) for i in ids)))
        return [self._memo[t] for t in texts]


@dataclass(frozen=True)
class CardUnits:
    """One card's units at one granularity: texts[i] belongs to keys[i].
    long[i]: the unit is (part of) a long field."""

    texts: tuple[str, ...]
    keys: tuple[str, ...]
    long: tuple[bool, ...]


def field_units(raw: dict, counter: TokenCounter) -> CardUnits:
    texts = [field_text(k, v) for k, v in raw.items()]
    lengths = counter.many(texts)
    return CardUnits(
        tuple(texts), tuple(raw), tuple(n > LONG_FIELD_TOKENS for n in lengths)
    )


def value_units(raw: dict) -> CardUnits:
    """Value texts; keys[i] is the key whose key_text pairs with it."""
    return CardUnits(
        tuple(compact(v) for v in raw.values()),
        tuple(raw),
        tuple(False for _ in raw),
    )


def sentence_units(raw: dict, counter: TokenCounter) -> CardUnits:
    fields = field_units(raw, counter)
    texts, keys, long = [], [], []
    for (key, value), is_long in zip(raw.items(), fields.long):
        if not is_long:
            texts.append(field_text(key, value))
            keys.append(key)
            long.append(False)
            continue
        for part in value_parts(value):
            texts.append(field_text(key, part))
            keys.append(key)
            long.append(True)
    return CardUnits(tuple(texts), tuple(keys), tuple(long))


def card_text(raw: dict) -> str:
    """The whole card's canonical text (serialize_card_to_json's)."""
    return compact(raw)


# ----- the binders -----


def binder_cards(games: Iterable[str] | None = None) -> dict[str, list[dict]]:
    """game -> its cards' raw_content (non-empty), from data/final/cards,
    every game but EXCLUDED_GAMES (or only `games`)."""
    wanted = set(games) if games is not None else None
    result: dict[str, list[dict]] = {}
    for path in sorted(CARDS.glob("*.jsonl")):
        game = path.stem
        if path.name.endswith(".alias_ledger.jsonl") or game in EXCLUDED_GAMES:
            continue
        if wanted is not None and game not in wanted:
            continue
        cards = []
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = json.loads(line).get("raw_content") or {}
            if raw:
                cards.append(raw)
        result[game] = cards
    return result


# ----- the frozen stages -----


class FrozenStages:
    """The knob-sweeps model's stages before the head (ModernBERT-base,
    token whitening), no feature cache, eval mode, fp16 autocast."""

    def __init__(self, device: str = "cuda", pipeline=None) -> None:
        """pipeline: an existing CardEmbeddingPipeline of the same model
        (its text encoder and whitening are used directly, its cache is
        not); None builds one from MODEL_CONFIG."""
        if pipeline is None:
            document = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
            section = dict(document["model"])
            section.pop("feature_cache", None)
            spec = parse_model(ConfigSection(section, "config.model"))
            model = build_model(spec, seed=0, compute_precision="fp16").to(device).eval()
            pipeline = model.card_pipeline
        self._pipeline = pipeline
        self._device = device

    def _encodings(self, texts: Sequence[str]):
        """Yield (chunk start, whitened TokenEncoding) per chunk, under
        no_grad and fp16 autocast."""
        pipeline = self._pipeline
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for start in range(0, len(texts), ENCODE_CHUNK):
                encoding = pipeline.text_encoder.encode(list(texts[start : start + ENCODE_CHUNK]))
                if pipeline.enrichment is not None:
                    encoding = pipeline.enrichment(encoding)
                yield start, encoding

    def pooled(self, texts: Sequence[str]) -> torch.Tensor:
        """Whitened mean of each text's tokens (today's X for a whole card):
        fp16 [len(texts), 768] on the CPU, texts' order."""
        out = torch.empty((len(texts), WIDTH), dtype=torch.float16)
        for start, encoding in self._encodings(texts):
            pooled = self._pipeline.pooling(encoding)
            out[start : start + pooled.shape[0]] = pooled.to(torch.float16).cpu()
        return out

    def pooled_without_specials(self, texts: Sequence[str]) -> torch.Tensor:
        """As pooled, but the mean leaves out each text's first and last
        real token (CLS and SEP): fp16 [len(texts), 768] on the CPU."""
        out = torch.empty((len(texts), WIDTH), dtype=torch.float16)
        for start, encoding in self._encodings(texts):
            mask = encoding.attention_mask.bool().clone()
            lengths = mask.sum(1)
            rows = torch.arange(mask.shape[0], device=mask.device)
            mask[rows, 0] = False
            mask[rows, (lengths - 1).clamp(min=0)] = False
            states = encoding.hidden_states.float()
            weights = mask.unsqueeze(-1).float()
            pooled = (states * weights).sum(1) / weights.sum(1).clamp(min=1)
            out[start : start + pooled.shape[0]] = pooled.to(torch.float16).cpu()
        return out

    def mean_max_min(self, texts: Sequence[str]) -> torch.Tensor:
        """Mean ⊕ max ⊕ min of each text's whitened tokens (padding
        excluded): fp16 [len(texts), 3 * 768] on the CPU."""
        out = torch.empty((len(texts), 3 * WIDTH), dtype=torch.float16)
        for start, encoding in self._encodings(texts):
            states = encoding.hidden_states.float()
            mask = encoding.attention_mask.bool().unsqueeze(-1)
            mean = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            high = states.masked_fill(~mask, -torch.inf).amax(1)
            low = states.masked_fill(~mask, torch.inf).amin(1)
            block = torch.cat([mean, high, low], dim=1)
            out[start : start + block.shape[0]] = block.to(torch.float16).cpu()
        return out

    def token_states(self, texts: Sequence[str], device: str | None = None):
        """Each text's whitened token states, packed: (values fp16 [T, 768],
        lengths int64 [len(texts)]), on `device` (default: the CPU)."""
        values, lengths = [], []
        target = device or "cpu"
        for _, encoding in self._encodings(texts):
            mask = encoding.attention_mask.bool()
            lengths.append(mask.sum(1).cpu())
            values.append(encoding.hidden_states[mask].to(torch.float16).to(target))
        return torch.cat(values), torch.cat(lengths)


# ----- a deduplicated unit table -----


@dataclass(frozen=True, eq=False)
class UnitTable:
    """Distinct texts and their vectors: vectors[index[text]]."""

    texts: tuple[str, ...]
    vectors: torch.Tensor  # fp16 [N, W], CPU
    index: dict

    def rows_of(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.tensor([self.index[t] for t in texts], dtype=torch.int64)

    def vectors_of(self, texts: Sequence[str]) -> torch.Tensor:
        return self.vectors[self.rows_of(texts)]


def unit_table(
    name: str, texts: Iterable[str], stages: "FrozenStages | None", kind: str = "pooled"
) -> UnitTable:
    """The table of `texts` (deduplicated, sorted), loaded from
    UNITS/<name>.pt when it holds exactly these texts, else encoded with
    `stages` (kind "pooled" or "mean_max_min") and saved."""
    distinct = tuple(sorted(set(texts)))
    path = UNITS / f"{name}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=False)
        if tuple(saved["texts"]) == distinct:
            return UnitTable(distinct, saved["vectors"], {t: i for i, t in enumerate(distinct)})
    if stages is None:
        raise FileNotFoundError(f"{path} is missing or stale and no encoder was given")
    # Encode in length order (less padding), then put back in sorted order
    order = sorted(range(len(distinct)), key=lambda i: len(distinct[i]))
    encode = stages.pooled if kind == "pooled" else stages.mean_max_min
    encoded = encode([distinct[i] for i in order])
    vectors = torch.empty_like(encoded)
    vectors[torch.tensor(order)] = encoded
    UNITS.mkdir(parents=True, exist_ok=True)
    torch.save({"texts": list(distinct), "vectors": vectors}, path)
    return UnitTable(distinct, vectors, {t: i for i, t in enumerate(distinct)})


def saved_table(name: str) -> UnitTable:
    """UNITS/<name>.pt as build_units.py wrote it (checked there)."""
    saved = torch.load(UNITS / f"{name}.pt", weights_only=False)
    texts = tuple(saved["texts"])
    return UnitTable(texts, saved["vectors"], {t: i for i, t in enumerate(texts)})


def require_same_card_text(raw: dict) -> None:
    """card_text matches the project's serializer (checked once per script)."""

    class _Card:
        raw_content = raw

    if card_text(raw) != serialize_card_to_json(_Card()):  # type: ignore[arg-type]
        raise AssertionError("card_text disagrees with serialize_card_to_json")
