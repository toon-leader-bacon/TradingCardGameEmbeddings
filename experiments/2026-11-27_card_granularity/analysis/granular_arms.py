"""The Q5 arms' inputs and heads (NOTEBOOK.md, Method, "Q5"): the
prototype of a set-of-units X on the GPU.

A card is a padded row of units. One game's store holds
- values: fp16 [N, 768] on the device (a deduplicated unit table shared
  by every game of a run, or a game's packed token states);
- index:  int64 [rows, U] into values, -1 for padding;
- weight: fp16 [rows, U], each unit's pooling weight (0 = padding).
`packed(rows)` gathers [B, U, 769]: the unit vectors and, in the last
channel, the weight. The trainer passes that to the head unchanged
(`head(source.features_of(batch).float())`), so ResidentTrainer itself is
untouched; SetHead splits it again.

Arms (`ARMS`): what a card's units are, and how SetHead pools them.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

import torch

from granular_units import (
    LONG_FIELD_TOKENS,
    WIDTH,
    FrozenStages,
    TokenCounter,
    UnitTable,
    card_text,
    compact,
    field_text,
    field_units,
    key_text,
    sentence_units,
)
from src.encoder_model.pooling.attention_pooling import AttentionPooling
from src.encoder_model.text_encoder import TokenEncoding

ENCODER_MAX_TOKENS = 384
TOKEN_ENCODE_BLOCK = 4096


class Units(StrEnum):
    """What a card's units are."""

    CARD = "card"  # one unit: the whole-card mean (today's X)
    FIELD = "field"  # one per field
    VALUE_KEY = "value_key"  # one per field: value vector + key vector
    SENTENCE = "sentence"  # one per short field, one per long-field part
    HYBRID = "hybrid"  # one per short field, one per long-field token
    TOKEN = "token"  # every whole-card token state


class Pool(StrEnum):
    """How SetHead pools a card's units."""

    NONE = "none"  # one unit: pass it through
    MEAN = "mean"
    TOKEN_MEAN = "token_mean"  # weighted by each unit's token count
    ATTENTION = "attention"


@dataclass(frozen=True)
class Arm:
    name: str
    units: Units
    pool: Pool


ARMS = {
    arm.name: arm
    for arm in (
        Arm("card_mean", Units.CARD, Pool.NONE),
        Arm("field_meanpool", Units.FIELD, Pool.MEAN),
        Arm("field_tokmeanpool", Units.FIELD, Pool.TOKEN_MEAN),
        Arm("field_attn", Units.FIELD, Pool.ATTENTION),
        Arm("valuekey_attn", Units.VALUE_KEY, Pool.ATTENTION),
        Arm("sentence_attn", Units.SENTENCE, Pool.ATTENTION),
        Arm("hybrid_attn", Units.HYBRID, Pool.ATTENTION),
        Arm("token8_card_mean", Units.CARD, Pool.NONE),
        Arm("token8_attn", Units.TOKEN, Pool.ATTENTION),
    )
}


# ----- the store -----


@dataclass(frozen=True, eq=False)
class GameUnits:
    """One game's units (see the module docstring)."""

    values: torch.Tensor
    index: torch.Tensor
    weight: torch.Tensor

    def packed(self, rows: torch.Tensor) -> torch.Tensor:
        """Padded: [B, U, 769] (unit vectors, then the weight; 0 = padding)."""
        index = self.index[rows]
        x = self.values[index.clamp(min=0)]
        return torch.cat([x, self.weight[rows].unsqueeze(-1)], dim=-1)

    def ragged(self, rows: torch.Tensor) -> torch.Tensor:
        """Only the real units: float32 [N + 1, 770], one row per unit
        (vector, weight, the batch row it belongs to), then a header row
        whose weight column holds B. SetHead pools it by segment, which is
        the padded pooling's arithmetic without the padding (checked in
        smoke_units.py). One host sync (the real-unit count)."""
        index = self.index[rows]
        real = index >= 0
        owner = torch.arange(rows.shape[0], device=index.device).unsqueeze(1).expand_as(index)[real]
        x = self.values[index[real]].float()
        weight = self.weight[rows][real].float()
        header = torch.zeros((1, WIDTH + 2), device=x.device)
        header[0, WIDTH] = rows.shape[0]
        body = torch.cat([x, weight.unsqueeze(1), owner.unsqueeze(1).float()], dim=1)
        return torch.cat([body, header])

    @property
    def max_units(self) -> int:
        return self.index.shape[1]


def _padded(per_row: list[list[int]], weights: list[list[float]], device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(1, max((len(r) for r in per_row), default=1))
    index = torch.full((len(per_row), width), -1, dtype=torch.int64)
    weight = torch.zeros((len(per_row), width), dtype=torch.float16)
    for i, (r, w) in enumerate(zip(per_row, weights)):
        if r:
            index[i, : len(r)] = torch.tensor(r)
            weight[i, : len(w)] = torch.tensor(w, dtype=torch.float16)
    return index.to(device), weight.to(device)


class UnitBuilder:
    """Builds GameUnits for lists of rows' raw_content (None = the
    sentinel: no units) for one arm. Every game built by one build_many
    call shares one values tensor: the arm's distinct unit vectors (a
    deduplicated table) followed by any token states (token and hybrid
    arms). Token rows are planned from the tokenizer's counts first; the
    one device tensor is then allocated and the states encoded straight
    into it, so neither RAM nor VRAM ever holds a second copy."""

    def __init__(self, arm: Arm, tables: dict[str, UnitTable], stages: FrozenStages | None,
                 counter: TokenCounter, device: torch.device) -> None:
        self.arm = arm
        self._tables = tables
        self._stages = stages
        self._counter = counter
        self._device = device
        self._rows_of: dict[str, int] = {}
        self._table_chunks: list[torch.Tensor] = []
        self._table_size = 0
        self._pending_tokens: list[str] = []  # planned, not yet encoded
        self._token_size = 0
        self._tokens_of: dict[str, tuple[int, int]] = {}  # long text -> (start, count)
        self._pairs: dict[str, tuple[str, str]] = {}  # field text -> (value text, key text)

    def build_many(self, raws_per_game: Sequence[Sequence[dict | None]]) -> list[GameUnits]:
        """One GameUnits per list, all sharing one values tensor."""
        entries = [self._row_entries(raws) for raws in raws_per_game]
        values = self._values()
        table_size = self._table_size
        result = []
        for per_row, weights in entries:
            # token entries are -(token row + 1); they follow the table
            fixed = [[e if e >= 0 else table_size - e - 1 for e in r] for r in per_row]
            index, weight = _padded(fixed, weights, self._device)
            result.append(GameUnits(values, index, weight))
        return result

    def _values(self) -> torch.Tensor:
        total = self._table_size + self._token_size
        values = torch.empty((max(total, 1), WIDTH), dtype=torch.float16, device=self._device)
        offset = 0
        for chunk in self._table_chunks:
            values[offset : offset + chunk.shape[0]] = chunk.to(self._device)
            offset += chunk.shape[0]
        self._encode_pending(values)
        return values

    def _encode_pending(self, values: torch.Tensor) -> None:
        """Encode the planned token texts into their rows of values (after
        the table), in length order, a block at a time."""
        if not self._pending_tokens:
            return
        if self._stages is None:
            raise ValueError(f"{self.arm.name} needs the frozen stages to encode tokens")
        pending = sorted(self._pending_tokens, key=len)
        self._pending_tokens = []
        for start in range(0, len(pending), TOKEN_ENCODE_BLOCK):
            block = pending[start : start + TOKEN_ENCODE_BLOCK]
            states, lengths = self._stages.token_states(block, device=str(self._device))
            cursor = 0
            for text, count in zip(block, lengths.tolist()):
                row, planned = self._tokens_of[text]
                if count != planned:
                    raise AssertionError(f"planned {planned} tokens, encoded {count}: {text[:80]!r}")
                at = self._table_size + row
                values[at : at + count] = states[cursor : cursor + count]
                cursor += count
            del states

    def _row_entries(self, raws: Sequence[dict | None]):
        per_row: list[list[int]] = []
        weights: list[list[float]] = []
        units = self.arm.units
        if units == Units.TOKEN:
            self._encode_tokens([card_text(r) for r in raws if r is not None])
        if units == Units.HYBRID:
            self._encode_tokens([
                t for r in raws if r is not None
                for t, is_long in zip(*_long_flags(r, self._counter)) if is_long
            ])
        for raw in raws:
            if raw is None:
                per_row.append([])
                weights.append([])
                continue
            if units == Units.TOKEN:
                rows = self._token_rows(card_text(raw))
                per_row.append(rows)
                weights.append([1.0] * len(rows))
                continue
            if units == Units.HYBRID:
                found = field_units(raw, self._counter)
                short = [t for t, is_long in zip(found.texts, found.long) if not is_long]
                long = [t for t, is_long in zip(found.texts, found.long) if is_long]
                self._encode_tokens(long)
                rows = self._table_rows(short, self._tables["field"].vectors_of)
                for text in long:
                    rows += self._token_rows(text)
                per_row.append(rows)
                weights.append([1.0] * len(rows))
                continue
            texts, vector_of, counts = self._unit_texts(raw)
            per_row.append(self._table_rows(texts, vector_of))
            weights.append(counts)
        return per_row, weights

    def _table_rows(self, texts: Sequence[str], vector_of) -> list[int]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._rows_of]
        if missing:
            self._table_chunks.append(vector_of(missing).to(torch.float16).cpu())
            self._rows_of.update({t: self._table_size + i for i, t in enumerate(missing)})
            self._table_size += len(missing)
        return [self._rows_of[t] for t in texts]

    def _token_rows(self, text: str) -> list[int]:
        start, count = self._tokens_of[text]
        return [-(start + j) - 1 for j in range(count)]

    def _unit_texts(self, raw: dict):
        """(unit keys, a function from missing keys to vectors, weights)."""
        units, tables = self.arm.units, self._tables
        if units == Units.CARD:
            return [card_text(raw)], tables["card"].vectors_of, [1.0]
        if units == Units.FIELD:
            texts = list(field_units(raw, self._counter).texts)
            return texts, tables["field"].vectors_of, self._weights(texts)
        if units == Units.VALUE_KEY:
            # one unit per field: the value's vector plus the key's
            pairs = {field_text(k, v): (compact(v), key_text(k)) for k, v in raw.items()}
            self._pairs.update(pairs)
            known = self._pairs

            def summed(missing):
                values = tables["value"].vectors_of([known[m][0] for m in missing]).float()
                keys = tables["key"].vectors_of([known[m][1] for m in missing]).float()
                return values + keys

            texts = list(pairs)
            return texts, summed, [1.0] * len(texts)
        if units == Units.SENTENCE:
            texts = list(sentence_units(raw, self._counter).texts)

            def mixed(missing):
                sentence = tables["sentence"]
                return torch.stack([
                    (sentence if t in sentence.index else tables["field"]).vectors_of([t])[0]
                    for t in missing
                ])

            return texts, mixed, [1.0] * len(texts)
        raise ValueError(units)

    def _weights(self, texts: list[str]) -> list[float]:
        if self.arm.pool == Pool.TOKEN_MEAN:
            return [float(n + 2) for n in self._counter.many(texts)]  # + CLS and SEP
        return [1.0] * len(texts)

    def _encode_tokens(self, texts: Sequence[str]) -> None:
        """Plan token rows for the texts not yet planned: the tokenizer's
        count plus CLS and SEP, capped at the encoder's truncation."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._tokens_of]
        for text, n in zip(missing, self._counter.many(missing)):
            count = min(n + 2, ENCODER_MAX_TOKENS)
            self._tokens_of[text] = (self._token_size, count)
            self._token_size += count
            self._pending_tokens.append(text)


def long_field_token_total(raws: Sequence[dict], counter: TokenCounter) -> int:
    """Tokens (with CLS and SEP) the hybrid arm stores for these cards'
    distinct long fields: for sizing before launch."""
    distinct = {t for raw in raws for t, n in zip(*_texts_and_lengths(raw, counter)) if n > LONG_FIELD_TOKENS}
    return sum(n + 2 for n in counter.many(sorted(distinct)))


def _long_flags(raw: dict, counter: TokenCounter):
    found = field_units(raw, counter)
    return found.texts, found.long


def _texts_and_lengths(raw: dict, counter: TokenCounter):
    texts = [field_text(k, v) for k, v in raw.items()]
    return texts, counter.many(texts)


# ----- the head -----


class SetHead(torch.nn.Module):
    """Pools a packed [B, U, 769] input (unit vectors and weights) to
    [B, 768], then the run's residual MLP (the same module, and the same
    initial weights, as the control's head)."""

    def __init__(self, pool: Pool, mlp: torch.nn.Module) -> None:
        super().__init__()
        self.pool = pool
        self.mlp = mlp
        if pool == Pool.ATTENTION:
            self.attention = AttentionPooling(WIDTH, num_queries=1)
        self.output_dim = mlp.output_dim

    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        if packed.dim() == 2:
            return self.mlp(self._pool_ragged(packed))
        x, weight = packed[..., :WIDTH], packed[..., WIDTH]
        if self.pool == Pool.ATTENTION:
            pooled = self.attention(TokenEncoding(x, (weight > 0).to(x.dtype)))
        else:
            total = weight.sum(1, keepdim=True).clamp(min=1e-6)
            pooled = (x * weight.unsqueeze(-1)).sum(1) / total
        return self.mlp(pooled)

    def _pool_ragged(self, packed: torch.Tensor) -> torch.Tensor:
        """GameUnits.ragged's layout -> [B, 768]: the same pooling as the
        padded path (AttentionPooling's scores and softmax; the weighted
        mean), per segment."""
        batch = int(packed[-1, WIDTH].item())
        body = packed[:-1]
        x, weight, owner = body[:, :WIDTH], body[:, WIDTH], body[:, WIDTH + 1].long()
        if self.pool == Pool.ATTENTION:
            attention = self.attention
            scores = (x @ attention.queries.to(x.dtype).T).squeeze(1) / attention.input_dim ** 0.5
            top = torch.full((batch,), -torch.inf, device=x.device).scatter_reduce(
                0, owner, scores, reduce="amax", include_self=True)
            e = torch.exp(scores - top[owner])
            total = torch.zeros(batch, device=x.device).index_add(0, owner, e)
            share = e / total[owner]
        else:
            total = torch.zeros(batch, device=x.device).index_add(0, owner, weight)
            share = weight / total[owner].clamp(min=1e-6)
        return torch.zeros((batch, WIDTH), device=x.device, dtype=x.dtype).index_add(
            0, owner, share.unsqueeze(1) * x)
