"""Per-card targets for the probes: one game's labels and statistics as
tensors aligned to that game's card rows (CardRows' row order under the
parent's holdout).

Two families (NOTEBOOK.md, "The outcome panel"):
- RETENTION: card fields that are in the card text (masks, regressions,
  cross-game rarity tier, binder fields of the label-only games).
- INFERENCE: card statistics that are not in the text (17lands win rate,
  inclusion rates, Slay the Spire 2 run statistics).

Proof-of-concept code for this experiment only (analysis/); the shape is
meant to inform a later src/ design of resident target tables.

    from card_targets import targets_for_game
    targets = targets_for_game(GameId.HEARTHSTONE, rows)
"""

import json
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, Iterable, Mapping
from uuid import UUID

import numpy as np
import pandas as pd
import torch

from src.schema.game_id import GameId
from src.training.resident_training.card_rows import CardRows

METRICS = Path("data/metrics")
BINDER = Path("data/final/cards")
# A class with fewer rows than this folds into OTHER_CLASS
MIN_CLASS_ROWS = 5
OTHER_CLASS = "__other__"
# 17lands: a set's per-card drawn win rate needs this many games
MIN_17LANDS_GAMES = 200
# Run statistics need this many runs per card
MIN_RUN_SAMPLES = 30


class TargetFamily(StrEnum):
    """Whether a target is in the card text (retention) or not (inference)."""

    RETENTION = "retention"
    INFERENCE = "inference"


class TargetKind(StrEnum):
    """Classes (one-hot ridge, argmax) or a number (ridge regression)."""

    CLASSES = "classes"
    NUMBER = "number"


@dataclass(frozen=True, eq=False)
class CardTarget:
    """One target over one game's rows.

    values: CLASSES: int64 [n] codes, -1 where a row has no label;
        NUMBER: float32 [n], NaN where a row has no value.
    class_count: CLASSES: codes run 0..class_count-1; NUMBER: 0.
    class_names: CLASSES: the label text of each code; NUMBER: empty.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError if values disagree with kind.
    """

    game: GameId
    name: str
    family: TargetFamily
    kind: TargetKind
    values: torch.Tensor
    class_count: int
    class_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind == TargetKind.CLASSES and self.values.dtype != torch.int64:
            raise ValueError(f"{self.name}: class codes must be int64")
        if self.kind == TargetKind.NUMBER and self.values.dtype != torch.float32:
            raise ValueError(f"{self.name}: numbers must be float32")

    @property
    def labelled(self) -> torch.Tensor:
        """bool [n]: rows that carry this target. Inputs: none.
        Output: bool tensor. Side effects: none. Exceptions: none."""
        if self.kind == TargetKind.CLASSES:
            return self.values >= 0
        return ~torch.isnan(self.values)


# A reader returns uuid -> raw label (str for classes, float for numbers)
RawLabels = Mapping[UUID, object]


@dataclass(frozen=True)
class TargetSource:
    """Where one target comes from: its name, family, kind and a reader."""

    game: GameId
    name: str
    family: TargetFamily
    kind: TargetKind
    read: Callable[[], RawLabels]


def targets_for_game(game: GameId, rows: CardRows) -> list[CardTarget]:
    """Every registered target of game, over rows; targets with fewer than
    20 labelled rows are left out.

    Inputs: game, rows (that game's CardRows).
    Output: list[CardTarget], in registry order.
    Side effects: reads parquets and the binder file.
    Exceptions: ValueError if rows is another game's; I/O errors.

    Example:
        >>> [t.name for t in targets_for_game(GameId.SLAY_THE_SPIRE_2, rows)][:2]
        ['card_type', 'color']
    """
    if rows.game != game:
        raise ValueError(f"rows are {rows.game.value}'s, not {game.value}'s")
    row_of = {uuid: row for row, uuid in enumerate(rows.card_uuids)}
    result: list[CardTarget] = []
    for source in (source for source in TARGET_SOURCES if source.game == game):
        target = _target_of(source, source.read(), row_of, rows.count)
        if int(target.labelled.sum()) >= 20:
            result.append(target)
    return result


def deck_count_target(game: GameId, counts: np.ndarray) -> CardTarget:
    """An inference target from deck membership counts: log(1 + count) per
    row (NaN for rows never in any counted deck is not used: every row
    gets a value, zero included).

    Inputs: game, counts (int [n], decks each row appears in).
    Output: CardTarget named "log_deck_count".
    Side effects: none. Exceptions: none.

    Example:
        >>> deck_count_target(GameId.GUNDAM, np.array([0, 3])).values
        tensor([0.0000, 1.3863])
    """
    values = torch.from_numpy(np.log1p(counts.astype(np.float32)))
    return CardTarget(
        game, "log_deck_count", TargetFamily.INFERENCE, TargetKind.NUMBER, values, 0
    )


def _target_of(
    source: TargetSource, raw: RawLabels, row_of: Mapping[UUID, int], count: int
) -> CardTarget:
    """Private helper - single consumer is targets_for_game. Raw labels
    placed on rows; classes coded in sorted order after folding rare ones.
    Inputs: source, raw, row_of (uuid -> row), count (rows).
    Output: CardTarget. Side effects: none. Exceptions: none."""
    placed = {row_of[uuid]: value for uuid, value in raw.items() if uuid in row_of}
    if source.kind == TargetKind.NUMBER:
        values = np.full(count, np.nan, dtype=np.float32)
        for row, value in placed.items():
            values[row] = float(value)  # type: ignore[arg-type]
        return CardTarget(
            source.game,
            source.name,
            source.family,
            source.kind,
            torch.from_numpy(values),
            0,
        )
    texts = {row: str(value) for row, value in placed.items()}
    frequency = Counter(texts.values())
    folded = {
        row: (text if frequency[text] >= MIN_CLASS_ROWS else OTHER_CLASS)
        for row, text in texts.items()
    }
    names = sorted(set(folded.values()))
    code_of = {name: code for code, name in enumerate(names)}
    codes = np.full(count, -1, dtype=np.int64)
    for row, text in folded.items():
        codes[row] = code_of[text]
    return CardTarget(
        source.game,
        source.name,
        source.family,
        source.kind,
        torch.from_numpy(codes),
        len(names),
        tuple(names),
    )


# ----- readers (the edge: raw files to uuid -> label) -----


def _mask_parquet(relative: str) -> Callable[[], RawLabels]:
    """A masked-field parquet (nocab_uuid, masked_field, label)."""

    def read() -> RawLabels:
        frame = pd.read_parquet(METRICS / relative, columns=["nocab_uuid", "label"])
        return {UUID(str(u)): label for u, label in zip(frame.nocab_uuid, frame.label)}

    return read


def _rarity_tier(game: GameId) -> Callable[[], RawLabels]:
    """cross_game/rarity_tier.parquet's rows for one game."""

    def read() -> RawLabels:
        frame = pd.read_parquet(METRICS / "cross_game" / "rarity_tier.parquet")
        frame = frame[frame.source_game == game.value]
        return {UUID(str(u)): label for u, label in zip(frame.nocab_uuid, frame.label)}

    return read


def _statistic(
    relative: str, column: str, count_column: str | None, minimum: int
) -> Callable[[], RawLabels]:
    """A per-card statistic parquet; rows below minimum samples dropped."""

    def read() -> RawLabels:
        frame = pd.read_parquet(METRICS / relative)
        if count_column is not None:
            frame = frame[frame[count_column] >= minimum]
        frame = frame[np.isfinite(frame[column].astype(float))]
        return {UUID(str(u)): float(v) for u, v in zip(frame.nocab_uuid, frame[column])}

    return read


def _seventeenlands_win_rate() -> RawLabels:
    """MTG drawn (GIH) win rate, PremierDraft, z-scored within each set,
    averaged over the sets a card appears in."""
    root = METRICS / "seventeenlands" / "game_data" / "drawn_win_rate"
    per_card: dict[UUID, list[float]] = {}
    for path in sorted(root.glob("*/PremierDraft.parquet")):
        frame = pd.read_parquet(path)
        frame = frame[frame.games >= MIN_17LANDS_GAMES]
        if len(frame) < 20:
            continue
        rate = frame.value_sum / frame.games
        z = (rate - rate.mean()) / rate.std()
        for uuid, value in zip(frame.nocab_uuid, z):
            per_card.setdefault(UUID(str(uuid)), []).append(float(value))
    return {uuid: float(np.mean(values)) for uuid, values in per_card.items()}


def _binder_field(
    game: GameId, field: str, kind: TargetKind
) -> Callable[[], RawLabels]:
    """One raw_content field of the game's binder file; lists become a
    sorted, joined string; numbers parse as float (unparseable dropped)."""

    def read() -> RawLabels:
        result: dict[UUID, object] = {}
        for line in _binder_lines(game):
            card = json.loads(line)
            value = card.get("raw_content", {}).get(field)
            parsed = _field_value(value, kind)
            if parsed is not None:
                result[UUID(card["nocab_uuid"])] = parsed
        return result

    return read


def _binder_lines(game: GameId) -> Iterable[str]:
    """The binder file's lines for game."""
    with (BINDER / f"{game.value}.jsonl").open(encoding="utf-8") as handle:
        yield from handle


def _field_value(value: object, kind: TargetKind) -> object | None:
    """A binder value as a label, or None when absent or unusable."""
    if value is None or value == "" or value == []:
        return None
    if kind == TargetKind.NUMBER:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
    if isinstance(value, list):
        return "|".join(sorted(str(item) for item in value))
    return str(value)


def _masks(game: GameId, folder: str, names: Iterable[str]) -> list[TargetSource]:
    """Retention class targets from <folder>/<name>_mask.parquet."""
    return [
        TargetSource(
            game,
            name,
            TargetFamily.RETENTION,
            TargetKind.CLASSES,
            _mask_parquet(f"{folder}/{name}_mask.parquet"),
        )
        for name in names
    ]


def _regressions(game: GameId, folder: str, names: Iterable[str]) -> list[TargetSource]:
    """Retention number targets from <folder>/<name>_regression.parquet."""
    return [
        TargetSource(
            game,
            name,
            TargetFamily.RETENTION,
            TargetKind.NUMBER,
            _mask_parquet(f"{folder}/{name}_regression.parquet"),
        )
        for name in names
    ]


def _binder(game: GameId, fields: Mapping[str, TargetKind]) -> list[TargetSource]:
    """Retention targets read from binder fields."""
    return [
        TargetSource(
            game, field, TargetFamily.RETENTION, kind, _binder_field(game, field, kind)
        )
        for field, kind in fields.items()
    ]


def _rarity_tiers(games: Iterable[GameId]) -> list[TargetSource]:
    """The cross-game rarity tier, one retention target per game."""
    return [
        TargetSource(
            game,
            "rarity_tier",
            TargetFamily.RETENTION,
            TargetKind.CLASSES,
            _rarity_tier(game),
        )
        for game in games
    ]


def _inference(
    game: GameId, name: str, relative: str, column: str, count_column: str | None
) -> TargetSource:
    """An inference number target from a statistic parquet."""
    return TargetSource(
        game,
        name,
        TargetFamily.INFERENCE,
        TargetKind.NUMBER,
        _statistic(relative, column, count_column, MIN_RUN_SAMPLES),
    )


_C, _N = TargetKind.CLASSES, TargetKind.NUMBER
TARGET_SOURCES: tuple[TargetSource, ...] = (
    *_masks(GameId.MTG, "scryfall", ("card_type", "colors", "rarity")),
    *_regressions(GameId.MTG, "scryfall", ("cmc", "power", "toughness")),
    TargetSource(
        GameId.MTG,
        "17lands_gih_win_rate",
        TargetFamily.INFERENCE,
        TargetKind.NUMBER,
        _seventeenlands_win_rate,
    ),
    *_masks(
        GameId.HEARTHSTONE,
        "hearthstonejson",
        ("card_type", "class", "races", "rarity", "spell_school"),
    ),
    *_regressions(GameId.HEARTHSTONE, "hearthstonejson", ("attack", "cost", "health")),
    *_masks(GameId.POKEMON, "pokemon_tcg", ("stage", "types", "weakness")),
    *_regressions(GameId.POKEMON, "pokemon_tcg", ("hp", "retreat_cost")),
    *_masks(
        GameId.FLESH_AND_BLOOD, "cardvault_fabtcg", ("card_type", "class", "pitch")
    ),
    *_regressions(
        GameId.FLESH_AND_BLOOD, "cardvault_fabtcg", ("cost", "defense", "power")
    ),
    _inference(
        GameId.FLESH_AND_BLOOD,
        "inclusion_rate",
        "fabtcg_decklists/card_inclusion_rate.parquet",
        "inclusion_rate",
        None,
    ),
    *_masks(
        GameId.SLAY_THE_SPIRE_2, "spire_codex", ("card_type", "color", "cost", "rarity")
    ),
    _inference(
        GameId.SLAY_THE_SPIRE_2,
        "win_rate",
        "sts2_runs/card_win_rate.parquet",
        "win_rate",
        "sample_count",
    ),
    _inference(
        GameId.SLAY_THE_SPIRE_2,
        "upgrade_rate",
        "sts2_runs/card_upgrade_rate.parquet",
        "upgrade_rate",
        "sample_count",
    ),
    *_masks(GameId.DOMINION, "dominiontabs", ("set", "type")),
    *_regressions(GameId.DOMINION, "dominiontabs", ("cost",)),
    *_rarity_tiers(
        (GameId.MTG, GameId.POKEMON, GameId.HEARTHSTONE, GameId.YUGIOH, GameId.LORCANA)
    ),
    # TEST-tier label-only and held-out games: binder fields
    *_binder(
        GameId.GUNDAM,
        {"type": _C, "color": _C, "rarity": _C, "level": _N, "cost": _N, "zones": _C},
    ),
    *_binder(
        GameId.RIFTBOUND,
        {"type": _C, "domains": _C, "rarity": _C, "energy": _N, "might": _N},
    ),
    *_binder(
        GameId.UNION_ARENA,
        {"type": _C, "series": _C, "energy_color": _C, "rarity": _C, "energy_cost": _N},
    ),
    # VALIDATION-tier game: read only in the one VALIDATION pass
    *_masks(
        GameId.GWENT,
        "gwent_one",
        ("faction", "type", "rarity", "provision", "color", "set"),
    ),
    _inference(
        GameId.GWENT,
        "inclusion_rate",
        "play_gwent/card_inclusion_rate.parquet",
        "inclusion_rate",
        None,
    ),
)
