"""A run config's `chunk_mods:` section -> named chunk-mod chains (specs
for src/utils/chunk_mods/, built per run by built_staged_chain).

    chunk_mods:
      deck_masked:
        - {kind: mask, select: {kind: deck_key_groups}}
        - {kind: drop, select: {kind: rate, rate: 0.1}}
      jittered:
        - {kind: expand, depth: -1, select: {kind: rate, rate: 0.3}}
        - {kind: borrow, low: 1, high: 2, source: same_game}
        - {kind: shuffle}
        - {kind: dim, low: 0.25, high: 0.75, select: {kind: count, low: 1, high: 2}}
        - {kind: blend, low: 0.0, high: 1.0, select: {kind: rate, rate: 0.1}}
        - {kind: noise, std: 0.1, select: {kind: rate, rate: 0.2}}
      canonical: []

A chain lists its mods in stage order (src/utils/chunk_mods/
staged_chain.py): expand and borrow first (stage 1), then mask, drop and shuffle
(stage 2), then dim, blend and noise (stage 3); a run refuses a chain
out of that order when it builds it. Edits (drop, dim, mask, blend,
noise) and expand require `select:`; borrow and shuffle take none. An
edit's and borrow's parameters are optional (the specs' defaults); a
selection's are required (rate; count's low and high). Expand's `depth`
(default -1, every leaf) is a frontier depth; its `select:` is rate,
count or `{kind: fixed_keys, keys: {<game>: [<key>, ...]}}` (exact keys),
never deck key groups. Expand runs only through the step planner.
"""

from functools import partial
from typing import Any, Callable

from src.utils.chunk_mods.chunk_edits import (
    ChunkEditSpec,
    DimEdit,
    DropEdit,
    KeyMeanBlendSpec,
    KeyScaledNoiseSpec,
    MaskEdit,
    SelectedEditSpec,
)
from src.data_refinement.card_chunking.frontier_depth import (
    AllLeaves,
    frontier_depth_of,
)
from src.utils.chunk_mods.staged_chain import ChunkModSpec
from src.utils.chunk_mods.chunk_selections import (
    SelectionSpec,
    CountSelectionSpec,
    DeckKeyGroupsSpec,
    FixedKeysSpec,
    RateSelectionSpec,
)
from src.utils.chunk_mods.expand_fields import ExpandFieldsSpec
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_mods.selection_forms import ExpansionSelectionSpec
from src.utils.chunk_mods.chunk_slot_mods import (
    BorrowSource,
    BorrowSpec,
    ShuffleChunksSpec,
)
from src.training.config_parsing.config_section import (
    ConfigSection,
    build_flat_dataclass,
    choice_of,
    parse_by_kind,
)
from src.training.config_parsing.plan_parsing import parse_game


def parse_chunk_mod_chains(
    section: ConfigSection,
) -> dict[str, tuple[ChunkModSpec, ...]]:
    """The `chunk_mods:` section: chain name -> its specs in order (an
    empty list is the canonical cards).

    Inputs: section ("chunk_mods", possibly empty). Output: dict.
    Side effects: records the keys as read.
    Exceptions: ValueError, naming the location, for a malformed entry,
        an unknown kind or key, or a parameter a spec refuses.

    Example:
        >>> parse_chunk_mod_chains(top.optional_section("chunk_mods"))["deck_masked"]
        (SelectedEditSpec(selection=DeckKeyGroupsSpec(), edit=MaskEdit()), ...)
    """
    result: dict[str, tuple[ChunkModSpec, ...]] = {}

    # Each chain: its entries, each by kind
    for name in section.keys():
        result[name] = tuple(
            parse_by_kind(entry, _MOD_PARSERS)
            for entry in section.required_section_list(name)
        )
    section.reject_unread_keys()
    return result


def _selected(section: ConfigSection, edit: type[ChunkEditSpec]) -> SelectedEditSpec:
    """An edit entry -> SelectedEditSpec: its `select:` section (by kind),
    then the edit's flat parameters (build_flat_dataclass, which refuses
    unread keys, so select is read first).

    Private helper - consumer is _MOD_PARSERS.
    Inputs: section (the entry), edit (its spec class, a flat dataclass).
    Output: SelectedEditSpec. Side effects: records keys as read.
    Exceptions: ValueError for a missing or malformed select, or a
        malformed parameter.
    """
    selection = parse_by_kind(section.required_section("select"), _SELECTION_PARSERS)
    return SelectedEditSpec(selection, build_flat_dataclass(edit, section))


def _parse_borrow(section: ConfigSection) -> BorrowSpec:
    """A borrow entry -> BorrowSpec (low, high, source optional; absent
    ones take the spec's defaults). Not build_flat_dataclass: source is
    an enum.

    Private helper - consumer is _MOD_PARSERS.
    Inputs: section. Output: BorrowSpec. Side effects: records keys.
    Exceptions: ValueError as the spec, or an unknown source.
    """
    values: dict[str, Any] = {}
    for count in ("low", "high"):
        if section.has(count):
            values[count] = section.required(count, int)
    if section.has("source"):
        where = section.location_of("source")
        values["source"] = choice_of(
            section.required("source", str), BorrowSource, where
        )
    return BorrowSpec(**values)


def _parse_expand(section: ConfigSection) -> ExpandFieldsSpec:
    """An expand entry -> ExpandFieldsSpec: its `select:` (rate, count or
    fixed keys), then `depth` (optional, -1: every leaf).

    Private helper - consumer is _MOD_PARSERS.
    Inputs: section. Output: ExpandFieldsSpec. Side effects: records keys.
    Exceptions: ValueError for a missing or refused select (deck key
        groups), or a depth below -1.
    """
    selection = parse_by_kind(
        section.required_section("select"), _EXPAND_SELECTION_PARSERS
    )
    if not section.has("depth"):
        return ExpandFieldsSpec(selection, AllLeaves())
    return ExpandFieldsSpec(
        selection, frontier_depth_of(section.required("depth", int))
    )


def _parse_fixed_keys(section: ConfigSection) -> FixedKeysSpec:
    """A fixed_keys selection -> FixedKeysSpec: `keys:` game -> key names.

    Private helper - consumer is _EXPAND_SELECTION_PARSERS.
    Inputs: section. Output: FixedKeysSpec. Side effects: records keys.
    Exceptions: ValueError for an unknown game, or as FixedKeys.of (no
        game, a game with no key).
    """
    keys = section.required_section("keys")
    by_game = {
        parse_game(name, keys.location_of(name)): keys.required_str_list(name)
        for name in keys.keys()
    }
    return FixedKeysSpec(FixedKeys.of(by_game))


def _refuse_deck_groups(section: ConfigSection) -> ExpansionSelectionSpec:
    """Refuse deck key groups for expand, saying why.

    Private helper - consumer is _EXPAND_SELECTION_PARSERS.
    Inputs: section. Output: never. Side effects: none.
    Exceptions: ValueError, always.
    """
    raise ValueError(
        f"{section.where}: expand cannot select deck key groups (the game "
        "suites mask the deck-defining fields; expanding them spends width "
        "on hidden text)"
    )


# Each selection kind's parser, by its config name (flat dataclasses)
_SELECTION_PARSERS: dict[str, Callable[[ConfigSection], SelectionSpec]] = {
    "rate": partial(build_flat_dataclass, RateSelectionSpec),
    "count": partial(build_flat_dataclass, CountSelectionSpec),
    "deck_key_groups": partial(build_flat_dataclass, DeckKeyGroupsSpec),
}

# Expand's selections: the ones with an unwidened host form
# (ExpansionSelectionSpec)
_EXPAND_SELECTION_PARSERS: dict[
    str, Callable[[ConfigSection], ExpansionSelectionSpec]
] = {
    "rate": partial(build_flat_dataclass, RateSelectionSpec),
    "count": partial(build_flat_dataclass, CountSelectionSpec),
    "fixed_keys": _parse_fixed_keys,
    "deck_key_groups": _refuse_deck_groups,
}

# Each mod kind's parser, by its config name
_MOD_PARSERS: dict[str, Callable[[ConfigSection], ChunkModSpec]] = {
    "drop": partial(_selected, edit=DropEdit),
    "dim": partial(_selected, edit=DimEdit),
    "mask": partial(_selected, edit=MaskEdit),
    "blend": partial(_selected, edit=KeyMeanBlendSpec),
    "noise": partial(_selected, edit=KeyScaledNoiseSpec),
    "borrow": _parse_borrow,
    "shuffle": partial(build_flat_dataclass, ShuffleChunksSpec),
    "expand": _parse_expand,
}
