"""Tests for src/dojos/resident/metric/masked_fields.py in a tree run: a
nested path masks its own wildcard key where the cards reach it, and
every present card shows exactly one masked chunk of it, expanded or not."""

from pathlib import Path

import pytest

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.schema.game_id import GameId
from src.utils.chunk_mods.pointer_mod_forms import run_wide_masked_ids
from src.utils.step_planning.size_mods import SizeMod
from src.utils.step_planning.step_planner import PlannedChain
from tests.utils.chunk_mods.tree_run_fakes import NESTED_CARDS, TreeRun, base_cards
from tests.utils.step_planning.bay_views import padded_ids, padded_weights

# Pika: name, attacks (Zap: name, cost; Tail: name), hp. Plain: name,
# faces (front, back: art). Calm: name, attacks (Rest: name), no cost.
_CARDS = [*NESTED_CARDS[:2], {"name": "Calm", "attacks": [{"name": "Rest"}]}, {}]
_COST = MaskedFields.of_paths({GameId.POKEMON: [("attacks", 0, "cost")]})
_KEYS = (
    "name",
    "attacks",
    "attacks[*]",
    "attacks[*].name",
    "attacks[*].cost",
    "hp",
    "faces",
    "faces.front",
    "faces.back",
    "faces.back.art",
)


def _planned(
    run: TreeRun, depth: FrontierDepth, card: str, expanded: bool = False
) -> tuple[list[str], list[int]]:
    """The card named card under _COST's task chain at depth (then an
    ExpandFields to the leaves, skipping the task's masked keys, as a
    TRAIN chain composes it, when expanded): its real slots' keys and ids."""
    fill_spec, mask_spec = _COST.task_specs()
    fill = fill_spec.staged(run.context)
    mask = mask_spec.staged(run.context)
    size_mods: tuple[SizeMod, ...] = fill.size_mods
    if expanded:
        skipped = mask.certainly_masked_keys(GameId.POKEMON)
        size_mods = (*size_mods, run.expand(AllLeaves(), skipped=skipped))
    chain = PlannedChain(depth, size_mods=size_mods, pointer_mods=mask.pointer_mods)
    bay, _ = run.planned(GameId.POKEMON, (chain,))
    names = {run.key_id(GameId.POKEMON, key): key for key in _KEYS}
    row = _row_of(run, card)
    ids = padded_ids(bay)[row][padded_weights(bay)[row] > 0].tolist()
    return [names[key] for key in run.keys_in(bay, row)], ids


def _row_of(run: TreeRun, card: str) -> int:
    """card's row, by the keys only it holds: Pika hp, Plain faces, Calm
    attacks without hp."""
    if card != "Calm":
        return run.row_with(GameId.POKEMON, "hp" if card == "Pika" else "faces")
    cards = base_cards(run, GameId.POKEMON)
    keys = run.shapes.chunk_key_ids[cards.pointers.ids]
    owners = cards.pointers.owners()
    with_attacks = set(owners[keys == run.key_id(GameId.POKEMON, "attacks")].tolist())
    with_hp = set(owners[keys == run.key_id(GameId.POKEMON, "hp")].tolist())
    (result,) = with_attacks - with_hp
    return int(result)


def _masked_id(run: TreeRun, key: str) -> int:
    masked = run_wide_masked_ids(run.tables)[GameId.POKEMON]
    return int(masked[run.key_id(GameId.POKEMON, key)])


@pytest.fixture
def tree_run(tmp_path: Path) -> TreeRun:
    return TreeRun(tmp_path, pokemon_cards=_CARDS)


class TestNestedMaskedField:
    def test_expanded_cards_hide_the_cost_and_show_the_rest(
        self, tree_run: TreeRun
    ) -> None:
        keys, ids = _planned(tree_run, AllLeaves(), "Pika")

        assert keys == [
            "name",
            "attacks[*].name",
            "attacks[*].cost",
            "attacks[*].name",
            "hp",
        ]
        assert ids[2] == _masked_id(tree_run, "attacks[*].cost")

    def test_an_unexpanded_card_hides_the_ancestor_and_shows_the_cost_masked(
        self, tree_run: TreeRun
    ) -> None:
        keys, ids = _planned(tree_run, FIELD_DEPTH, "Pika")

        assert keys == ["name", "attacks", "hp", "attacks[*].cost"]
        assert ids[1] == _masked_id(tree_run, "attacks")

    @pytest.mark.parametrize("card", ["Pika", "Plain", "Calm"])
    @pytest.mark.parametrize(
        "depth, expanded",
        [
            (FIELD_DEPTH, False),
            (Levels(2), False),
            (AllLeaves(), False),
            (FIELD_DEPTH, True),
        ],
    )
    def test_every_card_shows_exactly_one_masked_cost(
        self, tree_run: TreeRun, card: str, depth: FrontierDepth, expanded: bool
    ) -> None:
        keys, ids = _planned(tree_run, depth, card, expanded)

        cost = _masked_id(tree_run, "attacks[*].cost")
        assert keys.count("attacks[*].cost") == 1
        assert ids.count(cost) == 1
