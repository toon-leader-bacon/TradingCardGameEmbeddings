"""Tests for shared_suites_of: the run's every-card and game suites."""

import logging
from pathlib import Path
from types import MappingProxyType

import pytest

from src.data_refinement.card_chunking.chunker_kind import ChunkerKind
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.config_parsing.shared_augmentation_parsing import (
    DEFAULT_SHARED_AUGMENTATIONS,
    SharedAugmentations,
)
from src.training.resident.shared_suite_building import shared_suites_of
from src.utils.chunk_mods import chunk_selections
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.staged_chain import EMPTY_CHAIN, ChunkModSpec
from src.utils.chunk_mods.chunk_slot_mods import BorrowSpec, ShuffleChunksSpec
from tests.utils.chunk_inputs.chunk_input_fakes import two_games_context

_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset({GameId.GUNDAM}))
_CHAINS: dict[str, tuple[ChunkModSpec, ...]] = {
    "shuffled": (ShuffleChunksSpec(),),
    "borrowing": (BorrowSpec(1, 2),),
    "unordered": (ShuffleChunksSpec(), BorrowSpec(1, 2)),
}


def _context(root: Path, kind: ChunkerKind = ChunkerKind.FIELD) -> ChunkModContext:
    return two_games_context(root, _HOLDOUT, kind)


def _config(
    every_card: str | None = None,
    games: dict[GameId, str | None] | None = None,
) -> SharedAugmentations:
    # The fixture's cards lack the deck masks' keys: name each game's suite
    listed: dict[GameId, str | None] = {
        GameId.MTG: None,
        GameId.GUNDAM: None,
    }
    listed.update(games or {})
    return SharedAugmentations(every_card, MappingProxyType(listed))


class TestSharedSuitesOf:
    def test_named_suites_are_built(self, tmp_path: Path) -> None:
        config = _config("borrowing", {GameId.MTG: "shuffled"})

        suites = shared_suites_of(config, _CHAINS, _context(tmp_path))

        (borrow,) = suites.every_card.size_mods
        assert borrow.max_added(GameId.MTG) == 2
        assert len(suites.game_suite(GameId.MTG).pointer_mods) == 1
        assert suites.game_suite(GameId.GUNDAM) == EMPTY_CHAIN

    def test_no_suite_leaves_the_chains_empty(self, tmp_path: Path) -> None:
        suites = shared_suites_of(_config(), _CHAINS, _context(tmp_path))

        assert suites.every_card == EMPTY_CHAIN
        assert suites.game_suite(GameId.MTG) == EMPTY_CHAIN

    def test_an_unlisted_game_takes_its_builtin_suite(self, tmp_path: Path) -> None:
        # The built-in mtg suite masks deck key groups the fixture lacks,
        # so building it is refused under the suite's name
        config = SharedAugmentations(None, MappingProxyType({GameId.GUNDAM: None}))
        with pytest.raises(ValueError, match="shared_augmentations.games.mtg: "):
            shared_suites_of(config, _CHAINS, _context(tmp_path))

    def test_none_opts_a_game_out_of_its_builtin_suite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # mtg's table names a fixture key; gundam's names none of gundam's
        rarity = frozenset({"rarity"})
        tables = {GameId.MTG: {rarity: 1.0}, GameId.GUNDAM: {rarity: 1.0}}
        monkeypatch.setattr(chunk_selections, "deck_key_groups_for", tables.__getitem__)
        context = _context(tmp_path)
        opted_out = SharedAugmentations(None, MappingProxyType({GameId.GUNDAM: None}))

        suites = shared_suites_of(opted_out, _CHAINS, context)

        assert len(suites.game_suite(GameId.MTG).pointer_mods) == 2
        assert suites.game_suite(GameId.GUNDAM) == EMPTY_CHAIN
        with pytest.raises(ValueError, match="shared_augmentations.games.gundam: "):
            shared_suites_of(DEFAULT_SHARED_AUGMENTATIONS, _CHAINS, context)

    def test_a_chain_out_of_stage_order_is_named(self, tmp_path: Path) -> None:
        config = _config("unordered")
        with pytest.raises(
            ValueError, match="shared_augmentations.every_card: .*stage"
        ):
            shared_suites_of(config, _CHAINS, _context(tmp_path))

    def test_a_whole_card_run_has_no_suites(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        context = _context(tmp_path, ChunkerKind.WHOLE_CARD)
        config = _config("borrowing")

        with caplog.at_level(logging.INFO):
            suites = shared_suites_of(config, _CHAINS, context)

        assert suites.every_card == EMPTY_CHAIN
        assert suites.game_suite(GameId.MTG) == EMPTY_CHAIN
        assert "whole-card run" in caplog.text

    def test_a_listed_game_the_run_does_not_read_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        config = _config(games={GameId.GWENT: "shuffled"})

        with caplog.at_level(logging.INFO):
            suites = shared_suites_of(config, _CHAINS, _context(tmp_path))

        assert "gwent" in caplog.text
        assert suites.game_suite(GameId.GWENT) == EMPTY_CHAIN
