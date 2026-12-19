"""Tests for chain sources: composed_chain_of and DojoChains."""

from dataclasses import dataclass

import pytest
import torch

from src.dojos.resident.chain_sources import (
    ChainSources,
    DojoChains,
    composed_chain_of,
)
from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.mod_stage import ModStage
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN, staged_chain_of


@dataclass(frozen=True)
class _Mod:
    """A fake mod (never applied); label tells the sources apart."""

    stage: ModStage
    label: str
    added_slots: int = 0
    draws_randomly: bool = False

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        raise AssertionError("never applied")


_TASK = _Mod(ModStage.VECTOR, "task")
_DOJO = _Mod(ModStage.POINTER, "dojo")
_GAME = _Mod(ModStage.POINTER, "game")
_EVERY = _Mod(ModStage.SIZE_CHANGING, "every", added_slots=3)
_SOURCES = ChainSources(
    staged_chain_of((_TASK,)),
    staged_chain_of((_DOJO,)),
    staged_chain_of((_GAME,)),
    staged_chain_of((_EVERY,)),
)


class TestComposedChainOf:
    def test_train_composes_every_source_stage_by_stage(self) -> None:
        chain = composed_chain_of(_SOURCES, Split.TRAIN)

        # Stage 1, then stage 2 in source order (dojo before game), then 3
        assert [mod.label for mod in chain.flat] == ["every", "dojo", "game", "task"]

    @pytest.mark.parametrize("split", [Split.VALIDATION, Split.TEST])
    def test_scoring_splits_run_the_task_alone(self, split: Split) -> None:
        assert composed_chain_of(_SOURCES, split).flat == (_TASK,)

    def test_absent_sources_are_empty(self) -> None:
        chain = composed_chain_of(ChainSources(EMPTY_CHAIN), Split.TRAIN)
        assert chain == EMPTY_CHAIN


class TestDojoChains:
    def test_each_game_has_its_own_chain_per_split(self) -> None:
        plain = ChainSources(staged_chain_of((_TASK,)))

        chains = DojoChains.of({GameId.MTG: _SOURCES, GameId.GUNDAM: plain})

        assert len(chains.chain_for(GameId.MTG, Split.TRAIN).flat) == 4
        assert chains.chain_for(GameId.GUNDAM, Split.TRAIN).flat == (_TASK,)
        assert chains.chain_for(GameId.MTG, Split.TEST).flat == (_TASK,)

    def test_most_added_slots_is_the_widest_train_chain(self) -> None:
        plain = ChainSources(EMPTY_CHAIN)

        chains = DojoChains.of({GameId.MTG: _SOURCES, GameId.GUNDAM: plain})

        assert chains.most_added_slots == 3
        assert DojoChains.of({GameId.MTG: plain}).most_added_slots == 0

    def test_a_game_the_dojo_does_not_read_is_refused(self) -> None:
        chains = DojoChains.of({GameId.MTG: _SOURCES})
        with pytest.raises(ValueError, match=r"gundam cards: the dojo reads \['mtg'\]"):
            chains.chain_for(GameId.GUNDAM, Split.TRAIN)

    def test_no_games_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one game"):
            DojoChains.of({})
