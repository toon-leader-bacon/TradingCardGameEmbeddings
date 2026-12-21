"""Tests for DojoChains."""

from types import MappingProxyType

import pytest

from src.dojos.resident.dojo_chains import DojoChains
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.staged_chain import StagedChain
from tests.utils.chunk_inputs.chunk_input_fakes import FakeSizeMod, fake_vector_mod

_TASK = StagedChain(vector_mods=(fake_vector_mod("task"),))
_WIDE = StagedChain(size_mods=(FakeSizeMod("every", added=3),))
_CHAINS = DojoChains(
    _TASK, MappingProxyType({GameId.MTG: _WIDE.then(_TASK), GameId.GUNDAM: _TASK})
)


class TestDojoChains:
    def test_train_runs_each_games_own_chain(self) -> None:
        assert _CHAINS.chain_for(GameId.MTG, Split.TRAIN) == _WIDE.then(_TASK)
        assert _CHAINS.chain_for(GameId.GUNDAM, Split.TRAIN) == _TASK

    @pytest.mark.parametrize("split", [Split.VALIDATION, Split.TEST])
    def test_scoring_splits_run_the_task_alone(self, split: Split) -> None:
        assert _CHAINS.chain_for(GameId.MTG, split) == _TASK

    def test_a_game_the_dojo_does_not_read_is_refused(self) -> None:
        chains = DojoChains(_TASK, {GameId.MTG: _TASK})
        with pytest.raises(ValueError, match=r"gundam cards: the dojo reads \['mtg'\]"):
            chains.chain_for(GameId.GUNDAM, Split.TRAIN)

    def test_no_games_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one game"):
            DojoChains(_TASK, {})
