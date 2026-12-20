"""DojoChains: a dojo's chunk-mod chain per segment game and split. The
stages themselves: src/utils/chunk_inputs/staged_chain.py.

Every split runs the dojo's task chain (a mask, a fill; a self-pair
dojo's variants). A TRAIN segment runs the task composed, stage by
stage, with the dojo's augmentation chain, its game's suite and the
every-card suite (DojoBuildContext.dojo_chains), so an augmentation's
borrowing (stage 1) runs before a task's mask (stage 2). The shared
suites add to a dojo's own mods; they never replace them.
"""

from dataclasses import dataclass
from typing import Mapping

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.staged_chain import StagedChain


@dataclass(frozen=True, eq=False)
class DojoChains:
    """A dojo's chains, built once at dojo build.

    task: what every non-TRAIN segment runs.
    train: game -> its TRAIN segments' composed chain, for every game the
        dojo reads (at least one).
    """

    task: StagedChain
    train: Mapping[GameId, StagedChain]

    def __post_init__(self) -> None:
        """Refuse a dojo that reads no game.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for an empty train.
        """
        if not self.train:
            raise ValueError("a dojo's chains need at least one game")

    def chain_for(self, game: GameId, split: Split) -> StagedChain:
        """The chain game's segments run on split.

        Inputs: game, split. Output: StagedChain. Side effects: none.
        Exceptions: ValueError naming a game the dojo does not read.

        Example:
            >>> dojo_chains.chain_for(GameId.MTG, Split.TRAIN).flat
            (borrow, mask)
            >>> dojo_chains.chain_for(GameId.MTG, Split.TEST).flat
            (mask,)
        """
        result = self.train.get(game)
        if result is None:
            games = sorted(known.value for known in self.train)
            raise ValueError(f"no chain for {game.value} cards: the dojo reads {games}")
        if split is not Split.TRAIN:
            result = self.task
        return result

    @property
    def most_added_slots(self) -> int:
        """The most chunks any game's TRAIN chain can add to one card (run
        assembly refuses more than run.extra_slots).

        Inputs: none. Output: int >= 0. Side effects: none.
        Exceptions: none.
        """
        return max(chain.added_slots for chain in self.train.values())
