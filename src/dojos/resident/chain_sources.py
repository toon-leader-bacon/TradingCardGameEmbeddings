"""What a dojo segment's chunk-mod chain is composed from (ChainSources),
how (composed_chain_of), and a dojo's composed chains per segment game
and split (DojoChains). The stages themselves: staged_chain.py.

A segment's TRAIN chain has four sources, each already a StagedChain:
the dojo's task mods, its augmentation chain, its game's suite and the
every-card suite. They are composed stage by stage, so an augmentation's
borrowing (stage 1) runs before a task's mask (stage 2). Other splits
run the task alone. The shared suites add to a dojo's own mods; they
never replace them.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_inputs.staged_chain import EMPTY_CHAIN, StagedChain


@dataclass(frozen=True)
class ChainSources:
    """What one segment's chain is composed from.

    task: the dojo's required mods (a mask, a fill; a self-pair dojo's
        variants), on every split.
    dojo: the config chain the dojo names (augmentation:); TRAIN only.
    game: the segment game's suite; TRAIN only. Empty when the game has
        none or the dojo opts out.
    every_card: the run's every-card suite; TRAIN only. Empty when the
        run has none or the dojo opts out.
    """

    task: StagedChain
    dojo: StagedChain = EMPTY_CHAIN
    game: StagedChain = EMPTY_CHAIN
    every_card: StagedChain = EMPTY_CHAIN


def composed_chain_of(sources: ChainSources, split: Split) -> StagedChain:
    """The segment's chain on split: on TRAIN every source, stage by
    stage in the order task, dojo, game, every-card; on any other split
    the task alone.

    Inputs: sources, split.
    Output: StagedChain.
    Side effects: none.
    Exceptions: none.

    Example:
        >>> sources = ChainSources(task=StagedChain(pointer_mods=(mask,)),
        ...                        dojo=StagedChain(size_mods=(borrow,)))
        >>> composed_chain_of(sources, Split.TRAIN).flat
        (borrow, mask)
        >>> composed_chain_of(sources, Split.VALIDATION).flat
        (mask,)
    """
    if split is not Split.TRAIN:
        return sources.task

    # Stage by stage, sources in their fixed order
    result = sources.task
    for augmentation in (sources.dojo, sources.game, sources.every_card):
        result = result.then(augmentation)
    return result


@dataclass(frozen=True, eq=False)
class DojoChains:
    """A dojo's composed chains: one per (segment game, split), built
    once at dojo build. DojoChains.of is the way to make one.

    chains: (game, split) -> the composed chain, for every game the dojo
        reads and every split.
    """

    chains: Mapping[tuple[GameId, Split], StagedChain]

    @classmethod
    def of(cls, sources: Mapping[GameId, ChainSources]) -> "DojoChains":
        """Every (game, split) chain composed from each game's sources.

        Inputs: sources (game -> its segments' sources; at least one).
        Output: DojoChains.
        Side effects: none.
        Exceptions: ValueError for no games.

        Example:
            >>> chains = DojoChains.of({GameId.MTG: ChainSources(task)})
            >>> chains.chain_for(GameId.MTG, Split.TEST).flat
            ()
        """
        result: dict[tuple[GameId, Split], StagedChain] = {}

        # Validate: a dojo reads at least one game
        if not sources:
            raise ValueError("a dojo's chains need at least one game's sources")

        # Each game's chain on each split
        for game, game_sources in sources.items():
            for split in Split:
                result[(game, split)] = composed_chain_of(game_sources, split)
        return cls(MappingProxyType(result))

    def chain_for(self, game: GameId, split: Split) -> StagedChain:
        """The chain game's segments run on split.

        Inputs: game, split. Output: StagedChain. Side effects: none.
        Exceptions: ValueError naming a game the dojo does not read.

        Example:
            >>> dojo_chains.chain_for(GameId.MTG, Split.TRAIN).flat
            (borrow, mask)
        """
        result = self.chains.get((game, split))
        if result is None:
            games = sorted({known.value for known, _ in self.chains})
            raise ValueError(f"no chain for {game.value} cards: the dojo reads {games}")
        return result

    @property
    def most_added_slots(self) -> int:
        """The most chunks any game's TRAIN chain can add to one card (run
        assembly refuses more than run.extra_slots).

        Inputs: none. Output: int >= 0. Side effects: none.
        Exceptions: none.
        """
        return max(
            chain.added_slots
            for (_, split), chain in self.chains.items()
            if split is Split.TRAIN
        )
