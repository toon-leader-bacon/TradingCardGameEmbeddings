"""RunChains: the run's chain table for the step planner (plans/
step_planner.md, "The planner"): every planned dojo's composed chain per
(segment game, split), each distinct chain once, and each dojo's
ChainIndices into it. planned_chains_of turns the table into the
planner's host forms and the run's vector mod table.
"""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from src.data_refinement.card_chunking.frontier_depth import FrontierDepth
from src.dojos.resident.planned_dojo import ChainIndices
from src.dojos.resident.resident_dojo import ResidentDojo
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.utils.chunk_mods.staged_chain import StagedChain


@dataclass(frozen=True, eq=False)
class RunChains:
    """chains: the table, each distinct chain object once, in first
    appearance (dojo order, then game, then split). indices: per dojo
    name, its ChainIndices into chains."""

    chains: tuple[StagedChain, ...]
    indices: Mapping[str, ChainIndices]

    @property
    def base_depths(self) -> tuple[FrontierDepth, ...]:
        """Every chain's base depth, each once, in first appearance (the
        forest shapes' depths).

        Inputs: none. Output: tuple of FrontierDepth. Side effects: none.
        Exceptions: none.

        Example:
            >>> run_chains.base_depths
            (FrontierDepth(1),)
        """
        return tuple(dict.fromkeys(chain.base_depth for chain in self.chains))


def run_chains_of(dojos: Mapping[str, ResidentDojo[Any, Any]]) -> RunChains:
    """The chain table of dojos: each one's DojoChains.chain_for every
    game it reads and every split.

    Inputs: dojos (the planned ones, by name, in config order).
    Output: RunChains. Side effects: none. Exceptions: none.

    Example:
        >>> run_chains_of({"rarity.mtg": dojo}).indices["rarity.mtg"][GameId.MTG, Split.TRAIN]
        0
    """
    chains: list[StagedChain] = []
    positions: dict[int, int] = {}
    indices: dict[str, ChainIndices] = {}

    # Each dojo's chain per game and split; one table entry per chain object
    for name, dojo in dojos.items():
        dojo_chains = dojo.chains()
        entries: dict[tuple[GameId, Split], int] = {}
        for game in dojo_chains.train:
            for split in Split:
                chain = dojo_chains.chain_for(game, split)
                if id(chain) not in positions:
                    positions[id(chain)] = len(chains)
                    chains.append(chain)
                entries[game, split] = positions[id(chain)]
        indices[name] = MappingProxyType(entries)
    return RunChains(tuple(chains), MappingProxyType(indices))
