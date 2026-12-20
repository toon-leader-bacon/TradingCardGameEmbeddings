"""StagedChain: a chunk-mod chain split by stage, and staged_chain_of,
the one way a flat chain becomes one (chunk_inputs README, "Stages").

Every chain a run builds goes through staged_chain_of: config chains
(a dojo's augmentation, the shared suites) and code-built task chains
alike. Two chains combine with StagedChain.then, stage by stage, which
is how a dojo's TRAIN chains are composed (dojo_chains.py). Until the
step planner lands, every field holds today's device ChunkMods.
"""

from dataclasses import dataclass, replace
from typing import Sequence

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    FrontierDepth,
    depth_value_of,
)
from src.utils.chunk_inputs.card_assembler import ChunkMod
from src.utils.chunk_inputs.chunk_mod_building import (
    ChunkModContext,
    ChunkModSpec,
    chain_of,
)
from src.utils.chunk_inputs.mod_stage import ModStage


@dataclass(frozen=True)
class StagedChain:
    """A chain split by stage; each field holds only its stage's mods,
    in chain order.

    size_mods: stage 1 (ModStage.SIZE_CHANGING).
    pointer_mods: stage 2 (ModStage.POINTER).
    vector_mods: stage 3 (ModStage.VECTOR).
    base_depth: where a card's pointers start before any mod runs
        (FIELD_DEPTH: the top-level fields, v1; ROOT_DEPTH: the whole
        card). A dojo sets its own (DojoBuildContext.dojo_chains); the
        canonical readers use the model's canonical depth.
    """

    size_mods: tuple[ChunkMod, ...] = ()
    pointer_mods: tuple[ChunkMod, ...] = ()
    vector_mods: tuple[ChunkMod, ...] = ()
    base_depth: FrontierDepth = FIELD_DEPTH

    def __post_init__(self) -> None:
        """Refuse a mod in another stage's field.

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the field and the misplaced mod.
        """
        fields = (
            ("size_mods", self.size_mods, ModStage.SIZE_CHANGING),
            ("pointer_mods", self.pointer_mods, ModStage.POINTER),
            ("vector_mods", self.vector_mods, ModStage.VECTOR),
        )
        for name, mods, stage in fields:
            for mod in mods:
                if mod.stage is not stage:
                    raise ValueError(
                        f"{name} holds {type(mod).__name__}, a {mod.stage.name} "
                        f"mod; it takes {stage.name} mods only"
                    )

    @property
    def flat(self) -> tuple[ChunkMod, ...]:
        """Every mod in run order (stage 1, then 2, then 3): what
        CardAssembler.assemble applies.

        Inputs: none. Output: tuple of ChunkMod. Side effects: none.
        Exceptions: none.

        Example:
            >>> StagedChain((borrow,), (drop,), (dim,)).flat
            (borrow, drop, dim)
        """
        return self.size_mods + self.pointer_mods + self.vector_mods

    @property
    def added_slots(self) -> int:
        """The most chunks the chain can add to one card: the sum of its
        mods' added_slots (only stage-1 mods add any).

        Inputs: none. Output: int >= 0. Side effects: none.
        Exceptions: none.
        """
        return sum(mod.added_slots for mod in self.flat)

    @property
    def draws_randomly(self) -> bool:
        """True when any mod draws randomly (a self-pair dojo refuses a
        variants chain that does not).

        Inputs: none. Output: bool. Side effects: none. Exceptions: none.
        """
        return any(mod.draws_randomly for mod in self.flat)

    def then(self, other: "StagedChain") -> "StagedChain":
        """This chain composed with other, stage by stage: this chain's
        stage-1 mods then other's, likewise for stages 2 and 3, at their
        one base depth. A new value; neither chain changes.

        Inputs: other (at this chain's base depth).
        Output: StagedChain. Side effects: none.
        Exceptions: ValueError if the base depths differ.

        Example:
            >>> task = StagedChain(pointer_mods=(mask,))
            >>> task.then(StagedChain(size_mods=(borrow,))).flat
            (borrow, mask)
        """
        if other.base_depth != self.base_depth:
            raise ValueError(
                f"cannot compose a chain at base depth "
                f"{depth_value_of(self.base_depth)} with one at "
                f"{depth_value_of(other.base_depth)}"
            )
        return StagedChain(
            self.size_mods + other.size_mods,
            self.pointer_mods + other.pointer_mods,
            self.vector_mods + other.vector_mods,
            self.base_depth,
        )

    def at_depth(self, depth: FrontierDepth) -> "StagedChain":
        """This chain's mods at base depth depth. A new value.

        Inputs: depth. Output: StagedChain. Side effects: none.
        Exceptions: none.

        Example:
            >>> EMPTY_CHAIN.at_depth(ROOT_DEPTH).base_depth
            Levels(count=0)
        """
        return replace(self, base_depth=depth)


# The chain of no mods: the canonical cards
EMPTY_CHAIN = StagedChain()


def staged_chain_of(mods: Sequence[ChunkMod]) -> StagedChain:
    """A flat chain split by stage. Refuses a chain out of stage order
    (a mod after one of a later stage), rather than reordering it: the
    order a config lists is the order it means.

    Inputs: mods (one chain, in run order).
    Output: StagedChain (EMPTY_CHAIN for no mods).
    Side effects: none.
    Exceptions: ValueError naming the first out-of-order mod, its stage
        and the later stage before it.

    Example:
        >>> staged_chain_of((borrow, shuffle, dim)).pointer_mods
        (shuffle,)
        >>> staged_chain_of((dim, borrow))
        ValueError: chunk mod 1 (BorrowChunks, stage SIZE_CHANGING) follows a VECTOR mod ...
    """
    result: dict[ModStage, list[ChunkMod]] = {stage: [] for stage in ModStage}
    latest = ModStage.SIZE_CHANGING

    # Each mod into its stage's list; a lower stage after a higher one is refused
    for index, mod in enumerate(mods):
        if mod.stage < latest:
            raise ValueError(
                f"chunk mod {index} ({type(mod).__name__}, stage {mod.stage.name}) "
                f"follows a {latest.name} mod: list a chain's mods in stage order "
                "(SIZE_CHANGING, then POINTER, then VECTOR)"
            )
        latest = mod.stage
        result[mod.stage].append(mod)

    # The chain, one field per stage
    return StagedChain(
        tuple(result[ModStage.SIZE_CHANGING]),
        tuple(result[ModStage.POINTER]),
        tuple(result[ModStage.VECTOR]),
    )


def built_staged_chain(
    specs: Sequence[ChunkModSpec], context: ChunkModContext, where: str
) -> StagedChain:
    """A config's or a dojo's specs built for one run and staged: the one
    way a run turns specs into a chain, so every chain is in stage order.

    Inputs: specs (one chain, in order), context, where (the chain's
        owner for errors, e.g. "dojo 'rarity.mtg'").
    Output: StagedChain (EMPTY_CHAIN for no specs).
    Side effects: none (copies the tensors a mod needs to the device).
    Exceptions: ValueError prefixed "<where>: ", as chain_of (a spec that
        cannot be built) or staged_chain_of (out of stage order).

    Example:
        >>> built_staged_chain(chains["jittered"], context, "suite").size_mods
        (BorrowChunks(...),)
    """
    try:
        return staged_chain_of(chain_of(specs, context))
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
