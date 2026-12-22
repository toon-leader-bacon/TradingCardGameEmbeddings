"""StagedChain: a chain of host mod forms split by stage; ChunkModSpec,
a config's mod entry, which places its built forms in a chain; and
built_staged_chain, the one way specs become a chain (README,
"Stages").

Every chain a run builds goes through built_staged_chain: config chains
(a dojo's augmentation, the shared suites) and code-built task chains
alike. Two chains combine with StagedChain.then, stage by stage, which
is how a dojo's TRAIN chains are composed (dojo_building.py). The
planner takes the chains' forms through planned_chains_of.
"""

from dataclasses import dataclass, replace
from typing import Protocol, Sequence

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    FrontierDepth,
    depth_value_of,
)
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.form_protocols import ChunkPointerMod
from src.utils.chunk_mods.vector_mods import VectorMod
from src.utils.step_planning.mod_stage import ModStage
from src.utils.step_planning.size_mods import SizeMod


@dataclass(frozen=True)
class StagedChain:
    """A chain split by stage; each field holds only its stage's forms,
    in chain order (the field types are the stage check).

    size_mods: stage 1 (ModStage.SIZE_CHANGING).
    pointer_mods: stage 2 (ModStage.POINTER).
    vector_mods: stage 3 (ModStage.VECTOR).
    base_depth: where a card's pointers start before any mod runs
        (FIELD_DEPTH: the top-level fields, v1; ROOT_DEPTH: the whole
        card). A dojo sets its own (DojoBuildContext.dojo_chains); the
        canonical readers use the model's canonical depth.
    """

    size_mods: tuple[SizeMod, ...] = ()
    pointer_mods: tuple[ChunkPointerMod, ...] = ()
    vector_mods: tuple[VectorMod, ...] = ()
    base_depth: FrontierDepth = FIELD_DEPTH

    @property
    def draws_randomly(self) -> bool:
        """True when any form draws randomly (a self-pair dojo refuses a
        variants chain that does not).

        Inputs: none. Output: bool. Side effects: none. Exceptions: none.
        """
        return (
            any(mod.draws_randomly for mod in self.size_mods)
            or any(mod.draws_randomly for mod in self.pointer_mods)
            or any(mod.draws_randomly for mod in self.vector_mods)
        )

    @property
    def first_stage(self) -> ModStage | None:
        """The lowest stage holding a mod, None for no mods.

        Inputs: none. Output: ModStage or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> StagedChain(pointer_mods=(drop,), vector_mods=(dim,)).first_stage
            <ModStage.POINTER: 2>
        """
        held = self._held_stages()
        return held[0] if held else None

    @property
    def last_stage(self) -> ModStage | None:
        """The highest stage holding a mod, None for no mods.

        Inputs: none. Output: ModStage or None. Side effects: none.
        Exceptions: none.

        Example:
            >>> StagedChain(pointer_mods=(drop,), vector_mods=(dim,)).last_stage
            <ModStage.VECTOR: 3>
        """
        held = self._held_stages()
        return held[-1] if held else None

    def certainly_masked_keys(self, game: GameId) -> frozenset[int]:
        """Registry ids whose subtree some stage-2 mod of this chain
        masks whole on every card of game (the union of its pointer mods'
        certainly_masked_keys): what an expansion run with it should leave
        closed.

        Inputs: game. Output: frozenset of registry ids.
        Side effects: none. Exceptions: none.

        Example:
            >>> masked_field_task.certainly_masked_keys(GameId.MTG)
            frozenset({7})
        """
        result: frozenset[int] = frozenset()
        for mod in self.pointer_mods:
            result |= mod.certainly_masked_keys(game)
        return result

    def then(self, other: "StagedChain") -> "StagedChain":
        """This chain composed with other, stage by stage: this chain's
        stage-1 mods then other's, likewise for stages 2 and 3, at their
        one base depth. A new value; neither chain changes.

        Inputs: other (at this chain's base depth).
        Output: StagedChain. Side effects: none.
        Exceptions: ValueError if the base depths differ.

        Example:
            >>> task = StagedChain(pointer_mods=(mask,))
            >>> task.then(StagedChain(size_mods=(borrow,))).size_mods
            (borrow,)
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

    def _held_stages(self) -> tuple[ModStage, ...]:
        """The stages holding at least one mod, in stage order.

        Private helper - consumers are first_stage and last_stage.
        Inputs: none. Output: tuple of ModStage. Side effects: none.
        Exceptions: none.
        """
        fields = (
            (ModStage.SIZE_CHANGING, self.size_mods),
            (ModStage.POINTER, self.pointer_mods),
            (ModStage.VECTOR, self.vector_mods),
        )
        return tuple(stage for stage, mods in fields if mods)


# The chain of no mods: the canonical cards
EMPTY_CHAIN = StagedChain()


class ChunkModSpec(Protocol):
    """Factory Method: a config's mod entry (what chunk_mod_parsing
    builds), parameters only until a run builds it."""

    def staged(self, context: ChunkModContext) -> StagedChain:
        """Its host forms built for one run, as a chain at FIELD_DEPTH,
        each in its stage's field (composition sets the depth).

        Inputs: context. Output: StagedChain.
        Side effects: none (host reads of the tables it needs).
        Exceptions: ValueError if it cannot fit the context.
        """
        ...


def built_staged_chain(
    specs: Sequence[ChunkModSpec], context: ChunkModContext, where: str
) -> StagedChain:
    """A config's or a dojo's specs built for one run and staged: the one
    way a run turns specs into a chain. Refuses a chain out of stage
    order (a mod after one of a later stage) rather than reordering it:
    the order a config lists is the order it means.

    Inputs: specs (one chain, in order), context, where (the chain's
        owner for errors, e.g. "dojo 'rarity.mtg'").
    Output: StagedChain (EMPTY_CHAIN for no specs).
    Side effects: none beyond each spec's host reads.
    Exceptions: ValueError prefixed "<where>: chunk mod <index>", for a
        spec that cannot be built or one out of stage order (naming its
        stage and the later stage before it).

    Example:
        >>> built_staged_chain(chains["jittered"], context, "suite").size_mods
        (BorrowChunks(...),)
    """
    result = EMPTY_CHAIN
    latest = ModStage.SIZE_CHANGING

    # Each spec's forms, in order; a lower stage after a higher one is refused
    for index, spec in enumerate(specs):
        try:
            built = spec.staged(context)
        except ValueError as error:
            raise ValueError(f"{where}: chunk mod {index}: {error}") from error
        first, last = built.first_stage, built.last_stage
        if first is None or last is None:
            continue
        if first < latest:
            raise ValueError(
                f"{where}: chunk mod {index} ({type(spec).__name__}, stage "
                f"{first.name}) follows a {latest.name} mod: list a chain's mods "
                "in stage order (SIZE_CHANGING, then POINTER, then VECTOR)"
            )
        latest = last
        result = result.then(built)
    return result
