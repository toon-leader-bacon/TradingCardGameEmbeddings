"""MaskedFields: the card fields a metric's label is read from, masked on
every split so the encoder cannot copy the answer from the card.

Per game a fixed set of fields (FixedKeys, each a key lineage). The task
chain gives a card that lacks a field the field's masked chunk
(AbsentKeysSpec, stage 1) and masks each field's chunks (FixedKeysSpec +
MaskEdit, stage 2), so every card shows the same masked fields, whether
or not a TRAIN chain's ExpandFields opens the field's ancestors. A nested
path masks its own wildcard key's subtree (Pokemon's ("attacks", i,
"cost") masks `attacks[*].cost`, every attack's cost as one masked
chunk) wherever a card is expanded that far, and its nearest held
ancestor whole where it is not. A field run keeps a nested value as one
chunk, so there it masks the whole top-level field (attacks). Every
field must be maskable in the run: a renamed top-level key or a
whole-card run fails the chain's build, and the dojo is refused with its
name. A TRAIN chain is composed stage by stage
(dojo_chains.py), so an augmentation's borrowing (stage 1) runs before
the mask (stage 2): a same-game borrowed chunk of a masked key is masked
too, as a second masked chunk on the card. A chunk borrowed from another
game keeps its text (the mask reads the segment game's masked chunks).
"""

from dataclasses import dataclass
from typing import Collection, Mapping

from src.schema.card_factory import FieldPath
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_edits import MaskEdit, SelectedEditSpec
from src.utils.chunk_mods.staged_chain import ChunkModSpec
from src.utils.chunk_mods.chunk_selections import FixedKeysSpec
from src.utils.chunk_mods.chunk_slot_mods import AbsentKeysSpec
from src.utils.chunk_mods.fixed_keys import FixedKeys


@dataclass(frozen=True)
class MaskedFields:
    """keys: the fields masked per game."""

    keys: FixedKeys

    @classmethod
    def of_paths(cls, paths: Mapping[GameId, Collection[FieldPath]]) -> "MaskedFields":
        """Field paths (a translator's masked_paths(), a wrapper's extra
        keys as one-step paths) -> their fields per game (FixedKeys.of_paths).

        Inputs: paths (game -> its paths). Output: MaskedFields.
        Side effects: none.
        Exceptions: ValueError for a game with no path, or as
            wildcard_lineage_of (a path starting with an index).

        Example:
            >>> MaskedFields.of_paths({GameId.POKEMON: [("attacks", 0, "cost")]})
        """
        return cls(FixedKeys.of_paths(paths))

    def task_specs(self) -> tuple[ChunkModSpec, ...]:
        """The task chain: fill each key a card lacks with its masked chunk
        (stage 1), then mask the keys' chunks (stage 2). The fill writes
        each key's masked chunk, which the mask maps to itself, and draws
        nothing, so the output and random stream match the old order.

        Inputs: none. Output: two specs. Side effects: none.
        Exceptions: none.

        Example:
            >>> len(MaskedFields(FixedKeys.of({GameId.MTG: ["rarity"]})).task_specs())
            2
        """
        return (
            AbsentKeysSpec(self.keys),
            SelectedEditSpec(FixedKeysSpec(self.keys), MaskEdit()),
        )

    def require_covers(self, games: frozenset[GameId], dojo: str) -> None:
        """Raise unless every game has masked keys (an unmasked game would
        show its label).

        Inputs: games (the dojo's), dojo (its name, for errors).
        Output: none. Side effects: none.
        Exceptions: ValueError naming the dojo and the uncovered games.

        Example:
            >>> MaskedFields(FixedKeys.of({GameId.MTG: ["rarity"]})).require_covers(
            ...     frozenset({GameId.GUNDAM}), "rarity")
            Traceback (most recent call last):
            ValueError: dojo 'rarity' masks no field of ['gundam']
        """
        uncovered = games - self.keys.games
        if uncovered:
            raise ValueError(
                f"dojo {dojo!r} masks no field of "
                f"{sorted(game.value for game in uncovered)}"
            )
