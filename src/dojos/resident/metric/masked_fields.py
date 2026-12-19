"""MaskedFields: the card fields a metric's label is read from, masked on
every split so the encoder cannot copy the answer from the card.

Per game a fixed set of top-level keys (FixedKeys). The task chain gives
a card that lacks a key the key's masked chunk (AbsentKeysSpec, stage 1)
and masks each key's chunks (FixedKeysSpec + MaskEdit, stage 2), so
every card shows the same masked fields. The field chunker keeps a nested value as one chunk,
so a nested path masks its whole top-level field (Pokemon's
("attacks", i, "cost") masks attacks). Every key must be maskable in the
run: a renamed key or a whole-card run fails the chain's build, and the
dojo is refused with its name. A TRAIN chain is composed stage by stage
(chain_sources.py), so an augmentation's borrowing (stage 1) runs before
the mask (stage 2): a same-game borrowed chunk of a masked key is masked
too, as a second masked chunk on the card. A chunk borrowed from another
game keeps its text (the mask reads the segment game's masked chunks).
"""

from dataclasses import dataclass
from typing import Collection, Mapping

from src.schema.card_factory import FieldPath
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_edits import MaskEdit, SelectedEditSpec
from src.utils.chunk_inputs.chunk_mod_building import ChunkModSpec
from src.utils.chunk_inputs.chunk_selections import FixedKeysSpec
from src.utils.chunk_inputs.chunk_slot_mods import AbsentKeysSpec
from src.utils.chunk_inputs.fixed_keys import FixedKeys, top_level_keys


@dataclass(frozen=True)
class MaskedFields:
    """keys: the top-level keys masked per game."""

    keys: FixedKeys

    @classmethod
    def of_paths(cls, paths: Mapping[GameId, Collection[FieldPath]]) -> "MaskedFields":
        """Field paths (a translator's masked_paths(), a wrapper's extra
        keys as one-step paths) -> their top-level keys per game.

        Inputs: paths (game -> its paths). Output: MaskedFields.
        Side effects: none.
        Exceptions: ValueError for a game with no path, or as
            top_level_keys (a path starting with an index).

        Example:
            >>> MaskedFields.of_paths({GameId.POKEMON: [("attacks", 0, "cost")]})
        """
        return cls(FixedKeys.of({game: top_level_keys(p) for game, p in paths.items()}))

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
