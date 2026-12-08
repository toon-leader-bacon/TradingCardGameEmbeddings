"""TableStamp: everything a stored tensor table was built from.

The TableStore (table_store.py) keeps a table only while its stamp
equals the run's; any difference rebuilds. Metric tables
(src/dojos/resident/metric/) and contrastive dojos' own tables (teacher
neighbours, staple frequencies) share it, so it has its own module.
"""

import dataclasses
import json
from dataclasses import dataclass
from typing import Mapping

from src.data_refinement.snapshots.stamps import CardSnapshotStamp, DeckSnapshotStamp
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.json_checks import (
    require_field,
    require_int,
    require_object,
    require_object_list,
    require_str,
)
from src.schema.json_types import JsonObject


@dataclass(frozen=True)
class TableStamp:
    """What one stored table depends on.

    source_version: the version of what the table reads beyond the
        snapshots (a metric source's embedded versions plus the file's
        size and modification time; a teacher output's stamp tag).
    card_snapshots: the stamp of every card snapshot its rows index.
    deck_snapshots: the stamp of every deck snapshot its deck ids index
        (empty when it reads no decks).
    holdout: HoldoutSpec.to_json() of the run.
    declaration: the fingerprint of what was asked for
        (MetricDeclaration.fingerprint, or a contrastive table's spec).
    builder_version: the version of the code that built the table;
        bumped when the table's layout or meaning changes.

    Equality compares the mappings' contents, so a stamp read back from
    JSON (plain dicts) equals one built from any Mapping. Not hashable
    (its fields are mappings).
    The snapshot stamps' own fields are serialized by the stamps
    (to_json_object); this module only lays them out.
    """

    source_version: str
    card_snapshots: Mapping[GameId, CardSnapshotStamp]
    deck_snapshots: Mapping[DeckSourceId, DeckSnapshotStamp]
    holdout: str
    declaration: str
    builder_version: int

    def to_json(self) -> str:
        """This stamp as canonical JSON: keys sorted, games and deck
        sources in sorted order, so equal stamps write identical text.

        Inputs: none.
        Output: str, a JSON object with one key per field; card_snapshots
            keyed by GameId value, deck_snapshots a list of {"game", "box",
            "stamp"} objects sorted by (game, box).
        Side effects: none. Exceptions: none.

        Example:
            >>> TableStamp.from_json(stamp.to_json()) == stamp
            True
        """
        result: JsonObject = {}

        # Plain fields
        result["source_version"] = self.source_version
        result["holdout"] = self.holdout
        result["declaration"] = self.declaration
        result["builder_version"] = self.builder_version

        # Card snapshot stamps, by game value
        result["card_snapshots"] = {
            game.value: stamp.to_json_object()
            for game, stamp in self.card_snapshots.items()
        }

        # Deck snapshot stamps, sorted by (game, box)
        sources = sorted(
            self.deck_snapshots, key=lambda source: (source.game.value, source.box)
        )
        result["deck_snapshots"] = [
            _deck_entry_json(source, self.deck_snapshots[source]) for source in sources
        ]
        return json.dumps(result, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "TableStamp":
        """Parse text written by to_json (the parse boundary for a stored
        stamp).

        Inputs: text (str).
        Output: TableStamp equal to the one that wrote it.
        Side effects: none.
        Exceptions: ValueError for text that is not JSON or names an
            unknown GameId; TypeError for JSON of another shape (a missing
            or mistyped field, named in the message).

        Example:
            >>> TableStamp.from_json(stamp.to_json()).holdout == stamp.holdout
            True
        """
        # Parse the JSON object (json.JSONDecodeError is a ValueError)
        fields = require_object(json.loads(text))

        # Card snapshot stamps, by game
        card_stamps = require_field(fields, "card_snapshots", require_object)
        card_snapshots = {
            GameId(game): CardSnapshotStamp.from_json_object(stamp)
            for game, stamp in card_stamps.items()
        }

        # Deck snapshot stamps, by source
        entries = require_field(fields, "deck_snapshots", require_object_list)
        deck_snapshots = dict(_deck_entry_of(entry) for entry in entries)

        return cls(
            source_version=require_field(fields, "source_version", require_str),
            card_snapshots=card_snapshots,
            deck_snapshots=deck_snapshots,
            holdout=require_field(fields, "holdout", require_str),
            declaration=require_field(fields, "declaration", require_str),
            builder_version=require_field(fields, "builder_version", require_int),
        )

    def changed_fields(self, other: "TableStamp") -> tuple[str, ...]:
        """The names of the fields where other differs from this stamp, in
        field order: what a rebuild's log line names.

        Inputs: other.
        Output: tuple of field names (empty when the stamps are equal).
        Side effects: none. Exceptions: none.

        Example:
            >>> stamp.changed_fields(dataclasses.replace(stamp, builder_version=2))
            ('builder_version',)
        """
        return tuple(
            field.name
            for field in dataclasses.fields(self)
            if getattr(self, field.name) != getattr(other, field.name)
        )


def _deck_entry_json(source: DeckSourceId, stamp: DeckSnapshotStamp) -> JsonObject:
    """One deck_snapshots entry as {"game", "box", "stamp"}.

    Private helper - single consumer is to_json.
    Inputs: source, stamp. Output: dict. Side effects: none.
    Exceptions: none.
    """
    return {
        "game": source.game.value,
        "box": source.box,
        "stamp": stamp.to_json_object(),
    }


def _deck_entry_of(fields: JsonObject) -> tuple[DeckSourceId, DeckSnapshotStamp]:
    """Parse one deck_snapshots entry.

    Private helper - single consumer is from_json.
    Inputs: fields (one entry's JSON object).
    Output: (DeckSourceId, DeckSnapshotStamp).
    Side effects: none.
    Exceptions: TypeError for an entry of another shape; ValueError for
        an unknown GameId.
    """
    game = GameId(require_field(fields, "game", require_str))
    source = DeckSourceId(game, require_field(fields, "box", require_str))
    stamp = DeckSnapshotStamp.from_json_object(
        require_field(fields, "stamp", require_object)
    )
    return source, stamp
