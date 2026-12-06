"""Tests for TableStamp: canonical JSON, round trips and changed fields."""

import dataclasses
import json

import pytest

from src.data_refinement.snapshots.stamps import CardSnapshotStamp, DeckSnapshotStamp
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.dojos.tensor_tables.table_stamp import TableStamp
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec

_MTG_CARDS = CardSnapshotStamp("mtg-binder", 1)
_FAB_CARDS = CardSnapshotStamp("gundam-binder", 1)
_MTG_DECKS = DeckSnapshotStamp(_MTG_CARDS, "mtg-box", 1)
_MTG_OTHER_DECKS = DeckSnapshotStamp(_MTG_CARDS, "isotropic-box", 1)


def _stamp(**changes: object) -> TableStamp:
    stamp = TableStamp(
        source_version="metric-v1",
        card_snapshots={GameId.MTG: _MTG_CARDS, GameId.GUNDAM: _FAB_CARDS},
        deck_snapshots={
            DeckSourceId.main(GameId.MTG): _MTG_DECKS,
            DeckSourceId(GameId.MTG, "isotropic"): _MTG_OTHER_DECKS,
        },
        holdout=HoldoutSpec.no_holdout().to_json(),
        declaration="declaration-fingerprint",
        builder_version=1,
    )
    return dataclasses.replace(stamp, **changes)


class TestJson:
    def test_a_stamp_round_trips(self) -> None:
        stamp = _stamp()
        assert TableStamp.from_json(stamp.to_json()) == stamp

    def test_a_stamp_without_decks_round_trips(self) -> None:
        stamp = _stamp(deck_snapshots={})
        assert TableStamp.from_json(stamp.to_json()) == stamp

    def test_mapping_order_does_not_change_the_text(self) -> None:
        stamp = _stamp()
        reordered = _stamp(
            card_snapshots=dict(reversed(list(stamp.card_snapshots.items()))),
            deck_snapshots=dict(reversed(list(stamp.deck_snapshots.items()))),
        )
        assert reordered.to_json() == stamp.to_json()

    def test_deck_sources_are_listed_by_game_and_box(self) -> None:
        entries = json.loads(_stamp().to_json())["deck_snapshots"]
        assert [(entry["game"], entry["box"]) for entry in entries] == [
            ("mtg", "isotropic"),
            ("mtg", "main"),
        ]

    def test_text_that_is_not_json_is_a_value_error(self) -> None:
        with pytest.raises(ValueError):
            TableStamp.from_json("not json")

    @pytest.mark.parametrize("text", ["[]", json.dumps({"source_version": "x"})])
    def test_json_of_another_shape_is_a_type_error(self, text: str) -> None:
        with pytest.raises(TypeError):
            TableStamp.from_json(text)

    def test_a_malformed_deck_entry_names_its_field(self) -> None:
        payload = json.loads(_stamp().to_json())
        del payload["deck_snapshots"][0]["box"]
        with pytest.raises(TypeError, match="'box' is missing"):
            TableStamp.from_json(json.dumps(payload))

    def test_an_unknown_game_is_refused(self) -> None:
        payload = json.loads(_stamp().to_json())
        payload["card_snapshots"]["no_such_game"] = _MTG_CARDS.to_json_object()
        with pytest.raises(ValueError, match="no_such_game"):
            TableStamp.from_json(json.dumps(payload))

    def test_a_mistyped_builder_version_is_refused(self) -> None:
        payload = json.loads(_stamp().to_json())
        payload["builder_version"] = "1"
        with pytest.raises(TypeError, match="builder_version"):
            TableStamp.from_json(json.dumps(payload))


class TestChangedFields:
    def test_equal_stamps_change_nothing(self) -> None:
        assert _stamp().changed_fields(_stamp()) == ()

    def test_changed_fields_are_named_in_field_order(self) -> None:
        other = _stamp(
            builder_version=2,
            card_snapshots={GameId.MTG: CardSnapshotStamp("mtg-binder-2", 1)},
            holdout="{}",
        )
        assert _stamp().changed_fields(other) == (
            "card_snapshots",
            "holdout",
            "builder_version",
        )
