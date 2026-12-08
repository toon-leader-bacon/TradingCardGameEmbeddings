"""Tests for the Tensorizer end to end: metric files over two_games'
cards -> SplitTables, with the tier rule, policies and the report."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByDeck,
    ByRow,
    CardColumn,
    ClassLabel,
    DeckColumn,
    DropCard,
    DropExample,
    FloatLabel,
    InputColumn,
    Unmatched,
)
from src.dojos.tensor_tables.input_tables import CardInputTable, DeckInputTable
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.dojos.tensor_tables.label_encoding import label_encoding_of
from src.dojos.tensor_tables.split_tables import SplitTables
from src.dojos.tensor_tables.table_store import TableStore
from src.schema.game_id import GameId
from src.schema.splits import Split
from tests.dojos.tensor_tables.metric_fakes import (
    SENTINEL_ROW,
    STRANGER,
    TEST_ROWS,
    TRAIN_ROWS,
    VALIDATION_ROWS,
    MetricRun,
    deck_uuid,
)

CARD = InputColumn("card", CardColumn("nocab_uuid"), DropExample())


@pytest.fixture
def run(tmp_path: Path) -> MetricRun:
    return MetricRun(tmp_path)


def _card_average(run: MetricRun) -> MetricDeclaration:
    """Every MTG row labelled with its row number, plus a stranger, the
    sentinel and a null label."""
    uuids = [run.uuid(row) for row in range(13)] + [STRANGER, run.uuid(0)]
    labels = [float(row) for row in range(13)] + [99.0, None]
    path = run.metric(
        "card_average", pd.DataFrame({"nocab_uuid": uuids, "value": labels})
    )
    return MetricDeclaration(
        "card_average",
        MetricSourceSpec(path, GameId.MTG),
        (CARD,),
        FloatLabel("value"),
        ByCardTier(),
        anchor="card",
    )


class TestSingleCard:
    def test_each_split_holds_its_own_tiers_cards(self, run: MetricRun) -> None:
        tables = run.tensorizer.tables(_card_average(run))

        for split, rows in (
            (Split.TRAIN, TRAIN_ROWS),
            (Split.VALIDATION, VALIDATION_ROWS),
            (Split.TEST, TEST_ROWS),
        ):
            table = tables.splits[split]
            card = table.inputs["card"]
            assert isinstance(card, CardInputTable)
            assert sorted(card.card_rows.tolist()) == rows
            assert sorted(table.labels.values.tolist()) == [float(r) for r in rows]
            assert table.game_ranges == {GameId.MTG: (0, len(rows))}

    def test_the_report_counts_what_was_dropped(self, run: MetricRun) -> None:
        report = run.tensorizer.tables(_card_average(run)).report

        assert report.rows_read == 15
        assert report.label_dropped == 1
        # The stranger and the sentinel have no tier, so no split
        assert report.unsplit == 2
        assert report.examples == {Split.TRAIN: 4, Split.VALIDATION: 4, Split.TEST: 4}

    def test_statistics_are_trains(self, run: MetricRun) -> None:
        statistics = run.tensorizer.tables(_card_average(run)).statistics

        assert statistics.count == 4
        assert statistics.mean == pytest.approx(np.mean(TRAIN_ROWS))
        assert statistics.std == pytest.approx(np.std(TRAIN_ROWS))

    def test_a_class_label_folds_unmatched_values(self, run: MetricRun) -> None:
        frame = pd.DataFrame(
            {
                "nocab_uuid": [run.uuid(row) for row in TRAIN_ROWS],
                "rarity": ["c", "r", "x", "c"],
            }
        )
        declaration = MetricDeclaration(
            "rarity",
            MetricSourceSpec(run.metric("rarity", frame), GameId.MTG),
            (CARD,),
            ClassLabel("rarity", ("c", "r"), Unmatched.FOLD, "c"),
            ByCardTier(),
            anchor="card",
        )

        tables = run.tensorizer.tables(declaration)

        assert sorted(tables.splits[Split.TRAIN].labels.values.tolist()) == [0, 0, 0, 1]
        assert tables.statistics.class_weights == (3.0, 1.0)


def _deck_label(run: MetricRun, deck_input: InputColumn) -> MetricDeclaration:
    """Each fake deck (and a stranger) labelled with its index."""
    frame = pd.DataFrame(
        {
            "deck_uuid": [deck_uuid(deck) for deck in range(4)] + [STRANGER],
            "value": [0.0, 1.0, 2.0, 3.0, 4.0],
        }
    )
    return MetricDeclaration(
        "deck_label",
        MetricSourceSpec(run.metric("deck_label", frame, deck_box="main"), GameId.MTG),
        (deck_input,),
        FloatLabel("value"),
        ByDeck("deck"),
        anchor=None,
    )


class TestDecks:
    def test_decks_split_with_their_deck_and_keep_their_ids(
        self, run: MetricRun
    ) -> None:
        deck = InputColumn("deck", DeckColumn("deck_uuid"), DropCard(), min_cards=0)

        tables = run.tensorizer.tables(_deck_label(run, deck))

        def deck_ids(split: Split) -> list[int]:
            table = tables.splits[split].inputs["deck"]
            assert isinstance(table, DeckInputTable)
            return table.deck_ids.tolist()

        # DECK_SPLITS: decks 0 and 2 TRAIN, 1 VALIDATION, 3 TEST
        assert sorted(deck_ids(Split.TRAIN)) == [0, 2]
        assert deck_ids(Split.VALIDATION) == [1]
        assert deck_ids(Split.TEST) == [3]
        assert tables.report.unsplit == 1
        assert tables.deck_sources["deck"][GameId.MTG].box == "main"

    def test_hidden_entries_are_counted_and_drop_by_policy(
        self, run: MetricRun
    ) -> None:
        deck = InputColumn("deck", DeckColumn("deck_uuid"), DropExample(), min_cards=0)

        tables = run.tensorizer.tables(_deck_label(run, deck))
        counts = tables.report.inputs["deck"][Split.TRAIN]

        # Deck 0 shows 2 of its 6 entries on TRAIN: dropped; deck 2 is empty
        assert counts.hidden == 4
        assert counts.examples_dropped == 1
        table = tables.splits[Split.TRAIN].inputs["deck"]
        assert isinstance(table, DeckInputTable)
        assert table.deck_ids.tolist() == [2]

    def test_a_footer_without_a_box_is_refused(self, run: MetricRun) -> None:
        frame = pd.DataFrame({"deck_uuid": [deck_uuid(0)], "value": [1.0]})
        declaration = MetricDeclaration(
            "old",
            MetricSourceSpec(run.metric("old", frame), GameId.MTG),
            (InputColumn("deck", DeckColumn("deck_uuid"), DropCard()),),
            FloatLabel("value"),
            ByDeck("deck"),
            anchor=None,
        )
        with pytest.raises(ValueError, match="names no deck box"):
            run.tensorizer.tables(declaration)


class TestSources:
    def test_a_multi_game_file_sorts_by_game_and_counts_others(
        self, run: MetricRun
    ) -> None:
        frame = pd.DataFrame(
            {
                "game": ["gundam", "mtg", "pokemon", "mtg"],
                "nocab_uuid": [
                    run.uuid(0, GameId.GUNDAM),
                    run.uuid(TRAIN_ROWS[0]),
                    STRANGER,
                    run.uuid(TRAIN_ROWS[1]),
                ],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        )
        declaration = MetricDeclaration(
            "mixed",
            MetricSourceSpec(run.multi_game_metric("mixed", frame), None, "game"),
            (CARD,),
            FloatLabel("value"),
            ByRow(seed=1),
            anchor=None,
        )

        tables = run.tensorizer.tables(declaration)

        assert tables.report.other_games == 1
        # Every run game's row is kept, or dropped as hidden on its split
        total = sum(table.count for table in tables.splits.values())
        dropped = sum(
            counts.examples_dropped for counts in tables.report.inputs["card"].values()
        )
        assert total + dropped == 3
        for table in tables.splits.values():
            starts = [span[0] for span in table.game_ranges.values()]
            assert starts == sorted(starts)

        # Restricted to MTG, the statistics are refit
        mtg = tables.of_games(
            frozenset({GameId.MTG}), label_encoding_of(FloatLabel("v")).statistics
        )
        assert all(set(t.game_ranges) <= {GameId.MTG} for t in mtg.splits.values())
        assert mtg.statistics.count == mtg.splits[Split.TRAIN].count

    def test_a_binder_mismatch_is_refused(self, run: MetricRun, tmp_path: Path) -> None:
        declaration = _card_average(run)
        object.__setattr__(run.mtg.stamp, "card_binder_version", "other")
        with pytest.raises(ValueError, match="re-run the metric"):
            run.tensorizer.tables(declaration)

    def test_the_store_round_trips_the_tables(
        self, run: MetricRun, tmp_path: Path
    ) -> None:
        declaration = _card_average(run)
        store = TableStore(tmp_path / "store")

        def stored() -> SplitTables:
            return store.tables_for(
                "card_average",
                run.tensorizer.stamp_of(declaration),
                SplitTables,
                lambda: run.tensorizer.tables(declaration),
            )

        built = stored()
        loaded = stored()

        assert loaded is not built
        assert loaded.report == built.report
        assert loaded.statistics == built.statistics
        for split in Split:
            card = loaded.splits[split].inputs["card"]
            built_card = built.splits[split].inputs["card"]
            assert isinstance(card, CardInputTable) and isinstance(
                built_card, CardInputTable
            )
            assert (card.card_rows == built_card.card_rows).all()
            assert loaded.splits[split].game_ranges == built.splits[split].game_ranges

    def test_a_file_changed_after_its_stamp_is_refused(self, run: MetricRun) -> None:
        declaration = _card_average(run)
        run.tensorizer.stamp_of(declaration)
        frame = pd.DataFrame(
            {"nocab_uuid": [run.uuid(3)] * 3, "value": [1.0, 2.0, 3.0]}
        )
        run.metric("card_average", frame)

        with pytest.raises(ValueError, match="changed between"):
            run.tensorizer.tables(declaration)


def test_the_sentinel_row_is_never_a_subject(run: MetricRun) -> None:
    frame = pd.DataFrame({"nocab_uuid": [run.uuid(SENTINEL_ROW)], "value": [1.0]})
    declaration = MetricDeclaration(
        "sentinel",
        MetricSourceSpec(run.metric("sentinel", frame), GameId.MTG),
        (CARD,),
        FloatLabel("value"),
        ByCardTier(),
        anchor="card",
    )
    with pytest.raises(ValueError, match="no example survived"):
        run.tensorizer.tables(declaration)
