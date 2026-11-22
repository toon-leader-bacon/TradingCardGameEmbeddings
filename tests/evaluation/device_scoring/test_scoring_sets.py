import dataclasses

import pytest
import torch

from src.evaluation.device_scoring.scoring_sets import (
    GameScoringSet,
    LabelColumn,
    ScoringDecks,
    ScoringRows,
)
from src.schema.game_id import GameId
from tests.evaluation.device_scoring.scoring_fixtures import (
    key,
    label_column,
    mask,
    scoring_decks,
    scoring_rows,
    scoring_set,
)


class TestRowSpaceKey:
    def test_equal_keys_pass(self) -> None:
        key(5).require_same(key(5), "X")

    @pytest.mark.parametrize("change", [{"game": GameId.LORCANA}, {"row_count": 6}])
    def test_a_different_field_is_named(self, change: dict) -> None:
        other = dataclasses.replace(key(5), **change)
        field_name = next(iter(change))
        with pytest.raises(ValueError, match=field_name):
            key(5).require_same(other, "mtg's X")

    def test_an_empty_row_space_is_refused(self) -> None:
        with pytest.raises(ValueError):
            key(0)


class TestScoringRows:
    def test_masks_of_another_length_are_refused(self) -> None:
        with pytest.raises(ValueError, match="played"):
            ScoringRows(key(4), mask(4), mask(4), mask(5))

    def test_non_bool_masks_are_refused(self) -> None:
        with pytest.raises(ValueError, match="train_tier"):
            ScoringRows(key(4), mask(4), torch.ones(4), mask(4))

    def test_moved_to_keeps_the_key(self) -> None:
        rows = scoring_rows(4).moved_to(torch.device("cpu"))
        assert rows.key == key(4) and rows.row_count == 4


class TestScoringDecks:
    def test_a_valid_csr_holds_its_decks(self) -> None:
        assert scoring_decks([[1, 2], [3, 4, 5]]).deck_count == 2

    def test_a_one_card_deck_is_refused(self) -> None:
        with pytest.raises(ValueError, match="2"):
            scoring_decks([[1, 2], [3]])

    def test_no_decks_are_refused(self) -> None:
        with pytest.raises(ValueError):
            ScoringDecks(
                torch.zeros(1, dtype=torch.int64), torch.zeros(0, dtype=torch.int64), ()
            )

    def test_offsets_and_members_must_agree(self) -> None:
        decks = scoring_decks([[1, 2], [3, 4]])
        with pytest.raises(ValueError):
            ScoringDecks(decks.offsets, decks.members[:3], decks.deck_uuids)

    def test_one_uuid_per_deck(self) -> None:
        decks = scoring_decks([[1, 2], [3, 4]])
        with pytest.raises(ValueError):
            ScoringDecks(decks.offsets, decks.members, decks.deck_uuids[:1])


class TestLabelColumn:
    def test_codes_outside_the_names_are_refused(self) -> None:
        with pytest.raises(ValueError):
            LabelColumn("class", torch.tensor([0, 2]), ("a", "b"))

    def test_minus_one_means_no_label(self) -> None:
        LabelColumn("class", torch.tensor([-1, 1]), ("a", "b"))

    def test_an_empty_grouping_is_refused(self) -> None:
        with pytest.raises(ValueError):
            LabelColumn("", torch.tensor([0]), ("a",))


class TestGameScoringSet:
    def test_a_deck_member_outside_the_rows_is_refused(self) -> None:
        with pytest.raises(ValueError, match="row"):
            scoring_set(4, decks=[[1, 5]])

    def test_labels_of_another_length_are_refused(self) -> None:
        with pytest.raises(ValueError):
            scoring_set(4, labels=(label_column([0, 1, 0]),))

    def test_two_columns_of_one_grouping_are_refused(self) -> None:
        column = label_column([0, 1, 0, 1])
        with pytest.raises(ValueError, match="class"):
            scoring_set(4, labels=(column, column))

    def test_population_of_another_length_is_refused(self) -> None:
        with pytest.raises(ValueError, match="population"):
            GameScoringSet(scoring_rows(4), None, (), mask(5))

    def test_index_lists_are_derived_from_the_masks(self) -> None:
        codes = [0, -1, 1, 0, 1]
        scoring = scoring_set(5, labels=(label_column(codes),), population=[0, 1, 2, 4])
        assert scoring.population_rows.tolist() == [0, 1, 2, 4]
        assert scoring.labelled_rows[0].tolist() == [0, 2, 4]

    def test_padded_decks_are_derived(self) -> None:
        decks = scoring_decks([[1, 2], [3, 4, 5]])
        assert decks.padded.tolist() == [[1, 2, -1], [3, 4, 5]]
        assert decks.member_decks.tolist() == [0, 0, 1, 1, 1]
        assert decks.member_count == 5

    def test_moved_to_copies_every_part(self) -> None:
        moved = scoring_set(4, decks=[[1, 2]], labels=(label_column([0, 1, 0, 1]),))
        moved = moved.moved_to(torch.device("cpu"))
        assert moved.decks is not None and moved.game == GameId.MTG
