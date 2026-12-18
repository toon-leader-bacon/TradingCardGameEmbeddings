"""Unit tests for the tensor tables' pieces: declarations, column and
label encoders, input tables, split pieces and card usability."""

from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pytest

from src.dojos.tensor_tables.card_row_index import UNKNOWN_ROW
from src.dojos.tensor_tables.card_usability import UsabilityContext, usable_examples
from src.dojos.tensor_tables.column_encoding import (
    EncodingContext,
    list_parts_of,
    uuid_bytes_of,
)
from src.dojos.tensor_tables.columns import (
    BucketedClassLabel,
    ByCardTier,
    ByGroupColumn,
    ByRow,
    CardColumn,
    CardListColumn,
    ByDeck,
    ClassLabel,
    DeckColumn,
    DistributionLabel,
    DropCard,
    DropExample,
    FloatLabel,
    InputColumn,
    MaskedVectorLabel,
    MultiHotLabel,
    PickIndexLabel,
    Placeholder,
    Unmatched,
)
from src.dojos.tensor_tables.card_tiers import tier_ranks
from src.dojos.tensor_tables.input_tables import (
    CardInputTable,
    CardListInputTable,
    ExampleLabels,
)
from src.dojos.tensor_tables.label_encoding import SKIP_INDEX, label_encoding_of
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.dojos.tensor_tables.split_assignment import hashed, tier_split_codes
from src.dojos.tensor_tables.split_tables import ExampleTable
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import NO_SPLIT, Split
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from tests.dojos.tensor_tables.metric_fakes import (
    TEST_ROWS,
    TRAIN_ROWS,
    MetricRun,
)

SOURCE = MetricSourceSpec(Path("metric.parquet"), GameId.MTG)
CARD = InputColumn("card", CardColumn("uuid"), DropExample())
OPTIONS = InputColumn("options", CardListColumn("pack"), DropCard())

# The context of labels that read no cards
NO_CONTEXT = cast(EncodingContext, None)


@pytest.fixture
def run(tmp_path: Path) -> MetricRun:
    return MetricRun(tmp_path)


def _context(run: MetricRun) -> EncodingContext:
    return EncodingContext(GameId.MTG, run.tensorizer._card_rows, None)


class TestDeclarations:
    def test_by_card_tier_needs_an_anchor(self) -> None:
        with pytest.raises(ValueError, match="needs an anchor"):
            MetricDeclaration("x", SOURCE, (CARD,), FloatLabel("v"), ByCardTier(), None)

    def test_an_anchor_never_splits_by_row(self) -> None:
        with pytest.raises(ValueError, match="never ByRow"):
            MetricDeclaration("x", SOURCE, (CARD,), FloatLabel("v"), ByRow(1), "card")

    def test_an_anchor_must_drop_its_example(self) -> None:
        held = InputColumn("card", CardColumn("uuid"), Placeholder())
        with pytest.raises(ValueError, match="DropExample"):
            MetricDeclaration(
                "x", SOURCE, (held,), FloatLabel("v"), ByCardTier(), "card"
            )

    def test_a_skippable_pick_cannot_split_by_tier(self) -> None:
        label = PickIndexLabel("pick", "options", can_skip=True)
        with pytest.raises(ValueError, match="skippable"):
            MetricDeclaration("x", SOURCE, (OPTIONS,), label, ByCardTier(), "options")

    def test_references_must_name_inputs_of_their_kind(self) -> None:
        label = PickIndexLabel("pick", "card")
        with pytest.raises(ValueError, match="not a CardListColumn"):
            MetricDeclaration("x", SOURCE, (CARD,), label, ByGroupColumn("g"), None)

    def test_a_pick_anchors_on_its_options(self) -> None:
        label = PickIndexLabel("pick", "options")
        with pytest.raises(ValueError, match="predicted card"):
            MetricDeclaration("x", SOURCE, (OPTIONS,), label, ByGroupColumn("g"), None)

    def test_an_excluded_card_is_the_anchor(self) -> None:
        deck = InputColumn("deck", DeckColumn("d", excluding="card"), DropCard())
        with pytest.raises(ValueError, match="predicted card"):
            MetricDeclaration(
                "x", SOURCE, (CARD, deck), FloatLabel("v"), ByDeck("deck"), None
            )

    def test_a_pick_needs_an_option(self) -> None:
        with pytest.raises(ValueError, match="min_options"):
            PickIndexLabel("pick", "options", min_options=0)

    def test_drop_card_needs_a_list(self) -> None:
        with pytest.raises(ValueError, match="single card"):
            InputColumn("card", CardColumn("uuid"), DropCard())

    def test_the_fingerprint_changes_with_the_declaration(self) -> None:
        first = MetricDeclaration(
            "x", SOURCE, (CARD,), FloatLabel("v"), ByCardTier(), "card"
        )
        second = MetricDeclaration(
            "x", SOURCE, (CARD,), FloatLabel("w"), ByCardTier(), "card"
        )
        assert first.fingerprint() != second.fingerprint()


class TestColumns:
    def test_uuid_strings_parse_in_any_case_and_bad_ones_are_zero(self) -> None:
        values = pa.array(
            ["00000000-0000-0000-0000-0000000000AB", "0" * 31 + "1", "zz", None]
        )
        result = uuid_bytes_of(values)
        assert result[:, -1].tolist() == [0xAB, 1, 0, 0]

    def test_uuid_bytes_read_fixed_and_variable_binary(self) -> None:
        fixed = pa.array([bytes(range(16)), None], type=pa.binary(16))
        loose = pa.array([bytes(range(16)), b"short"], type=pa.binary())
        assert uuid_bytes_of(fixed)[0].tolist() == list(range(16))
        assert uuid_bytes_of(loose)[1].tolist() == [0] * 16

    def test_list_parts_treat_a_null_list_as_empty(self) -> None:
        offsets, values = list_parts_of(pa.array([[1, 2], None, [3]]).slice(1))
        assert offsets.tolist() == [0, 0, 1]
        assert values.to_pylist() == [3]


def _batch(**columns: list) -> pa.RecordBatch:  # type: ignore[type-arg]
    return pa.RecordBatch.from_pydict(columns)


class TestLabels:
    def test_buckets_drop_values_below_the_first_edge(self) -> None:
        encoding = label_encoding_of(
            BucketedClassLabel("v", (0.0, 1.0), ("low", "high"))
        )
        encoded = encoding.encoded(_batch(v=[-1.0, 0.5, 3.0, None]), {}, NO_CONTEXT)
        assert encoded.source_rows.tolist() == [1, 2]
        assert encoded.labels.values.tolist() == [0, 1]

    def test_class_labels_drop_unmatched_values(self) -> None:
        encoding = label_encoding_of(ClassLabel("v", ("a", "b"), Unmatched.DROP))
        encoded = encoding.encoded(_batch(v=["b", "z", None]), {}, NO_CONTEXT)
        assert encoded.source_rows.tolist() == [0]

    def test_multi_hot_ignores_other_values(self) -> None:
        encoding = label_encoding_of(MultiHotLabel("v", ("a", "b")))
        encoded = encoding.encoded(_batch(v=[["b", "q"], None]), {}, NO_CONTEXT)
        assert encoded.labels.values.tolist() == [[0.0, 1.0], [0.0, 0.0]]

    def test_distributions_fold_and_renormalize(self) -> None:
        label = DistributionLabel("c", "p", ("a", "b"), Unmatched.FOLD, "a")
        batch = _batch(c=[["a", "x", "b"], ["x"], []], p=[[0.2, 0.2, 0.6], [0.0], []])
        encoded = label_encoding_of(label).encoded(batch, {}, NO_CONTEXT)
        assert encoded.source_rows.tolist() == [0]
        assert encoded.labels.values[0].tolist() == pytest.approx([0.4, 0.6])

    def test_masked_vectors_keep_buckets_with_enough_samples(self) -> None:
        label = MaskedVectorLabel(
            "v", "n", size=3, min_sample_count=5, buckets_column="b"
        )
        batch = _batch(
            b=[[0, 2, 7], [1]], n=[[5, 9, 9], [1]], v=[[0.5, 0.25, 1.0], [0.1]]
        )
        encoded = label_encoding_of(label).encoded(batch, {}, NO_CONTEXT)
        assert encoded.source_rows.tolist() == [0]
        assert encoded.labels.mask is not None
        assert encoded.labels.mask[0].tolist() == [True, False, True]
        assert encoded.labels.values[0].tolist() == [0.5, 0.0, 0.25]

    def test_dense_masked_vectors_bucket_by_list_position(self) -> None:
        label = MaskedVectorLabel("v", "n", size=2, min_sample_count=5)
        batch = _batch(
            n=[[5, 1, 9], [9, 6], [1]], v=[[0.5, 0.25, 1.0], [None, 0.75], [0.1]]
        )
        encoded = label_encoding_of(label).encoded(batch, {}, NO_CONTEXT)
        assert encoded.source_rows.tolist() == [0, 1]
        assert encoded.labels.mask is not None
        assert encoded.labels.mask.tolist() == [[True, False], [False, True]]
        assert encoded.labels.values.tolist() == [[0.5, 0.0], [0.0, 0.75]]

    def test_picks_index_the_options_and_fan_out(self, run: MetricRun) -> None:
        context = _context(run)
        packs = [[run.uuid(3), run.uuid(9)], [run.uuid(3)]]
        picks = [[run.uuid(9), run.uuid(3)], []]
        batch = _batch(pack=packs, pick=picks)
        options = {
            "options": CardListInputTable(
                np.array([3, 9, 3], dtype=np.int32), np.array([0, 2, 3]), None
            )
        }
        label = PickIndexLabel(
            "pick", "options", can_skip=True, many=True, min_options=1
        )

        encoded = label_encoding_of(label).encoded(batch, options, context)

        assert encoded.source_rows.tolist() == [0, 0, 1]
        assert encoded.labels.values.tolist() == [1, 0, SKIP_INDEX]
        assert encoded.candidates == 3


class TestUsability:
    def _context(self, run: MetricRun, split: Split) -> UsabilityContext:
        ranks = tier_ranks(run.mtg, HOLDOUT)
        return UsabilityContext.of(split, ranks, HOLDOUT, run.mtg.unknown_index, None)

    def test_drop_card_moves_the_pick_past_removed_options(
        self, run: MetricRun
    ) -> None:
        declaration = MetricDeclaration(
            "picks",
            SOURCE,
            (OPTIONS,),
            PickIndexLabel("pick", "options"),
            ByGroupColumn("draft"),
            "options",
        )
        # A TEST card first, then two TRAIN cards; the pick is the last
        pack = [TEST_ROWS[0], TRAIN_ROWS[0], TRAIN_ROWS[1]]
        options = CardListInputTable(
            np.array(pack, dtype=np.int32), np.array([0, 3]), None
        )

        usable = usable_examples(
            declaration,
            {"options": options},
            ExampleLabels(np.array([2]), None),
            self._context(run, Split.TRAIN),
        )

        kept = usable.inputs["options"]
        assert isinstance(kept, CardListInputTable)
        assert kept.card_rows.tolist() == TRAIN_ROWS[:2]
        assert usable.labels.values.tolist() == [1]

    def test_too_few_options_left_is_counted_on_the_options(
        self, run: MetricRun
    ) -> None:
        declaration = MetricDeclaration(
            "picks",
            SOURCE,
            (OPTIONS,),
            PickIndexLabel("pick", "options"),
            ByGroupColumn("draft"),
            "options",
        )
        # The pick is TRAIN; its one decoy is hidden on TRAIN
        pack = [TRAIN_ROWS[0], TEST_ROWS[0]]
        options = CardListInputTable(
            np.array(pack, dtype=np.int32), np.array([0, 2]), None
        )

        usable = usable_examples(
            declaration,
            {"options": options},
            ExampleLabels(np.array([0]), None),
            self._context(run, Split.TRAIN),
        )

        assert usable.example_count == 0
        assert usable.counts["options"].examples_dropped == 1
        assert usable.counts["options"].hidden == 1

    def test_an_off_tier_anchor_is_dropped_and_counted(self, run: MetricRun) -> None:
        declaration = MetricDeclaration(
            "picks",
            SOURCE,
            (OPTIONS,),
            PickIndexLabel("pick", "options"),
            ByGroupColumn("draft"),
            "options",
        )
        pack = [TRAIN_ROWS[0], TRAIN_ROWS[1]]
        options = CardListInputTable(
            np.array(pack, dtype=np.int32), np.array([0, 2]), None
        )

        usable = usable_examples(
            declaration,
            {"options": options},
            ExampleLabels(np.array([0]), None),
            self._context(run, Split.TEST),
        )

        assert usable.example_count == 0
        assert usable.counts["options"].off_tier == 1

    def test_placeholder_swaps_in_the_sentinel(self, run: MetricRun) -> None:
        context_cards = InputColumn("context", CardListColumn("c"), Placeholder())
        declaration = MetricDeclaration(
            "ctx", SOURCE, (CARD, context_cards), FloatLabel("v"), ByCardTier(), "card"
        )
        lists = CardListInputTable(
            np.array([TEST_ROWS[0], TRAIN_ROWS[1]], dtype=np.int32),
            np.array([0, 2]),
            None,
        )

        usable = usable_examples(
            declaration,
            {
                "card": CardInputTable(np.array([TRAIN_ROWS[0]], dtype=np.int32)),
                "context": lists,
            },
            ExampleLabels(np.array([1.0], dtype=np.float32), None),
            self._context(run, Split.TRAIN),
        )

        kept = usable.inputs["context"]
        assert isinstance(kept, CardListInputTable)
        assert kept.card_rows.tolist() == [run.mtg.unknown_index, TRAIN_ROWS[1]]
        assert usable.counts["context"].hidden == 1


class TestTables:
    def test_gathering_repacks_lists_and_game_ranges(self) -> None:
        lists = CardListInputTable(
            np.array([1, 2, 3, 4], dtype=np.int32), np.array([0, 2, 2, 4]), None
        )
        table = ExampleTable(
            {"cards": lists},
            ExampleLabels(np.array([0.0, 1.0, 2.0]), None),
            {GameId.GUNDAM: (0, 1), GameId.MTG: (1, 3)},
        )

        gathered = table.gathered(np.array([2, 0]))

        cards = gathered.inputs["cards"]
        assert isinstance(cards, CardListInputTable)
        assert cards.card_rows.tolist() == [1, 2, 3, 4]
        assert cards.offsets.tolist() == [0, 2, 4]
        assert gathered.game_ranges == {GameId.GUNDAM: (0, 1), GameId.MTG: (1, 2)}

    def test_gathering_refuses_repeats(self) -> None:
        table = ExampleTable({}, ExampleLabels(np.zeros(2), None), {GameId.MTG: (0, 2)})
        with pytest.raises(ValueError, match="distinct"):
            table.gathered(np.array([1, 1]))


class TestSplitPieces:
    def test_tier_codes_follow_own_tier(self) -> None:
        codes = tier_split_codes(np.array([0, 1, 2, 3], dtype=np.uint8))
        assert codes.tolist() == [0, 1, 2, NO_SPLIT]

    def test_hashes_depend_on_the_seed(self) -> None:
        assert (hashed(np.arange(4), 0) != hashed(np.arange(4), 1)).all()
        assert (
            hashed(pa.array(["a", None]), 3) == hashed(pa.array(["a", None]), 3)
        ).all()

    def test_hashed_rows_carve_by_the_deck_ratios(self) -> None:
        holdout = HoldoutSpec(0, (1, 0, 0), frozenset({GameId.GWENT}), (8, 1, 1))
        codes = holdout.split_codes_of(hashed(np.arange(20000), 5), GameId.MTG)
        shares = np.bincount(codes, minlength=3) / len(codes)
        assert shares == pytest.approx([0.8, 0.1, 0.1], abs=0.02)
        held_out = holdout.split_codes_of(hashed(np.arange(3), 5), GameId.GWENT)
        assert held_out.tolist() == [2, 2, 2]


def test_unknown_cards_stay_unknown(run: MetricRun) -> None:
    rows = run.tensorizer._card_rows.rows_of(
        GameId.MTG, uuid_bytes_of(pa.array([run.uuid(run.mtg.unknown_index)]))
    )
    assert rows.tolist() == [UNKNOWN_ROW]
