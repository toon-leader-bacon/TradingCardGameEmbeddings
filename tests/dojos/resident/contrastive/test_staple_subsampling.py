"""Tests for staple subsampling on the resident deck source: the shared
host draws (host_draws), StapleFrequencies (counts, keep weights, the
stored file), the keep-weighted DeckPositives draw and the spec knob."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.dojos.resident.contrastive import contrastive_specs
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    DeckPositivesSpec,
)
from src.dojos.resident.contrastive.deck_positives import DeckPositives
from src.dojos.resident.contrastive.host_draws import (
    padded_spans,
    weighted_distinct_columns,
)
from src.dojos.resident.contrastive.host_spans import (
    entry_capped_blocks,
    span_positions,
)
from src.dojos.resident.contrastive.staple_frequencies import (
    StapleFrequencies,
    staple_frequencies_of,
    staple_stamp_of,
)
from src.dojos.tensor_tables.deck_source import DeckSourceId
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from tests.dojos.resident.contrastive.contrastive_fakes import build_context
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from tests.encoder_model.chunked.chunk_fakes import CPU

MTG = DeckSourceId.main(GameId.MTG)


def _block_rows(source: DeckPositives, count: int, seed: int) -> np.ndarray:
    """count host block rows of the one VALIDATION deck."""
    ids = np.zeros(count, dtype=np.int64)
    host = source.host_positives()
    return host.block_of(Split.VALIDATION, ids, np.random.default_rng(seed)).rows


class TestPaddedSpans:
    def test_pads_with_the_start_and_marks_real_slots(self) -> None:
        positions, real = padded_spans(np.array([0, 5]), np.array([2, 3]), 3)
        assert positions.tolist() == [[0, 1, 0], [5, 6, 7]]
        assert real.tolist() == [[True, True, False], [True, True, True]]

    def test_zero_width_is_empty(self) -> None:
        positions, real = padded_spans(np.array([4]), np.array([0]), 0)
        assert positions.shape == (1, 0) and real.shape == (1, 0)


class TestWeightedDistinctColumns:
    def test_columns_are_distinct_and_real(self) -> None:
        real = np.array([[True, True, True, False]] * 500)
        generator = np.random.default_rng(0)
        chosen = weighted_distinct_columns(np.ones((500, 4)), real, 2, generator)
        for first, second in chosen.tolist():
            assert first != second
            assert {first, second} <= {0, 1, 2}

    def test_heavier_columns_are_drawn_more_often(self) -> None:
        weights = np.tile(np.array([[1.0, 0.1, 1.0]]), (4000, 1))
        real = np.ones((4000, 3), dtype=bool)
        generator = np.random.default_rng(1)
        counts = Counter(
            weighted_distinct_columns(weights, real, 1, generator).flatten().tolist()
        )
        # First pick: 1 / 2.1 each for the heavy columns, 0.1 / 2.1 for the light
        assert counts[1] / 4000 == pytest.approx(0.1 / 2.1, abs=0.02)

    def test_k_equal_to_the_real_count_takes_them_all(self) -> None:
        real = np.array([[True, False, True]])
        generator = np.random.default_rng(2)
        chosen = weighted_distinct_columns(np.ones((1, 3)), real, 2, generator)
        assert sorted(chosen.flatten().tolist()) == [0, 2]


@pytest.fixture
def frequencies(tmp_path: Path) -> StapleFrequencies:
    context = build_context(tmp_path)
    table = context.deck_tables.table_of(MTG)
    return staple_frequencies_of(table, context.card_snapshots[GameId.MTG])


class TestStapleFrequencies:
    def test_counts_the_train_decks_holding_each_card(
        self, frequencies: StapleFrequencies
    ) -> None:
        # TRAIN decks: [3, 9, 10, 11], [2, 3, 9], [5, 10]; row 5 is Unknown
        assert frequencies.deck_count == 3
        expected = np.zeros_like(frequencies.shares)
        expected[[3, 9, 10]] = 2 / 3
        expected[[2, 11]] = 1 / 3
        np.testing.assert_allclose(frequencies.shares, expected, rtol=1e-6)

    def test_keep_weights_thin_only_cards_above_the_threshold(
        self, frequencies: StapleFrequencies
    ) -> None:
        weights = frequencies.keep_weights(1 / 3)
        assert weights.dtype == np.float32
        assert weights[3] == pytest.approx(np.sqrt(0.5))
        assert weights[2] == 1.0 and weights[0] == 1.0

    @pytest.mark.parametrize("threshold", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_bad_threshold_is_refused(
        self, frequencies: StapleFrequencies, threshold: float
    ) -> None:
        with pytest.raises(ValueError, match="threshold"):
            frequencies.keep_weights(threshold)

    def test_saves_and_loads(
        self, frequencies: StapleFrequencies, tmp_path: Path
    ) -> None:
        path = tmp_path / "table"
        frequencies.save(path)
        loaded = StapleFrequencies.load(path)
        np.testing.assert_array_equal(loaded.shares, frequencies.shares)
        assert loaded.deck_count == 3
        assert not loaded.shares.flags.writeable

    def test_a_file_of_another_layout_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "table"
        with path.open("wb") as file:
            np.savez(file, other=np.zeros(2))
        with pytest.raises(ValueError, match="staple frequencies"):
            StapleFrequencies.load(path)

    def test_the_stamp_names_the_deck_snapshot_and_holdout(
        self, tmp_path: Path
    ) -> None:
        table = build_context(tmp_path).deck_tables.table_of(MTG)
        stamp = staple_stamp_of(table, HOLDOUT)
        assert stamp.deck_snapshots == {MTG: table.stamp}
        assert stamp.holdout == HOLDOUT.to_json()


class TestKeepWeightedDeckPositives:
    def _source(self, tmp_path: Path, keep: np.ndarray) -> DeckPositives:
        context = build_context(tmp_path)
        table = context.deck_tables.table_of(MTG)
        count = context.card_snapshots[GameId.MTG].card_count
        return DeckPositives(table, count, 2, CPU, keep_weights=keep)

    def test_a_thinned_card_is_drawn_less_often(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG].card_count
        keep = np.ones(cards, dtype=np.float32)
        keep[3] = 0.05
        source = self._source(tmp_path / "thinned", keep)
        uniform = self._source(tmp_path / "uniform", np.ones(cards, dtype=np.float32))

        # The one VALIDATION deck shows all five of its cards: uniformly,
        # a pair holds card 3 with chance 2/5
        def share_of_three(positives: DeckPositives) -> float:
            rows = _block_rows(positives, 2000, seed=4)
            return float((rows == 3).any(axis=1).mean())

        assert share_of_three(uniform) == pytest.approx(0.4, abs=0.04)
        assert share_of_three(source) < 0.1

    def test_draws_stay_distinct_entries_of_one_deck(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG].card_count
        source = self._source(tmp_path, np.full(cards, 0.5, dtype=np.float32))
        rows = _block_rows(source, 300, seed=5)
        assert set(rows.flatten().tolist()) == {2, 3, 7, 8, 12}
        assert (rows[:, 0] != rows[:, 1]).all()

    def test_weights_of_another_shape_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="keep_weights"):
            self._source(tmp_path, np.ones(2, dtype=np.float32))

    def test_weights_outside_zero_to_one_are_refused(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG].card_count
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            self._source(tmp_path, np.zeros(cards, dtype=np.float32))


class TestDeckPositivesSpec:
    def test_a_threshold_stores_the_frequencies_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = build_context(tmp_path)
        counted: list[int] = []
        real = contrastive_specs.staple_frequencies_of

        def counting(*args: Any) -> StapleFrequencies:
            counted.append(1)
            return real(*args)

        monkeypatch.setattr(contrastive_specs, "staple_frequencies_of", counting)
        DeckPositivesSpec(staple_threshold=0.1).source_of(GameId.MTG, 2, context)
        DeckPositivesSpec(staple_threshold=0.5).source_of(GameId.MTG, 2, context)
        entries = [p.name for p in (tmp_path / "tables").iterdir()]
        assert [name for name in entries if name.startswith("staples.")] == [
            "staples.mtg.main"
        ]
        assert counted == [1]

    def test_a_bad_threshold_is_refused(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            DeckPositivesSpec(staple_threshold=0.0)


class TestParsing:
    def _parsed(self, extra: dict[str, object]) -> ContrastiveDojoSpec:
        entry = {"name": "decks.mtg", "kind": "decks.single_card", "game": "mtg"}
        section = ConfigSection({**entry, **extra}, "dojos.0")
        (spec,) = parse_dojo_specs([section], RESIDENT_DOJO_KINDS)
        assert isinstance(spec, ContrastiveDojoSpec)
        return spec

    def test_the_threshold_is_optional(self) -> None:
        assert self._parsed({}).positives == DeckPositivesSpec()
        assert self._parsed({"staple_threshold": 0.01}).positives == DeckPositivesSpec(
            0.01
        )

    def test_a_bad_threshold_names_the_entry(self) -> None:
        with pytest.raises(ValueError, match="dojos.0"):
            self._parsed({"staple_threshold": -1.0})


class TestHostSpans:
    def test_span_positions_concatenate_the_spans(self) -> None:
        positions = span_positions(np.array([0, 5, 9]), np.array([2, 3, 0]))
        assert positions.tolist() == [0, 1, 5, 6, 7]

    def test_blocks_cover_every_span_in_order(self) -> None:
        lengths = np.array([2, 2, 2, 7, 1])
        blocks = list(entry_capped_blocks(lengths, 4))
        assert blocks[0].start == 0 and blocks[-1].stop == 5
        assert all(a.stop == b.start for a, b in zip(blocks, blocks[1:]))

    def test_no_spans_give_no_blocks(self) -> None:
        assert list(entry_capped_blocks(np.array([], dtype=np.int64))) == []
