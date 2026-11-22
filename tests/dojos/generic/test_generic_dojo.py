import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Sequence
from uuid import UUID, uuid4

import pandas as pd
import pytest
import torch

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_binder.card_lookup import CardLookup
from src.data_refinement.deck_box.deck_box import DeckBox
from src.data_refinement.metrics.version_metadata import (
    MetricVersionMetadata,
    write_dataframe_with_version_metadata,
)
from src.dojos.batch import Batch
from src.dojos.dojo import BatchBudget, Dojo
from src.dojos.file_managers.file_manager_parquet import FileManagerParquet
from src.dojos.generic.dojo_config import DojoConfig
import src.dojos.generic.generic_dojo as generic_dojo_module
from src.dojos.generic.generic_dojo import GenericDojo
from src.dojos.generic.single_card_regression.decoder_head import (
    SingleCardRegressionDecoderHead,
)
from src.dojos.generic.single_card_regression.dojo import SingleCardRegressionDojo
from src.dojos.loss.label_stats import LabelStats
from src.dojos.loss.loss_calibration import (
    CalibratedLoss,
    StandardizedRegressionCalibration,
)
from src.dojos.loss.mse_loss import MseLoss
from src.dojos.loss.standardized_label_loss import StandardizedLabelLoss
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId
from src.schema.holdout import CardTier, HeldOutGames, HoldoutSpec
from src.schema.splits import Split
from src.schema.type_hints import TrainingDatum

_BUDGET = BatchBudget(max_cost=8, cost_of=lambda card: 1)


def _card(name: str) -> GenericCard:
    return GenericCard(
        nocab_uuid=uuid4(),
        source_game=GameId.MTG,
        name=name,
        raw_content={},
        provenance=Provenance(DataSource.SCRYFALL, name, datetime.now(timezone.utc)),
    )


class _CardPerRowConstructor:
    """Row i -> the card whose uuid the row names, label = i; a card the
    lookup can't see skips the row (the real constructors' convention)."""

    def build(
        self, chunk: pd.DataFrame, lookup: CardLookup
    ) -> List[TrainingDatum[float]]:
        data: List[TrainingDatum[float]] = []
        for _, row in chunk.iterrows():
            card = lookup.get_by_uuid(UUID(row["nocab_uuid"]))
            if card is not None:
                data.append((card, float(row["label"])))
        return data


def _dojo(
    tmp_path: Path, cards: list[GenericCard], holdout: HoldoutSpec, rows: int = 100
) -> SingleCardRegressionDojo:
    binder = CardBinder()
    for card in cards:
        binder.create(card)
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "nocab_uuid": [str(cards[i % len(cards)].nocab_uuid) for i in range(rows)],
            "label": [float(i) for i in range(rows)],
        }
    ).to_parquet(source, index=False)
    return SingleCardRegressionDojo(
        path_to_training_data=source,
        data_constructor=_CardPerRowConstructor(),
        card_lookup=binder,
        holdout=holdout,
        card_embedding_size=4,
        config=DojoConfig(
            rng_seed=0, strict_version_check=False, output_directory=tmp_path / "splits"
        ),
    )


def _generic_dojo(
    tmp_path: Path,
    cards: list[GenericCard],
    rows: int = 20,
    name: str | None = None,
    output_directory: Path | None = None,
    output_file_prefix: str | None = None,
    force_resplit: bool = False,
) -> GenericDojo:
    """A raw GenericDojo (not through a cell subclass), so tests can reach
    output_directory/output_file_prefix/force_resplit - SingleCardRegressionDojo
    doesn't forward these (out of scope for this change, see generic_dojo.py's
    own deferred-TODO comment)."""
    binder = CardBinder()
    for card in cards:
        binder.create(card)
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "nocab_uuid": [str(cards[i % len(cards)].nocab_uuid) for i in range(rows)],
            "label": [float(i) for i in range(rows)],
        }
    ).to_parquet(source, index=False)
    return GenericDojo(
        path_to_training_data=source,
        data_constructor=_CardPerRowConstructor(),
        card_lookup=binder,
        holdout=HoldoutSpec.no_holdout(),
        decoder_head=SingleCardRegressionDecoderHead(4),
        loss_calculator=MseLoss(),
        calibration=StandardizedRegressionCalibration(),
        config=DojoConfig(
            name=name,
            rng_seed=0,
            strict_version_check=False,
            output_directory=(
                output_directory
                if output_directory is not None
                else tmp_path / "splits"
            ),
            output_file_prefix=output_file_prefix,
            force_resplit=force_resplit,
        ),
    )


class TestSplitReuse:
    def test_default_output_directory_and_prefix_match_the_source_stem(
        self, tmp_path: Path
    ) -> None:
        dojo = _generic_dojo(tmp_path, [_card("a")])

        assert dojo.file_manager.output_directory == tmp_path / "splits"
        assert dojo.file_manager.output_file_prefix == "source"

    def test_none_name_falls_back_to_source_stem(self, tmp_path: Path) -> None:
        dojo = _generic_dojo(tmp_path, [_card("a")], name=None)

        assert dojo.name == "source"
        assert dojo.file_manager.output_file_prefix == "source"

    def test_empty_string_name_falls_back_to_source_stem_like_none(
        self, tmp_path: Path
    ) -> None:
        dojo = _generic_dojo(tmp_path, [_card("a")], name="")

        assert dojo.name == "source"
        assert dojo.file_manager.output_file_prefix == "source"

    def test_explicit_name_is_used_as_name_and_split_prefix(
        self, tmp_path: Path
    ) -> None:
        dojo = _generic_dojo(tmp_path, [_card("a")], name="ktk_deck_win_prediction")

        assert dojo.name == "ktk_deck_win_prediction"
        assert dojo.file_manager.output_file_prefix == "ktk_deck_win_prediction"

    def test_custom_output_file_prefix_is_used(self, tmp_path: Path) -> None:
        dojo = _generic_dojo(
            tmp_path, [_card("a")], output_file_prefix="ktk_deck_win_prediction"
        )

        assert dojo.file_manager.output_file_prefix == "ktk_deck_win_prediction"
        assert (tmp_path / "splits" / "ktk_deck_win_prediction_train.parquet").exists()

    def test_missing_splits_are_built_on_construction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = {"n": 0}
        real_make_splits = FileManagerParquet.make_splits

        def counting_make_splits(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            return real_make_splits(self, *args, **kwargs)

        monkeypatch.setattr(FileManagerParquet, "make_splits", counting_make_splits)

        _generic_dojo(tmp_path, [_card("a")])

        assert calls["n"] == 1

    def test_existing_splits_are_reused_without_resplitting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits_dir = tmp_path / "splits"
        # The same cards both times: the reused split files name their uuids
        cards = [_card("a")]
        _generic_dojo(tmp_path, cards, output_directory=splits_dir)

        calls = {"n": 0}
        real_make_splits = FileManagerParquet.make_splits

        def counting_make_splits(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            return real_make_splits(self, *args, **kwargs)

        monkeypatch.setattr(FileManagerParquet, "make_splits", counting_make_splits)

        second = _generic_dojo(tmp_path, cards, output_directory=splits_dir)

        assert calls["n"] == 0
        assert second.example_count(Split.TRAIN) == 16

    def test_distinct_names_avoid_collision_for_the_same_source_file(
        self, tmp_path: Path
    ) -> None:
        # Second use case from the name param's motivation: re-running the
        # same metric's ingestion (e.g. a different rng_seed/shuffle) under
        # a distinct name, without the second run's splits overwriting the
        # first's.
        splits_dir = tmp_path / "splits"
        first = _generic_dojo(
            tmp_path, [_card("a")], name="run_a", output_directory=splits_dir
        )
        second = _generic_dojo(
            tmp_path, [_card("a")], name="run_b", output_directory=splits_dir
        )

        assert first.file_manager.output_file_prefix == "run_a"
        assert second.file_manager.output_file_prefix == "run_b"
        assert (splits_dir / "run_a_train.parquet").exists()
        assert (splits_dir / "run_b_train.parquet").exists()

    def test_force_resplit_rebuilds_even_when_splits_already_exist(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        splits_dir = tmp_path / "splits"
        # The same cards both times: the reused split files name their uuids
        cards = [_card("a")]
        _generic_dojo(tmp_path, cards, output_directory=splits_dir)

        calls = {"n": 0}
        real_make_splits = FileManagerParquet.make_splits

        def counting_make_splits(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            return real_make_splits(self, *args, **kwargs)

        monkeypatch.setattr(FileManagerParquet, "make_splits", counting_make_splits)

        _generic_dojo(
            tmp_path, [_card("a")], output_directory=splits_dir, force_resplit=True
        )

        assert calls["n"] == 1


def test_satisfies_the_dojo_protocol(tmp_path: Path) -> None:
    dojo: Dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())

    assert dojo.name == "source"
    assert dojo.example_count(Split.TRAIN) == 80


def test_every_batch_respects_the_budget(tmp_path: Path) -> None:
    dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())

    batches = list(dojo.batches(Split.TRAIN, _BUDGET))

    assert all(len(b) <= 8 for b in batches)
    assert sum(len(b) for b in batches) == 80


def test_max_examples_truncates_deterministically(tmp_path: Path) -> None:
    dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())

    first = list(dojo.batches(Split.TEST, _BUDGET, max_examples=5))
    second = list(dojo.batches(Split.TEST, _BUDGET, max_examples=5))

    assert sum(len(b) for b in first) == 5
    assert [b.labels for b in first] == [b.labels for b in second]


def test_batches_can_be_replayed(tmp_path: Path) -> None:
    dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())

    assert sum(len(b) for b in dojo.batches(Split.TRAIN, _BUDGET)) == sum(
        len(b) for b in dojo.batches(Split.TRAIN, _BUDGET)
    )


def test_held_out_cards_are_invisible_to_the_train_split_only(tmp_path: Path) -> None:
    holdout = HoldoutSpec(seed=1, tier_ratios=(1, 1, 1), held_out_games=HeldOutGames())
    cards = [_card(f"c{i}") for i in range(60)]
    by_tier = {
        tier: {
            c.nocab_uuid
            for c in cards
            if holdout.tier_of(c.nocab_uuid, c.source_game) == tier
        }
        for tier in CardTier
    }
    assert all(by_tier.values()), "fixture needs cards in every tier"
    dojo = _dojo(tmp_path, cards, holdout, rows=600)

    def seen(split: Split) -> set:
        return {
            card.nocab_uuid
            for batch in dojo.batches(split, _BUDGET)
            for card in batch.inputs
        }

    assert seen(Split.TRAIN) <= by_tier[CardTier.TRAIN]
    assert not seen(Split.TEST) & by_tier[CardTier.VALIDATION]
    assert seen(Split.VALIDATION) & by_tier[CardTier.VALIDATION]


def test_reset_head_restores_initial_parameters(tmp_path: Path) -> None:
    dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())
    before = [p.detach().clone() for p in dojo.trainable_parameters()]
    with torch.no_grad():
        for p in dojo.trainable_parameters():
            p.add_(1.0)

    dojo.reset_head()

    after = list(dojo.trainable_parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after))


def test_compute_loss_rejects_a_foreign_batch(tmp_path: Path) -> None:
    dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())
    card = _card("x")

    with pytest.raises(TypeError):
        dojo.compute_loss([torch.randn(4)], object())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dojo.compute_loss([torch.randn(4)], Batch([card, card], [1.0, 2.0]))


# One-row sources: too small to calibrate, and calibration is not under test
@pytest.mark.usefixtures("uncalibrated_generic_dojos")
class TestVersionCheck:
    def _source(
        self,
        tmp_path: Path,
        card: GenericCard,
        metadata: MetricVersionMetadata | None,
    ) -> Path:
        source = tmp_path / "source.parquet"
        df = pd.DataFrame({"nocab_uuid": [str(card.nocab_uuid)], "label": [0.0]})
        if metadata is None:
            df.to_parquet(source, index=False)
        else:
            write_dataframe_with_version_metadata(df, source, metadata)
        return source

    def test_raises_when_source_has_no_version_metadata(self, tmp_path: Path) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        source = self._source(tmp_path, card, metadata=None)

        with pytest.raises(ValueError, match="no version metadata"):
            SingleCardRegressionDojo(
                path_to_training_data=source,
                data_constructor=_CardPerRowConstructor(),
                card_lookup=binder,
                holdout=HoldoutSpec.no_holdout(),
                card_embedding_size=4,
            )

    def test_passes_when_card_binder_version_matches(self, tmp_path: Path) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        metadata = MetricVersionMetadata(
            game=GameId.MTG, card_binder_version=binder.version_for(GameId.MTG)
        )
        source = self._source(tmp_path, card, metadata)

        dojo = SingleCardRegressionDojo(
            path_to_training_data=source,
            data_constructor=_CardPerRowConstructor(),
            card_lookup=binder,
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(output_directory=tmp_path / "splits"),
        )

        assert dojo.name == "source"

    def test_raises_when_card_binder_version_does_not_match(
        self, tmp_path: Path
    ) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        metadata = MetricVersionMetadata(game=GameId.MTG, card_binder_version="stale")
        source = self._source(tmp_path, card, metadata)

        with pytest.raises(ValueError, match="CardBinder version"):
            SingleCardRegressionDojo(
                path_to_training_data=source,
                data_constructor=_CardPerRowConstructor(),
                card_lookup=binder,
                holdout=HoldoutSpec.no_holdout(),
                card_embedding_size=4,
            )

    def test_strict_version_check_false_skips_a_real_mismatch(
        self, tmp_path: Path
    ) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        metadata = MetricVersionMetadata(game=GameId.MTG, card_binder_version="stale")
        source = self._source(tmp_path, card, metadata)

        dojo = SingleCardRegressionDojo(
            path_to_training_data=source,
            data_constructor=_CardPerRowConstructor(),
            card_lookup=binder,
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                strict_version_check=False, output_directory=tmp_path / "splits"
            ),
        )

        assert dojo.name == "source"

    def test_raises_when_deck_box_required_but_not_given(self, tmp_path: Path) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        metadata = MetricVersionMetadata(
            game=GameId.MTG,
            card_binder_version=binder.version_for(GameId.MTG),
            requires_deck_box=True,
        )
        source = self._source(tmp_path, card, metadata)

        with pytest.raises(ValueError, match="deck_box"):
            SingleCardRegressionDojo(
                path_to_training_data=source,
                data_constructor=_CardPerRowConstructor(),
                card_lookup=binder,
                holdout=HoldoutSpec.no_holdout(),
                card_embedding_size=4,
            )

    def test_raises_when_deck_box_binder_version_does_not_match(
        self, tmp_path: Path
    ) -> None:
        # An unstamped DeckBox has card_binder_version_for() == None,
        # which never matches a real version - a fresh, never-saved
        # box is treated the same as a genuinely stale one.
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        deck_box = DeckBox()
        metadata = MetricVersionMetadata(
            game=GameId.MTG,
            card_binder_version=binder.version_for(GameId.MTG),
            requires_deck_box=True,
        )
        source = self._source(tmp_path, card, metadata)

        with pytest.raises(ValueError, match="CardBinder version"):
            SingleCardRegressionDojo(
                path_to_training_data=source,
                data_constructor=_CardPerRowConstructor(),
                card_lookup=binder,
                holdout=HoldoutSpec.no_holdout(),
                card_embedding_size=4,
                deck_box=deck_box,
            )

    def test_passes_when_deck_box_binder_version_matches(self, tmp_path: Path) -> None:
        binder = CardBinder()
        card = _card("a")
        binder.create(card)
        binder_version = binder.version_for(GameId.MTG)
        # A DeckBox only carries card_binder_version_for() after a
        # save()/load() round trip - see DeckBox.save()'s docstring.
        deck_box_path = tmp_path / "deck_box.jsonl"
        DeckBox().save(deck_box_path, GameId.MTG, binder_version)
        deck_box = DeckBox.load([deck_box_path])
        metadata = MetricVersionMetadata(
            game=GameId.MTG, card_binder_version=binder_version, requires_deck_box=True
        )
        source = self._source(tmp_path, card, metadata)

        dojo = SingleCardRegressionDojo(
            path_to_training_data=source,
            data_constructor=_CardPerRowConstructor(),
            card_lookup=binder,
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            deck_box=deck_box,
            config=DojoConfig(output_directory=tmp_path / "splits"),
        )

        assert dojo.name == "source"


class _RecordingCalibration:
    """Keeps the loss, baseline 2.0, and remembers the sample it was given."""

    def __init__(self) -> None:
        self.sample: list[TrainingDatum[float]] = []

    def calibrate(
        self, loss: Any, train_sample: Sequence[TrainingDatum[float]]
    ) -> CalibratedLoss:
        self.sample = list(train_sample)
        return CalibratedLoss(loss=loss, baseline_loss=2.0)


def _calibrated_dojo(
    tmp_path: Path, calibration: Any, labels: list[float], cards: list[GenericCard]
) -> GenericDojo:
    """A GenericDojo over len(labels) rows (row i: cards[i % n], labels[i])."""
    binder = CardBinder()
    for card in cards:
        binder.create(card)
    source = tmp_path / "source.parquet"
    pd.DataFrame(
        {
            "nocab_uuid": [
                str(cards[i % len(cards)].nocab_uuid) for i in range(len(labels))
            ],
            "label": labels,
        }
    ).to_parquet(source, index=False)
    return GenericDojo(
        path_to_training_data=source,
        data_constructor=_CardPerRowConstructor(),
        card_lookup=binder,
        holdout=HoldoutSpec.no_holdout(),
        decoder_head=SingleCardRegressionDecoderHead(4),
        loss_calculator=MseLoss(),
        calibration=calibration,
        config=DojoConfig(
            rng_seed=0, strict_version_check=False, output_directory=tmp_path / "s"
        ),
    )


class TestCalibration:
    def test_a_regression_dojo_trains_on_train_split_z_scores(
        self, tmp_path: Path
    ) -> None:
        dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())
        train_labels = [
            label
            for batch in dojo.batches(Split.TRAIN, _BUDGET)
            for label in batch.labels
        ]

        assert dojo.label_stats == LabelStats.from_labels(train_labels)
        assert isinstance(dojo.loss_calculator, StandardizedLabelLoss)
        batch = next(dojo.batches(Split.TEST, _BUDGET))
        assert dojo.baseline_loss(batch) == 1.0

    def test_the_calibration_sample_is_the_unmodded_train_split(
        self, tmp_path: Path
    ) -> None:
        calibration = _RecordingCalibration()
        dojo = _calibrated_dojo(
            tmp_path, calibration, [float(i) for i in range(50)], [_card("a")]
        )
        train_labels = [
            label
            for batch in dojo.batches(Split.TRAIN, _BUDGET)
            for label in batch.labels
        ]
        assert [label for _, label in calibration.sample] == train_labels
        assert dojo.label_stats is None
        assert dojo.baseline_loss(next(dojo.batches(Split.TEST, _BUDGET))) == 2.0

    def test_a_large_train_split_is_sampled_as_a_prefix_up_to_the_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(generic_dojo_module, "_CALIBRATION_SAMPLE_CAP", 10)
        monkeypatch.setattr(generic_dojo_module, "ROWS_PER_CHUNK", 7)  # crosses
        calibration = _RecordingCalibration()
        dojo = _calibrated_dojo(
            tmp_path, calibration, [float(i) for i in range(100)], [_card("a")]
        )
        train_labels = [
            label
            for batch in dojo.batches(Split.TRAIN, _BUDGET)
            for label in batch.labels
        ]

        # 80 shuffled TRAIN rows, cap 10: the first 10, cut mid-chunk
        assert [label for _, label in calibration.sample] == train_labels[:10]

    def test_an_empty_train_sample_is_a_construction_error(
        self, tmp_path: Path
    ) -> None:
        # Every card of a held-out game is VALIDATION-tier: TRAIN sees none
        holdout = HoldoutSpec(
            seed=0,
            tier_ratios=(8, 1, 1),
            held_out_games=HeldOutGames.of_tiers(validation={GameId.MTG}),
        )
        with pytest.raises(ValueError, match="no TRAIN example"):
            _dojo(tmp_path, [_card("held out")], holdout)

    def test_a_constant_regression_label_is_a_construction_error(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="zero standard deviation"):
            _calibrated_dojo(
                tmp_path,
                StandardizedRegressionCalibration(),
                [3.0] * 20,
                [_card("a")],
            )

    def test_logs_one_timed_line_per_dojo(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=generic_dojo_module.__name__):
            _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())
        lines = [r.getMessage() for r in caplog.records if "calibrated" in r.message]
        assert len(lines) == 1
        assert "TRAIN examples in" in lines[0] and "baseline 1" in lines[0]

    def test_baseline_loss_rejects_a_foreign_batch(self, tmp_path: Path) -> None:
        dojo = _dojo(tmp_path, [_card("a")], HoldoutSpec.no_holdout())
        with pytest.raises(TypeError):
            dojo.baseline_loss(object())  # type: ignore[arg-type]
