from dataclasses import replace
from pathlib import Path
from typing import List

import pytest
import torch

from src.dojos.augmentation_defaults import deck_defining_fields
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.card_serialization import serialize_card_to_json
from src.schema.game_id import GameId
from src.training.common import model_building
from src.training.common.model_building import build_model
from src.encoder_model.text_encoder import TextEncoderSource, TokenEncoding
from src.training.common.model_spec import (
    DiskTierSpec,
    DiskWrite,
    EmbeddingHeadKind,
    FeatureCacheSpec,
    MemoryTierSpec,
    ModelSpec,
)
from src.training.resident_training import card_inputs
from src.training.resident_training.card_inputs import (
    FEATURE_DTYPE,
    CardInputs,
    build_card_inputs,
)
from src.training.resident_training.card_rows import CardRows, card_rows_of
from src.training.resident_training.variants.variant_factory import (
    VariantFactory,
    VariantRecipe,
    VariantSpec,
)
from src.training.resident_training.variants.variant_steps import (
    MaskDeckFields,
    MaskRandomKeys,
)
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder
from tests.encoder_model.feature_cache.cache_fakes import PINNED_SOURCE
from tests.training.resident_fixtures import (
    HOLDOUT,
    lookup_of,
    mtg_cards,
    snapshot_of,
)

_SPEC = VariantSpec(
    (
        VariantRecipe("canonical", (), 1.0),
        VariantRecipe("low", (MaskRandomKeys(1),), 1.0),
        VariantRecipe("medium", (MaskDeckFields(),), 2.0),
    )
)
_PLAIN = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)
_CACHED = replace(_PLAIN, feature_cache=FeatureCacheSpec(vram=MemoryTierSpec(1)))
_CARDS = mtg_cards(12)
_SENTINEL_ROW = 4


@pytest.fixture(autouse=True)
def _fake_text_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        model_building, "load_text_encoder", lambda *_: FakeTextEncoder()
    )


def _rows() -> CardRows:
    return card_rows_of(snapshot_of(_CARDS, sentinel_row=_SENTINEL_ROW), HOLDOUT)


def _model(spec: ModelSpec = _PLAIN) -> CardEncoderModel:
    return build_model(spec, seed=0)


def _inputs(model: CardEncoderModel | None = None) -> CardInputs:
    return build_card_inputs(
        _rows(), lookup_of(_CARDS), _SPEC, model or _model(), "fp32"
    )


class _CountingTextEncoder(FakeTextEncoder):
    """FakeTextEncoder that counts the texts it encodes, with a pinned
    source (a disk tier needs one)."""

    def __init__(self) -> None:
        super().__init__()
        self.encoded = 0

    def encode(self, texts: List[str]) -> TokenEncoding:
        self.encoded += len(texts)
        return super().encode(texts)

    def source(self) -> TextEncoderSource:
        return PINNED_SOURCE


class TestPooledFeatures:
    def test_the_head_on_pooled_features_is_embed(self) -> None:
        pipeline = _model().card_pipeline.eval()
        texts = [serialize_card_to_json(card) for card in _CARDS]

        pooled = pipeline.pooled_features(texts, "fp32")

        assert pooled.shape == (len(_CARDS), HIDDEN)
        with torch.no_grad():
            embedded = pipeline.embed(_CARDS)
            torch.testing.assert_close(pipeline.embedding_head(pooled), embedded)

    def test_through_the_cache_equals_live(self) -> None:
        texts = [serialize_card_to_json(card) for card in _CARDS]
        cached_pipeline = _model(_CACHED).card_pipeline.eval()

        live = _model().card_pipeline.eval().pooled_features(texts, "fp32")
        first = cached_pipeline.pooled_features(texts, "fp32")
        again = cached_pipeline.pooled_features(texts, "fp32")

        torch.testing.assert_close(first, live)
        torch.testing.assert_close(again, live)
        assert cached_pipeline.feature_cache is not None

    def test_more_texts_than_one_chunk_keep_their_order(self) -> None:
        pipeline = _model().card_pipeline.eval()
        texts = [f'{{"name":"c{i}"}}' for i in range(300)]

        pooled = pipeline.pooled_features(texts, "fp32")

        torch.testing.assert_close(
            pooled[299:], pipeline.pooled_features(texts[299:], "fp32")
        )
        assert pooled.shape[0] == 300

    def test_misses_reach_the_disk_tier_even_when_it_keeps_only_warms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # warm_only: training misses stay off the disk; pooled_features'
        # misses must not, or every run re-encodes all of X
        encoders: list[_CountingTextEncoder] = []

        def counting_encoder(*_: object) -> _CountingTextEncoder:
            encoders.append(_CountingTextEncoder())
            return encoders[-1]

        monkeypatch.setattr(model_building, "load_text_encoder", counting_encoder)
        disk = DiskTierSpec(tmp_path / "features.sqlite", 16, DiskWrite.WARM_ONLY)
        spec = replace(_PLAIN, feature_cache=FeatureCacheSpec(vram=None, disk=disk))
        texts = [serialize_card_to_json(card) for card in _CARDS]

        first = _model(spec).card_pipeline.eval().pooled_features(texts, "fp32")
        again = _model(spec).card_pipeline.eval().pooled_features(texts, "fp32")

        assert [encoder.encoded for encoder in encoders] == [len(texts), 0]
        torch.testing.assert_close(again, first)

    def test_no_texts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            _model().card_pipeline.pooled_features([], "fp32")


class TestBuildCardInputs:
    def test_x_holds_every_cards_slot_texts(self) -> None:
        model = _model()
        inputs = _inputs(model)

        factory = VariantFactory(_SPEC, deck_defining_fields(GameId.MTG))
        card_rows = [row for row in range(len(_CARDS) + 1) if row != _SENTINEL_ROW]
        model.eval()
        for row, card in zip(card_rows, _CARDS):
            texts = list(factory.texts_of(card))
            want = model.card_pipeline.pooled_features(texts, "fp32")
            torch.testing.assert_close(
                inputs.features[row].float(), want.to(FEATURE_DTYPE).float()
            )

    def test_several_blocks_fill_x_as_one_block_does(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = _model()
        whole = _inputs(model)

        # Blocks of 5 cards: the sentinel (row 4) falls inside the first
        monkeypatch.setattr(card_inputs, "_ENCODE_BLOCK_CARDS", 5)
        blocked = _inputs(model)

        assert torch.equal(blocked.features, whole.features)

    def test_shape_dtype_weights_and_sentinel(self) -> None:
        inputs = _inputs()

        assert inputs.features.shape == (len(_CARDS) + 1, 3, HIDDEN)
        assert inputs.features.dtype == FEATURE_DTYPE
        assert inputs.features[_SENTINEL_ROW].abs().sum() == 0
        assert inputs.variant_weights.tolist() == [0.25, 0.25, 0.5]
        assert inputs.variant_spec is _SPEC

    def test_the_tally_is_this_games(self) -> None:
        inputs = _inputs()

        assert inputs.tally.cards == len(_CARDS)
        assert inputs.tally.equal_to_canonical == (len(_CARDS), 0, 0)
        assert inputs.slots_mostly_canonical() == ()

    def test_the_model_keeps_its_mode(self) -> None:
        model = _model()
        model.train()
        _inputs(model)
        assert model.training

        model.eval()
        _inputs(model)
        assert not model.training

    def test_a_card_missing_from_the_lookup_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lookup lacks"):
            build_card_inputs(_rows(), lookup_of(_CARDS[1:]), _SPEC, _model(), "fp32")

    def test_a_game_with_only_the_sentinel_is_refused(self) -> None:
        rows = card_rows_of(snapshot_of([]), HOLDOUT)
        with pytest.raises(ValueError, match="no cards"):
            build_card_inputs(rows, lookup_of([]), _SPEC, _model(), "fp32")


class TestCardInputsInvariants:
    def test_features_of_the_wrong_shape_are_refused(self) -> None:
        inputs = _inputs()
        with pytest.raises(ValueError, match="features"):
            replace(inputs, features=inputs.features[:, :2])

    def test_fp32_features_are_refused(self) -> None:
        inputs = _inputs()
        with pytest.raises(ValueError, match="features"):
            replace(inputs, features=inputs.features.float())

    def test_weights_other_than_the_specs_are_refused(self) -> None:
        inputs = _inputs()
        with pytest.raises(ValueError, match="variant_weights"):
            replace(inputs, variant_weights=torch.full((3,), 1 / 3))

    def test_a_tally_over_other_cards_is_refused(self) -> None:
        inputs = _inputs()
        other = replace(inputs.tally, cards=inputs.tally.cards + 1)
        with pytest.raises(ValueError, match="tally"):
            replace(inputs, tally=other)

    def test_a_tally_from_another_spec_is_refused(self) -> None:
        inputs = _inputs()
        other = replace(inputs.tally, canonical_slot=None)
        with pytest.raises(ValueError, match="tally"):
            replace(inputs, tally=other)
