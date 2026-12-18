"""Tests for the chunked model's checkpoint directory."""

import dataclasses
import json
from pathlib import Path

import pytest
import torch

from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.recording.checkpointer import load_checkpoint_holdout
from src.training.resident.chunked_checkpoint import (
    FROZEN_STAGES_FILE,
    KEY_STATISTICS_FILE,
    MODEL_SPEC_FILE,
    WHITENING_STATS_FILE,
    load_chunked_checkpoint,
    load_untrained_chunked_model,
    save_chunked_model,
)
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    KeyNormalizationSpec,
    build_chunked_model,
    build_frozen_chunk_encoder,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, card, statistics
from tests.encoder_model.fakes import HIDDEN
from tests.encoder_model.feature_cache.cache_fakes import fingerprint
from tests.training.resident.model_fakes import (
    REGISTRY,
    model_spec,
    whitening_stats_file,
)

pytestmark = pytest.mark.usefixtures("fake_text_encoders")

_HOLDOUT = HoldoutSpec(3, (8, 1, 1), frozenset())
_TRAINED = frozenset({GameId.MTG})


def _normalized(tmp_path: Path) -> tuple[ChunkedModelSpec, KeyStatistics]:
    stats = statistics(
        {REGISTRY.names()[0]: torch.full((HIDDEN,), 0.25)},
        per_key_scales={REGISTRY.names()[0]: torch.full((HIDDEN,), 2.0)},
    )
    stats.save(tmp_path / "fitted" / "stats.pt")
    spec = model_spec(
        key_normalization=KeyNormalizationSpec(tmp_path / "fitted" / "stats.pt")
    )
    return spec, stats


def _trained(spec: ChunkedModelSpec, stats: KeyStatistics | None) -> ChunkedCardModel:
    torch.manual_seed(0)
    encoder = build_frozen_chunk_encoder(spec.frozen, CPU)
    return build_chunked_model(spec, encoder, REGISTRY, stats, CPU)


class TestRoundTrip:
    def test_a_loaded_model_embeds_as_the_saved_one(self, tmp_path: Path) -> None:
        spec, stats = _normalized(tmp_path)
        model = _trained(spec, stats)
        cards = [card({"name": "Bolt", "cost": 1}), card({"name": "Giant"})]
        model.eval()
        expected = model.embed(cards)

        save_chunked_model(tmp_path / "ckpt", model, spec, _HOLDOUT, _TRAINED)
        (tmp_path / "fitted" / "stats.pt").unlink()  # the copy is what loads
        torch.manual_seed(99)
        loaded = load_chunked_checkpoint(tmp_path / "ckpt", CPU)

        assert torch.equal(loaded.embed(cards), expected)
        assert loaded.registry == REGISTRY
        assert not loaded.training

    def test_a_model_without_key_normalization(self, tmp_path: Path) -> None:
        model = _trained(model_spec(), None)
        save_chunked_model(tmp_path / "ckpt", model, model_spec(), _HOLDOUT, _TRAINED)

        loaded = load_chunked_checkpoint(tmp_path / "ckpt", CPU)

        assert loaded.normalization is None
        assert not (tmp_path / "ckpt" / KEY_STATISTICS_FILE).exists()

    def test_the_spec_names_the_copies_and_the_holdout_is_readable(
        self, tmp_path: Path
    ) -> None:
        spec, stats = _normalized(tmp_path)
        save_chunked_model(
            tmp_path / "ckpt", _trained(spec, stats), spec, _HOLDOUT, _TRAINED
        )

        written = (tmp_path / "ckpt" / MODEL_SPEC_FILE).read_text(encoding="utf-8")

        assert f"statistics: {KEY_STATISTICS_FILE}" in written
        assert load_checkpoint_holdout(tmp_path / "ckpt") == _HOLDOUT

    def test_a_whitened_model_loads_from_its_copy(self, tmp_path: Path) -> None:
        stats = whitening_stats_file(tmp_path / "fitted" / "w.pt")
        spec = model_spec(
            frozen=dataclasses.replace(model_spec().frozen, whitening_stats=stats)
        )
        model = _trained(spec, None)
        model.eval()
        cards = [card({"name": "Bolt"})]
        expected = model.embed(cards)

        save_chunked_model(tmp_path / "ckpt", model, spec, _HOLDOUT, _TRAINED)
        stats.unlink()  # the copy is what loads
        loaded = load_chunked_checkpoint(tmp_path / "ckpt", CPU)

        assert torch.equal(loaded.embed(cards), expected)
        assert (tmp_path / "ckpt" / WHITENING_STATS_FILE).exists()


class TestUntrained:
    def test_fresh_weights_under_the_seed_over_the_checkpoint_s_parts(
        self, tmp_path: Path
    ) -> None:
        spec, stats = _normalized(tmp_path)
        model = _trained(spec, stats)
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.add_(1.0)  # "trained": away from any initialisation
        save_chunked_model(tmp_path / "ckpt", model, spec, _HOLDOUT, _TRAINED)
        cards = [card({"name": "Bolt", "cost": 1}), card({"name": "Giant"})]
        fresh = _trained(spec, stats)  # seed 0's initialisation
        fresh.eval()
        rng_before = torch.get_rng_state()

        untrained = load_untrained_chunked_model(tmp_path / "ckpt", CPU, None, 0)

        assert torch.equal(torch.get_rng_state(), rng_before)
        assert not untrained.training and untrained.registry == REGISTRY
        assert torch.equal(untrained.embed(cards), fresh.embed(cards))
        trained = load_chunked_checkpoint(tmp_path / "ckpt", CPU)
        assert not torch.allclose(untrained.embed(cards), trained.embed(cards))
        other = load_untrained_chunked_model(tmp_path / "ckpt", CPU, None, 1)
        assert not torch.equal(other.embed(cards), untrained.embed(cards))


class TestRefuses:
    def test_frozen_stages_that_now_build_differently(self, tmp_path: Path) -> None:
        model = _trained(model_spec(), None)
        save_chunked_model(tmp_path / "ckpt", model, model_spec(), _HOLDOUT, _TRAINED)
        other = fingerprint(HIDDEN, FeatureStorageDtype.FP16, "fp32")  # a pinned source
        (tmp_path / "ckpt" / FROZEN_STAGES_FILE).write_text(other.to_json())

        with pytest.raises(ValueError, match="trained on frozen stages"):
            load_chunked_checkpoint(tmp_path / "ckpt", CPU)

    def test_normalization_buffers_that_differ_from_the_statistics(
        self, tmp_path: Path
    ) -> None:
        spec, stats = _normalized(tmp_path)
        model = _trained(spec, stats)
        assert model.normalization is not None
        with torch.no_grad():
            model.normalization.centres.add_(1.0)
        save_chunked_model(tmp_path / "ckpt", model, spec, _HOLDOUT, _TRAINED)

        with pytest.raises(ValueError, match="differs from its key statistics"):
            load_chunked_checkpoint(tmp_path / "ckpt", CPU)

    def test_another_chunker_version(self, tmp_path: Path) -> None:
        model = _trained(model_spec(), None)
        save_chunked_model(tmp_path / "ckpt", model, model_spec(), _HOLDOUT, _TRAINED)
        spec_file = tmp_path / "ckpt" / MODEL_SPEC_FILE
        text = spec_file.read_text(encoding="utf-8")
        spec_file.write_text(text.replace("chunker_version: 1", "chunker_version: 2"))

        with pytest.raises(ValueError, match="chunker version 2"):
            load_chunked_checkpoint(tmp_path / "ckpt", CPU)

    def test_a_malformed_registry(self, tmp_path: Path) -> None:
        model = _trained(model_spec(), None)
        save_chunked_model(tmp_path / "ckpt", model, model_spec(), _HOLDOUT, _TRAINED)
        (tmp_path / "ckpt" / "key_registry.json").write_text(
            json.dumps([["chess", "x"]])
        )

        with pytest.raises(ValueError, match="'chess' is not a game"):
            load_chunked_checkpoint(tmp_path / "ckpt", CPU)
