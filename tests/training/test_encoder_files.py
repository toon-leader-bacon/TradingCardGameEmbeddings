import shutil
from pathlib import Path

import pytest
import torch
import yaml

from src.encoder_model.whitening.whitening_stats import WhiteningStats
from src.schema.holdout import HoldoutSpec
from src.training.common import model_building
from src.training.common.config_parsing.model_parsing import model_block
from src.training.common.model_building import (
    build_model,
    copy_whitening_stats,
    with_run_whitening_stats,
)
from src.training.common.model_spec import (
    EmbeddingHeadKind,
    FeatureCacheSpec,
    MemoryTierSpec,
    ModelSpec,
    TokenWhiteningSpec,
)
from src.training.common.recording.encoder_files import (
    EncoderFiles,
    load_checkpoint_holdout,
    load_checkpoint_model,
    staged_directory,
    write_encoder_files,
)
from tests.encoder_model.fakes import HIDDEN, FakeTextEncoder

_HOLDOUT = HoldoutSpec.no_holdout(seed=3)
_PLAIN_SPEC = ModelSpec(EmbeddingHeadKind.LINEAR_PROJECTION, "ckpt", 16)


@pytest.fixture(autouse=True)
def _fake_text_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        model_building, "load_text_encoder", lambda *_: FakeTextEncoder()
    )


def _stats_file(path: Path) -> Path:
    WhiteningStats(
        checkpoint="ckpt",
        holdout=HoldoutSpec.no_holdout(),
        card_count=4,
        mean=torch.zeros(HIDDEN),
        projection=torch.eye(HIDDEN)[:, :4],
    ).save(path)
    return path


def _whitening_run(tmp_path: Path) -> tuple[ModelSpec, Path]:
    """A run directory holding its stats copy, and the run's spec."""
    source = _stats_file(tmp_path / "stats.pt")
    original = ModelSpec(
        EmbeddingHeadKind.LINEAR_PROJECTION,
        "ckpt",
        16,
        enrichment=TokenWhiteningSpec(source),
    )
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    copy_whitening_stats(original, run_directory)
    return with_run_whitening_stats(original, run_directory), run_directory


def _write_checkpoint(spec: ModelSpec, run_directory: Path) -> tuple[Path, dict]:
    """Write a freshly built model's encoder files to run_directory/latest."""
    weights = dict(build_model(spec, seed=0).state_dict())
    directory = run_directory / "latest"
    with staged_directory(directory) as staging:
        write_encoder_files(
            staging, EncoderFiles(weights, spec, _HOLDOUT, run_directory)
        )
    return directory, weights


class TestWriteEncoderFiles:
    def test_writes_the_weights_the_spec_and_the_holdout(self, tmp_path: Path) -> None:
        directory, weights = _write_checkpoint(_PLAIN_SPEC, tmp_path)

        assert {p.name for p in directory.iterdir()} == {
            "encoder.pt",
            "model_spec.yaml",
            "holdout.json",
        }
        saved = torch.load(directory / "encoder.pt", weights_only=True)
        assert all(torch.equal(saved[key], weights[key]) for key in weights)
        written = yaml.safe_load((directory / "model_spec.yaml").read_text())
        assert written == {"model": model_block(_PLAIN_SPEC)}
        assert load_checkpoint_holdout(directory) == _HOLDOUT

    def test_stats_are_recorded_relative_to_the_run_directory(
        self, tmp_path: Path
    ) -> None:
        spec, run_directory = _whitening_run(tmp_path)
        directory, _ = _write_checkpoint(spec, run_directory)

        written = yaml.safe_load((directory / "model_spec.yaml").read_text())
        assert written["model"]["enrichment"]["stats_path"] == "whitening_stats.pt"

    def test_stats_outside_the_run_directory_are_refused_before_writing(
        self, tmp_path: Path
    ) -> None:
        spec = ModelSpec(
            EmbeddingHeadKind.LINEAR_PROJECTION,
            "ckpt",
            16,
            enrichment=TokenWhiteningSpec(_stats_file(tmp_path / "stats.pt")),
        )
        directory = tmp_path / "run" / "staging"
        directory.mkdir(parents=True)

        with pytest.raises(ValueError, match="not inside"):
            write_encoder_files(
                directory, EncoderFiles({}, spec, _HOLDOUT, tmp_path / "run")
            )
        assert list(directory.iterdir()) == []


class TestStagedDirectory:
    def test_a_clean_exit_replaces_the_final_directory(self, tmp_path: Path) -> None:
        final = tmp_path / "latest"
        final.mkdir()
        (final / "old.txt").write_text("old")

        with staged_directory(final) as staging:
            (staging / "new.txt").write_text("new")

        assert [p.name for p in final.iterdir()] == ["new.txt"]
        assert [p.name for p in tmp_path.iterdir()] == ["latest"]

    def test_a_failure_keeps_the_final_directory_and_drops_the_staging(
        self, tmp_path: Path
    ) -> None:
        final = tmp_path / "latest"
        final.mkdir()
        (final / "old.txt").write_text("old")

        with pytest.raises(OSError):
            with staged_directory(final) as staging:
                (staging / "new.txt").write_text("new")
                raise OSError("disk full")

        assert [p.name for p in final.iterdir()] == ["old.txt"]
        assert [p.name for p in tmp_path.iterdir()] == ["latest"]


class TestLoadCheckpointModel:
    def test_rebuilds_the_architecture_and_loads_the_weights(
        self, tmp_path: Path
    ) -> None:
        directory, weights = _write_checkpoint(_PLAIN_SPEC, tmp_path)

        model = load_checkpoint_model(directory, torch.device("cpu"), "fp32")

        loaded = model.state_dict()
        assert all(torch.equal(loaded[key], weights[key]) for key in weights)

    def test_the_feature_cache_is_dropped_unless_kept(self, tmp_path: Path) -> None:
        cached = ModelSpec(
            EmbeddingHeadKind.LINEAR_PROJECTION,
            "ckpt",
            16,
            feature_cache=FeatureCacheSpec(vram=MemoryTierSpec(1)),
        )
        directory, _ = _write_checkpoint(cached, tmp_path)

        dropped = load_checkpoint_model(directory, torch.device("cpu"), "fp32")
        kept = load_checkpoint_model(
            directory, torch.device("cpu"), "fp32", keep_feature_cache=True
        )

        assert dropped.card_pipeline.feature_cache is None
        assert kept.card_pipeline.feature_cache is not None

    def test_a_moved_run_directory_still_finds_its_stats(self, tmp_path: Path) -> None:
        spec, run_directory = _whitening_run(tmp_path)
        _write_checkpoint(spec, run_directory)
        moved = shutil.move(run_directory, tmp_path / "moved")

        model = load_checkpoint_model(
            Path(moved) / "latest", torch.device("cpu"), "fp32"
        )

        assert model.card_pipeline.enrichment is not None

    def test_an_older_checkpoint_falls_back_to_the_run_config(
        self, tmp_path: Path
    ) -> None:
        spec, run_directory = _whitening_run(tmp_path)
        directory, weights = _write_checkpoint(spec, run_directory)
        (directory / "model_spec.yaml").unlink()
        # The config copy recorded the stats copy as a working-directory path,
        # which no longer resolves once the run directory is elsewhere
        stale = TokenWhiteningSpec(Path("data/runs/old_name/whitening_stats.pt"))
        old_block = model_block(ModelSpec(**{**vars(spec), "enrichment": stale}))
        (run_directory / "run_config.yaml").write_text(
            yaml.safe_dump({"seed": 1, "model": old_block})
        )

        model = load_checkpoint_model(directory, torch.device("cpu"), "fp32")

        loaded = model.state_dict()
        assert all(torch.equal(loaded[key], weights[key]) for key in weights)

    def test_a_checkpoint_without_any_spec_is_refused(self, tmp_path: Path) -> None:
        directory, _ = _write_checkpoint(_PLAIN_SPEC, tmp_path)
        (directory / "model_spec.yaml").unlink()

        with pytest.raises(FileNotFoundError):
            load_checkpoint_model(directory, torch.device("cpu"), "fp32")
