import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from scripts.run_resident_training import (
    CONFIG_COPY_NAME,
    create_run_directory,
    log_structure_counts,
)
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.text_encoder import TokenEncoding
from src.training.common import model_building
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.recording.encoder_files import (
    MANIFEST_FILE,
    load_checkpoint_model,
)
from src.training.common.recording.rounds_csv import DojoStatus, read_rounds_csv
from src.training.resident_training.assembly import (
    assemble_sources,
    assemble_structures,
)
from src.training.resident_training.batch_source import BatchSource, GroupSource
from src.training.resident_training.losses import LossValue
from src.training.resident_training.resident_config import (
    ResidentRunConfig,
    parse_resident_config,
)
from src.training.resident_training.resident_trainer import (
    ResidentTrainer,
    _RoundTally,
    diet_choices,
)
from src.training.resident_training.step_timing import TIMING_FILE
from src.training.resident_training.round_records import (
    LATEST_DIRECTORY,
    RESIDENT_PHASE,
    ROUND_TOTALS_FILE,
    ROUNDS_FILE,
    SAMPLES_FILE,
    RoundRecord,
    SourceLoss,
    round_directory_name,
)
from tests.encoder_model.fakes import FakeTextEncoder
from tests.training.resident_runs import (
    model_of,
    patch_run,
    run_context,
    run_document,
)

_NAMES = ["mtg.teacher_neighbours", "mtg.decks"]


@dataclasses.dataclass
class _Run:
    """One assembled run, ready to train."""

    document: ConfigDocument
    config: ResidentRunConfig
    model: CardEncoderModel
    sources: list[BatchSource]
    trainer: ResidentTrainer


def _run(run_directory: Path, **overrides: Any) -> _Run:
    """Assemble the fake run as the script does, up to the trainer."""
    document = run_document(run_directory, **overrides)
    context = run_context(document)
    sources = assemble_sources(context, assemble_structures(context))
    trainer = ResidentTrainer(context.config, sources, context.model)
    return _Run(document, context.config, context.model, sources, trainer)


def _trained(run_directory: Path, **overrides: Any) -> tuple[_Run, list[RoundRecord]]:
    """_run, its run directory created as the script does, then trained."""
    run = _run(run_directory, **overrides)
    create_run_directory(run.config, run.config.model, run.document)
    return run, run.trainer.train()


def _head_state(model: CardEncoderModel) -> dict[str, torch.Tensor]:
    """The embedding head's weights, by name."""
    head = model.card_pipeline.embedding_head
    return {name: value.clone() for name, value in head.state_dict().items()}


class TestDietChoices:
    def test_draws_follow_the_weights(self) -> None:
        choices = diet_choices([1.0, 3.0], 20_000, 0, 0)

        shares = np.bincount(choices, minlength=2) / len(choices)
        assert shares == pytest.approx([0.25, 0.75], abs=0.02)
        assert choices.dtype == np.int64

    def test_same_seed_same_diet_and_rounds_differ(self) -> None:
        first = diet_choices([1.0, 1.0], 100, 7, 0)

        assert np.array_equal(first, diet_choices([1.0, 1.0], 100, 7, 0))
        assert not np.array_equal(first, diet_choices([1.0, 1.0], 100, 7, 1))
        assert not np.array_equal(first, diet_choices([1.0, 1.0], 100, 8, 0))

    def test_a_zero_weight_source_is_never_drawn(self) -> None:
        assert set(diet_choices([0.0, 2.0], 500, 0, 0).tolist()) == {1}


class TestResidentTrainerConstruction:
    def test_construction_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run_directory = tmp_path / "run"

        _run(run_directory)

        assert not run_directory.exists()

    def test_head_before_the_first_step_is_build_models(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run = _run(tmp_path / "run")
        fresh = _head_state(model_of(run.config))

        for name, value in _head_state(run.model).items():
            assert torch.equal(value, fresh[name]), name

    def test_sources_must_be_the_configs_in_order(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run = _run(tmp_path / "run")

        with pytest.raises(ValueError, match="are not the config's"):
            ResidentTrainer(run.config, run.sources[::-1], run.model)

    def test_zero_total_weight_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run = _run(tmp_path / "run")
        silent = [
            dataclasses.replace(source, weight=0.0)
            for source in run.sources
            if isinstance(source, GroupSource)
        ]

        with pytest.raises(ValueError, match="sum to 0"):
            ResidentTrainer(run.config, silent, run.model)


class TestResidentTrainerTrain:
    def test_records_each_round_per_source(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)

        _, records = _trained(tmp_path / "run")

        assert [record.round_index for record in records] == [0, 1]
        assert [record.steps for record in records] == [6, 12]
        for record in records:
            # Exactly the sources the round's diet drew have a train loss
            drawn = set(diet_choices([1.0, 3.0], 6, 5, record.round_index).tolist())
            assert set(record.train_loss_by_source) == {_NAMES[i] for i in drawn}
            assert list(record.test_loss_by_source) == _NAMES
            assert record.learning_rate == pytest.approx(1.0e-2)
            assert record.clipped_steps == 0
            assert np.isfinite(record.normalized_train_loss)
            for loss in record.test_loss_by_source.values():
                assert loss.baseline > 0 and np.isfinite(loss.loss)

    def test_writes_the_csvs_and_checkpoints(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run_directory = tmp_path / "run"

        _trained(run_directory)

        rows = read_rounds_csv(run_directory / ROUNDS_FILE)
        assert [(row.round_index, row.dojo) for row in rows] == [
            (0, "resident.mtg.teacher_neighbours"),
            (0, "resident.mtg.decks"),
            (1, "resident.mtg.teacher_neighbours"),
            (1, "resident.mtg.decks"),
        ]
        assert {row.phase for row in rows} == {RESIDENT_PHASE}
        assert {row.status for row in rows} == {DojoStatus.ACTIVE}
        totals = (run_directory / ROUND_TOTALS_FILE).read_text().splitlines()
        assert totals[0] == (
            "round_index,steps,seconds,learning_rate,normalized_train_loss,"
            "clipped_steps"
        )
        assert [line.split(",")[:2] for line in totals[1:]] == [["0", "6"], ["1", "12"]]
        for name in (
            LATEST_DIRECTORY,
            round_directory_name(0),
            round_directory_name(1),
        ):
            manifest = json.loads((run_directory / name / MANIFEST_FILE).read_text())
            assert set(manifest["test_loss_by_source"]) == set(_NAMES)
        assert (run_directory / SAMPLES_FILE).exists()
        # log_every 4 over two 6-step rounds: windows end at steps 4, 6, 8, 12
        timing = (run_directory / TIMING_FILE).read_text().splitlines()
        assert [line.split(",")[:3] for line in timing[1:]] == [
            ["0", "0", "4"],
            ["0", "4", "2"],
            ["1", "6", "2"],
            ["1", "8", "4"],
        ]

    def test_only_latest_without_keep_round_encoders(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run_directory = tmp_path / "run"
        recording = {"log_every": 4, "keep_round_encoders": False}

        _trained(run_directory, recording=recording)

        assert (run_directory / LATEST_DIRECTORY).is_dir()
        assert not (run_directory / round_directory_name(0)).exists()

    def test_latest_loads_without_the_config(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run_directory = tmp_path / "run"
        run, _ = _trained(run_directory)
        (run_directory / CONFIG_COPY_NAME).unlink()

        loaded = load_checkpoint_model(
            run_directory / LATEST_DIRECTORY, torch.device("cpu"), "fp32"
        )

        trained = _head_state(run.model)
        for name, value in _head_state(loaded).items():
            assert torch.equal(value, trained[name]), name

    def test_training_moves_the_head(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run = _run(tmp_path / "run")
        before = _head_state(run.model)
        create_run_directory(run.config, run.config.model, run.document)

        run.trainer.train()

        after = _head_state(run.model)
        assert any(not torch.equal(before[name], after[name]) for name in before)

    def test_same_seed_same_records(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)

        _, first = _trained(tmp_path / "a")
        _, second = _trained(tmp_path / "b")

        for one, two in zip(first, second):
            assert one.train_loss_by_source == two.train_loss_by_source
            assert one.test_loss_by_source == two.test_loss_by_source

    def test_clipping_counts_clipped_steps(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        optimizer = {"head_lr": 1.0e-2, "weight_decay": 0.0, "max_grad_norm": 1.0e-9}

        _, records = _trained(tmp_path / "run", optimizer=optimizer)

        assert [record.clipped_steps for record in records] == [6, 6]

    def test_a_high_norm_clips_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        optimizer = {"head_lr": 1.0e-2, "weight_decay": 0.0, "max_grad_norm": 1.0e9}

        _, records = _trained(tmp_path / "run", optimizer=optimizer)

        assert [record.clipped_steps for record in records] == [0, 0]

    def test_an_undrawn_source_has_test_but_no_train_loss(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        sources = [
            {"game": "mtg", "positives": "teacher_neighbours", "weight": 0},
            {"game": "mtg", "positives": "decks", "weight": 1},
        ]

        _, records = _trained(tmp_path / "run", sources=sources)

        for record in records:
            assert list(record.train_loss_by_source) == ["mtg.decks"]
            assert list(record.test_loss_by_source) == _NAMES


def _raising_on_sync(method: Any) -> Any:
    """method, run under torch.cuda.set_sync_debug_mode("error")."""

    def guarded(*args: Any) -> Any:
        torch.cuda.set_sync_debug_mode("error")
        try:
            return method(*args)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    return guarded


class _CudaFakeTextEncoder(FakeTextEncoder):
    """FakeTextEncoder whose output sits on the GPU, as a real encoder's
    does once the model is moved there."""

    def encode(self, texts: list[str]) -> TokenEncoding:
        encoding = super().encode(texts)
        return TokenEncoding(
            encoding.hidden_states.cuda(), encoding.attention_mask.cuda()
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_trains_on_cuda_without_a_sync_in_a_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    patch_run(monkeypatch)
    monkeypatch.setattr(
        model_building, "load_text_encoder", lambda *_: _CudaFakeTextEncoder()
    )
    # Any implicit device sync in a step or its bookkeeping (rule 1) raises
    for owner, name in ((ResidentTrainer, "_step"), (_RoundTally, "add")):
        monkeypatch.setattr(owner, name, _raising_on_sync(getattr(owner, name)))
    run_directory = tmp_path / "run"

    run, records = _trained(run_directory, device="cuda")

    head = run.model.card_pipeline.embedding_head
    assert next(head.parameters()).device.type == "cuda"
    assert [record.steps for record in records] == [6, 12]
    timing = (run_directory / TIMING_FILE).read_text().splitlines()
    stream_column = timing[0].split(",").index("gpu_stream_ms_per_step")
    assert all(line.split(",")[stream_column] for line in timing[1:])


class TestRoundTally:
    def test_sums_read_to_exact_means(self) -> None:
        tally = _RoundTally(["a", "b", "c"], torch.device("cpu"))
        steps = [
            (0, 2.0, 4.0, True, 0.1),
            (0, 4.0, 4.0, False, 0.2),
            (2, 3.0, 0.0, True, 0.3),  # zero baseline: counts as ratio 1
        ]
        for index, loss, baseline, clipped, rate in steps:
            value = LossValue(torch.tensor(loss), torch.tensor(baseline))
            tally.add(index, value, torch.tensor(clipped), rate)

        totals = tally.finish()

        assert totals.train_loss_by_source == {
            "a": SourceLoss(3.0, 4.0),
            "c": SourceLoss(3.0, 0.0),
        }
        assert totals.normalized_train_loss == pytest.approx((0.5 + 1.0 + 1.0) / 3)
        assert totals.clipped_steps == 2
        assert totals.learning_rate == pytest.approx(0.3)

    def test_record_adds_the_test_losses(self) -> None:
        totals = _RoundTally(["a"], torch.device("cpu")).finish()
        test = {"a": SourceLoss(1.0, 2.0)}

        record = totals.record(4, 50, test)

        assert (record.round_index, record.steps) == (4, 50)
        assert record.test_loss_by_source == test
        assert record.train_loss_by_source == {}
        assert record.normalized_train_loss == 0.0


class TestRoundRecords:
    def test_normalized_is_none_for_a_zero_baseline(self) -> None:
        assert SourceLoss(2.0, 4.0).normalized == 0.5
        assert SourceLoss(2.0, 0.0).normalized is None

    def test_round_rows_one_per_test_source(self) -> None:
        record = RoundRecord(
            round_index=3,
            steps=40,
            seconds=1.0,
            learning_rate=0.1,
            train_loss_by_source={},
            normalized_train_loss=0.9,
            test_loss_by_source={"mtg.decks": SourceLoss(1.0, 2.0)},
            clipped_steps=0,
        )

        (row,) = record.round_rows(12.5)

        assert (row.phase, row.round_index, row.step) == (RESIDENT_PHASE, 3, 40)
        assert (row.dojo, row.test_loss, row.normalized_test_loss) == (
            "resident.mtg.decks",
            1.0,
            0.5,
        )
        assert (row.elapsed_seconds, row.status, row.quarantined) == (
            12.5,
            DojoStatus.ACTIVE,
            False,
        )

    def test_round_directory_name(self) -> None:
        assert round_directory_name(7) == "round0007"


class TestScriptSteps:
    def test_create_run_directory_writes_a_config_that_parses_back(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        run = _run(tmp_path / "run")

        create_run_directory(run.config, run.config.model, run.document)

        copy_path = run.config.run_directory / CONFIG_COPY_NAME
        reparsed = parse_resident_config(yaml.safe_load(copy_path.read_text()))
        assert [source.name for source in reparsed.sources] == _NAMES
        assert reparsed.model == run.config.model

    def test_log_structure_counts_one_line_per_source_and_split(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        patch_run(monkeypatch)
        structures = assemble_structures(run_context(run_document(tmp_path)))

        with caplog.at_level(logging.INFO):
            log_structure_counts(structures)

        lines = [record.getMessage() for record in caplog.records]
        assert len(lines) == 4
        assert lines[0].startswith("mtg.teacher_neighbours train: ")
        assert lines[3].startswith("mtg.decks test: ")
