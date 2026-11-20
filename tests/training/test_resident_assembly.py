import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from src.schema.splits import Split
from src.training.resident_training import assembly
from src.training.resident_training.assembly import (
    StructureCount,
    assemble_sources,
    assemble_structures,
    structure_counts,
)
from src.training.resident_training.batch_source import GroupSource
from src.training.resident_training.losses import InfoNceLoss, TeacherKlLoss
from src.training.resident_training.positive_kinds import teacher_neighbours
from src.training.resident_training.positive_kinds.decks import DeckStructures
from src.training.resident_training.positive_kinds.teacher_neighbours import (
    NeighbourStructures,
)
from src.training.resident_training.sampling import DeckSampler, NeighbourSampler
from tests.training.resident_runs import (
    FakeShelf,
    patch_run,
    run_context,
    run_document,
)
from tests.training.resident_structures import teacher_of

_KL_POSITIVES = {"teacher_neighbours": {"loss": "teacher_kl"}}


def _sampler(k: int) -> dict[str, int]:
    return {"groups_per_batch": 4, "cards_per_group": k}


class TestAssembleStructures:
    def test_one_item_per_source_in_config_order_before_any_x(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        builds = patch_run(monkeypatch)

        structures = assemble_structures(run_context(run_document(tmp_path)))

        neighbours, decks = structures.structures
        assert isinstance(neighbours, NeighbourStructures)
        assert isinstance(decks, DeckStructures)
        assert neighbours.targets is None
        assert builds.calls == 0

    def test_counts_report_each_source_and_split(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)

        counts = structure_counts(
            assemble_structures(run_context(run_document(tmp_path)))
        )

        assert [(count.source, count.split) for count in counts] == [
            ("mtg.teacher_neighbours", Split.TRAIN),
            ("mtg.teacher_neighbours", Split.TEST),
            ("mtg.decks", Split.TRAIN),
            ("mtg.decks", Split.TEST),
        ]
        assert all(count.kept > 0 for count in counts)
        # A star counts its anchor: at most the teacher's 6 neighbours + 1
        assert all(2 <= count.max_cards_per_group <= 7 for count in counts[:2])
        assert all(2 <= count.max_cards_per_group <= 8 for count in counts[2:])

    def test_a_larger_k_drops_more(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)

        def counts_at(k: int) -> list[StructureCount]:
            document = run_document(tmp_path, sampler=_sampler(k))
            return structure_counts(assemble_structures(run_context(document)))

        small, large = counts_at(2), counts_at(5)

        for low, high in zip(small, large):
            assert high.dropped >= low.dropped
            assert high.kept + high.dropped == low.kept + low.dropped
        assert sum(c.dropped for c in large) > sum(c.dropped for c in small)

    def test_teacher_kl_builds_covered_lists_and_targets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        document = run_document(tmp_path, positives=_KL_POSITIVES)

        item = assemble_structures(run_context(document)).structures[0]

        assert isinstance(item, NeighbourStructures)
        assert item.train.covered_only and item.test.covered_only
        assert item.targets is not None
        assert set(item.targets) == {Split.TRAIN, Split.TEST}

    def test_a_mismatched_teacher_is_refused_with_the_source_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)

        def unstamped(
            game: Any, shelf: Any, holdout: Any, views: Any, path: Any
        ) -> Any:
            rows = assembly.card_rows_of(cast(FakeShelf, shelf).snapshot, holdout)
            teacher = teacher_of(rows, [1, 2], [[1.0], [1.0]], [[(1, 0.5)], [(0, 0.5)]])
            return {Split.TRAIN: teacher, Split.TEST: teacher}

        monkeypatch.setattr(teacher_neighbours, "teachers_for", unstamped)

        with pytest.raises(ValueError, match="mtg.teacher_neighbours: the teacher"):
            assemble_structures(run_context(run_document(tmp_path)))


class TestStructureInvariants:
    def test_kl_refuses_lists_that_are_not_covered_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        info = assemble_structures(run_context(run_document(tmp_path))).structures[0]
        kl = assemble_structures(
            run_context(run_document(tmp_path, positives=_KL_POSITIVES))
        ).structures[0]
        assert isinstance(info, NeighbourStructures)
        assert isinstance(kl, NeighbourStructures)

        with pytest.raises(ValueError, match="needs covered-only neighbour lists"):
            dataclasses.replace(kl, train=info.train)

    def test_kl_refuses_missing_targets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        document = run_document(tmp_path, positives=_KL_POSITIVES)
        kl = assemble_structures(run_context(document)).structures[0]
        assert isinstance(kl, NeighbourStructures)

        with pytest.raises(ValueError, match="needs TRAIN and TEST target tables"):
            dataclasses.replace(kl, targets=None)

    def test_info_nce_refuses_targets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        info = assemble_structures(run_context(run_document(tmp_path))).structures[0]
        kl = assemble_structures(
            run_context(run_document(tmp_path, positives=_KL_POSITIVES))
        ).structures[0]
        assert isinstance(info, NeighbourStructures)
        assert isinstance(kl, NeighbourStructures)

        with pytest.raises(ValueError, match="InfoNCE takes no target tables"):
            dataclasses.replace(info, targets=kl.targets)

    def test_deck_structures_refuse_a_neighbour_source(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        neighbours, decks = assemble_structures(
            run_context(run_document(tmp_path))
        ).structures
        assert isinstance(decks, DeckStructures)

        with pytest.raises(ValueError, match="not a deck source"):
            dataclasses.replace(decks, source=neighbours.source)

    def test_splits_must_be_train_then_test(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        decks = assemble_structures(run_context(run_document(tmp_path))).structures[1]
        assert isinstance(decks, DeckStructures)

        with pytest.raises(ValueError, match="mtg.decks: want TRAIN and TEST"):
            dataclasses.replace(decks, train=decks.test, test=decks.train)


class TestAssembleSources:
    def test_mixed_sources_share_one_x_built_once(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        builds = patch_run(monkeypatch)
        context = run_context(run_document(tmp_path))

        neighbours, decks = assemble_sources(context, assemble_structures(context))

        assert builds.calls == 1
        assert isinstance(neighbours, GroupSource)
        assert isinstance(decks, GroupSource)
        assert neighbours.tensors.inputs is decks.tensors.inputs
        assert (neighbours.name, neighbours.weight) == ("mtg.teacher_neighbours", 1.0)
        assert (decks.name, decks.weight) == ("mtg.decks", 3.0)

    def test_each_kind_gets_its_sampler_and_loss(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        info = run_context(run_document(tmp_path))
        kl = run_context(run_document(tmp_path, positives=_KL_POSITIVES))

        info_neighbours, decks = assemble_sources(info, assemble_structures(info))
        kl_neighbours, _ = assemble_sources(kl, assemble_structures(kl))

        assert isinstance(decks, GroupSource)
        assert isinstance(decks.sampler, DeckSampler)
        assert isinstance(decks.batch_loss, InfoNceLoss)
        assert isinstance(info_neighbours, GroupSource)
        assert isinstance(info_neighbours.sampler, NeighbourSampler)
        assert isinstance(info_neighbours.batch_loss, InfoNceLoss)
        assert isinstance(kl_neighbours, GroupSource)
        assert isinstance(kl_neighbours.batch_loss, TeacherKlLoss)

    def test_an_empty_split_is_refused_by_name_before_x(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        builds = patch_run(monkeypatch)
        context = run_context(run_document(tmp_path))
        cast(FakeShelf, context.shelf).deck_splits = [Split.TRAIN] * 12
        structures = assemble_structures(context)

        with pytest.raises(ValueError, match="mtg.decks: the test structures"):
            assemble_sources(context, structures)
        assert builds.calls == 0

    def test_draws_score_on_both_splits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path, positives=_KL_POSITIVES))
        sources = assemble_sources(context, assemble_structures(context))
        head = context.model.card_pipeline.embedding_head
        generator = torch.Generator().manual_seed(0)

        for source in sources:
            for split in (Split.TRAIN, Split.TEST):
                batch = source.draw(split, generator)
                value = source.loss(head(source.features_of(batch).float()), batch)
                assert bool(value.loss.isfinite()) and float(value.baseline) > 0
