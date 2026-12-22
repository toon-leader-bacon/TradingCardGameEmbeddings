"""Teacher neighbour tables, their source, the star layout, teacher-KL,
misfits, and their specs and parsers."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from src.dojos.loss.teacher_kl import teacher_kl, uniform_kl_baseline
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    MisfitPositivesSpec,
    NeighbourLoss,
    TeacherNeighbourPositivesSpec,
)
from src.dojos.resident.contrastive.neighbour_tables import (
    NeighbourTables,
    neighbour_stamp_of,
    neighbour_tables_of,
)
from src.dojos.resident.contrastive.pair_objectives import (
    InfoNceObjective,
    KlTask,
    PairMasks,
    TeacherKlObjective,
)
from src.dojos.resident.contrastive.contrastive_style import ContrastivePassPart
from src.dojos.resident.contrastive.positive_source import HostBlock, PositiveLayout
from src.dojos.resident.contrastive.single_card_style import SingleCardStyle
from src.dojos.resident.contrastive.teacher_neighbour_positives import (
    NeighbourSlicer,
    NeighbourTensors,
    TeacherNeighbourPositives,
)
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.head_reset_policy import NeverReset
from src.dojos.resident.example_order import example_order, slice_ids
from src.dojos.resident.stage_tier import DojoPart, ExampleSlice, StageTier
from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.resident_dojo_parsing import parse_dojo_specs
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from tests.dojos.resident.contrastive.contrastive_fakes import (
    OWN_TIER_ROWS,
    build_context,
    contrastive_step,
)
from tests.dojos.resident.contrastive.teacher_fakes import (
    FakeTeacherShelf,
    teacher_of,
    views_of,
)
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT
from src.utils.task_staging import DirectTaskCopier

_COPIES = DirectTaskCopier(torch.device("cpu"))

# Rows each split may see as neighbours (visible tiers under HOLDOUT)
VISIBLE = {
    Split.TRAIN: set(OWN_TIER_ROWS[Split.TRAIN]),
    Split.VALIDATION: set(OWN_TIER_ROWS[Split.TRAIN] + OWN_TIER_ROWS[Split.VALIDATION]),
}


def _context(tmp_path: Path, **teachers_kwargs: bool) -> DojoBuildContext:
    """build_context with a teacher named ppmi over its MTG cards."""
    context = build_context(tmp_path)
    teacher = teacher_of(context.card_snapshots[GameId.MTG])
    shelf = FakeTeacherShelf({"ppmi": views_of(teacher, **teachers_kwargs)})
    return dataclasses.replace(context, teachers=shelf)


def _tables(tmp_path: Path, covered_only: bool = False, k: int = 2) -> NeighbourTables:
    cards = build_context(tmp_path).card_snapshots[GameId.MTG]
    return neighbour_tables_of(
        views_of(teacher_of(cards, zero_rows=(9,))), cards, HOLDOUT, k - 1, covered_only
    )


def _spec(**changes: object) -> ContrastiveDojoSpec:
    fields: dict[str, object] = {
        "name": "teacher.mtg",
        "game": GameId.MTG,
        "augmentation": None,
        "head_reset": NeverReset(),
        "positives": TeacherNeighbourPositivesSpec("ppmi"),
    }
    fields.update(changes)
    return ContrastiveDojoSpec(**fields)  # type: ignore[arg-type]


class TestNeighbourTables:
    def test_anchors_are_own_tier_and_neighbours_visible(self, tmp_path: Path) -> None:
        tables = _tables(tmp_path)
        for split in (Split.TRAIN, Split.VALIDATION):
            lists = tables.lists[split]
            assert set(lists.anchors.tolist()) == set(OWN_TIER_ROWS[split])
            assert set(lists.members.tolist()) <= VISIBLE[split]
            for anchor, start, stop in zip(
                lists.anchors, lists.offsets[:-1], lists.offsets[1:]
            ):
                members = lists.members[start:stop].tolist()
                assert anchor not in members and len(set(members)) == len(members)

    def test_a_split_without_a_view_has_no_anchor(self, tmp_path: Path) -> None:
        tables = _tables(tmp_path)
        assert len(tables.lists[Split.TEST].anchors) == 0
        assert tables.lists[Split.TEST].max_neighbours == 0

    def test_covered_only_drops_zero_vectors_and_keeps_targets(
        self, tmp_path: Path
    ) -> None:
        tables = _tables(tmp_path, covered_only=True)
        train = tables.lists[Split.TRAIN]
        assert 9 not in train.anchors.tolist() and 9 not in train.members.tolist()
        assert tables.targets is not None
        assert tables.targets[Split.TRAIN].shape == (13, 4)
        assert not tables.targets[Split.TRAIN][9].any()
        assert tables.targets[Split.TEST].shape == (0, 4)

    def test_anchors_without_k_minus_1_neighbours_are_dropped(
        self, tmp_path: Path
    ) -> None:
        # TRAIN sees four cards, so each anchor has at most three neighbours
        assert len(_tables(tmp_path, k=4).lists[Split.TRAIN].anchors) == 4
        assert len(_tables(tmp_path, k=5).lists[Split.TRAIN].anchors) == 0

    def test_weights_are_floored_cosines(self, tmp_path: Path) -> None:
        weights = _tables(tmp_path).lists[Split.VALIDATION].weights
        assert weights.dtype == np.float32 and (weights >= 1e-6).all()

    def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        tables = _tables(tmp_path, covered_only=True)
        tables.save(tmp_path / "table")
        loaded = NeighbourTables.load(tmp_path / "table")
        for split in Split:
            for field in ("anchors", "offsets", "members", "weights"):
                assert np.array_equal(
                    getattr(loaded.lists[split], field),
                    getattr(tables.lists[split], field),
                )
        assert loaded.targets is not None and tables.targets is not None
        assert np.array_equal(loaded.targets[Split.TRAIN], tables.targets[Split.TRAIN])

    def test_a_file_of_another_layout_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "table"
        with path.open("wb") as file:
            np.savez(file, other=np.zeros(1))
        with pytest.raises(ValueError, match="train.anchors"):
            NeighbourTables.load(path)

    def test_the_stamp_names_each_view(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG]
        one = neighbour_stamp_of(views_of(teacher_of(cards)), cards, HOLDOUT, "{}")
        refit = teacher_of(cards, fit_digest="other")
        other = neighbour_stamp_of(views_of(refit), cards, HOLDOUT, "{}")
        assert one.changed_fields(other) == ("source_version",)
        assert one.card_snapshots == {GameId.MTG: cards.stamp}

    def test_a_teacher_on_another_card_snapshot_is_refused(
        self, tmp_path: Path
    ) -> None:
        context = build_context(tmp_path)
        cards = context.card_snapshots[GameId.MTG]
        other = context.card_snapshots[GameId.GUNDAM]
        with pytest.raises(ValueError, match="mtg teacher"):
            neighbour_tables_of(views_of(teacher_of(cards)), other, HOLDOUT, 1, False)

    def test_a_missing_train_view_is_refused(self, tmp_path: Path) -> None:
        cards = build_context(tmp_path).card_snapshots[GameId.MTG]
        teachers = {Split.VALIDATION: teacher_of(cards)}
        with pytest.raises(ValueError, match="TRAIN view"):
            neighbour_tables_of(teachers, cards, HOLDOUT, 1, False)


def _block(
    source: TeacherNeighbourPositives, split: Split, count: int, seed: int = 0
) -> HostBlock:
    """count host block rows of split's resident anchors, drawn uniformly
    with replacement (as a cursor draws)."""
    generator = np.random.default_rng(seed)
    resident = source.resident_ids(split)
    if resident is None:
        resident = np.arange(source.example_count(split))
    ids = resident[generator.integers(0, len(resident), count)]
    return source.host_positives().block_of(split, ids, generator)


class TestTeacherNeighbourPositives:
    def _source(
        self, tmp_path: Path, k: int = 3, covered_only: bool = False, **knobs: bool
    ) -> TeacherNeighbourPositives:
        settings = {"weighted_draw": False, "weighted_positives": False, **knobs}
        return TeacherNeighbourPositives(
            GameId.MTG,
            _tables(tmp_path, covered_only=covered_only, k=k),
            13,
            k,
            torch.device("cpu"),
            **settings,
        )

    def test_a_block_row_is_an_anchor_and_distinct_neighbours(
        self, tmp_path: Path
    ) -> None:
        source = self._source(tmp_path)
        rows = _block(source, Split.VALIDATION, 64).rows
        assert rows.shape == (64, 3)
        assert set(rows[:, 0].tolist()) <= set(OWN_TIER_ROWS[Split.VALIDATION])
        for row in rows.tolist():
            assert len(set(row)) == 3 and set(row[1:]) <= VISIBLE[Split.VALIDATION]

    def test_a_train_slice_draws_only_its_anchors(self, tmp_path: Path) -> None:
        tables = _tables(tmp_path, k=3)
        source = TeacherNeighbourPositives(
            GameId.MTG,
            tables,
            13,
            3,
            torch.device("cpu"),
            weighted_draw=False,
            weighted_positives=False,
        )
        whole = source.example_count(Split.TRAIN)
        cut = ExampleSlice(0, max(1, whole // 2))
        kept = set(
            tables.lists[Split.TRAIN]
            .anchors[slice_ids(example_order(Split.TRAIN, whole), cut)]
            .tolist()
        )

        source.move_to(
            StageTier.DEVICE, frozenset(DojoPart), {DojoPart.TRAIN_TABLES: cut}
        )
        rows = _block(source, Split.TRAIN, 64).rows

        assert source.example_count(Split.TRAIN) == whole
        assert set(rows[:, 0].tolist()) <= kept
        assert (
            source.slice_bytes(DojoPart.TRAIN_TABLES, cut)
            <= source.footprint().train_table_bytes
        )

    def test_weighted_positives_put_the_anchor_at_one(self, tmp_path: Path) -> None:
        source = self._source(tmp_path, weighted_positives=True)
        block = _block(source, Split.TRAIN, 8)
        assert block.weights is not None and block.weights.shape == (8, 3)
        assert (block.weights[:, 0] == 1).all()
        assert source.device_targets(Split.TRAIN) is None

    def test_weighted_draw_favours_heavy_neighbours(self, tmp_path: Path) -> None:
        source = self._source(tmp_path, k=2, weighted_draw=True)
        tables = _tables(tmp_path)
        lists = tables.lists[Split.VALIDATION]
        rows = _block(source, Split.VALIDATION, 20000).rows
        anchor = int(lists.anchors[0])
        members = lists.members[lists.offsets[0] : lists.offsets[1]]
        weights = lists.weights[lists.offsets[0] : lists.offsets[1]]
        picked = rows[rows[:, 0] == anchor, 1].tolist()
        heaviest, lightest = members[np.argmax(weights)], members[np.argmin(weights)]
        assert picked.count(int(heaviest)) > picked.count(int(lightest))

    def test_targets_are_each_rows_teacher_vector(self, tmp_path: Path) -> None:
        source = self._source(tmp_path, covered_only=True)
        tables = _tables(tmp_path, covered_only=True)
        targets = source.device_targets(Split.TRAIN)
        assert targets is not None and tables.targets is not None
        assert torch.equal(targets, torch.from_numpy(tables.targets[Split.TRAIN]))

    def test_coverage_is_anchors_and_neighbours(self, tmp_path: Path) -> None:
        used = self._source(tmp_path).card_rows_used(Split.TRAIN)
        assert set(np.flatnonzero(used).tolist()) == VISIBLE[Split.TRAIN]

    def test_tables_for_another_k_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="another k"):
            TeacherNeighbourPositives(
                GameId.MTG,
                _tables(tmp_path, k=2),
                13,
                5,
                torch.device("cpu"),
                weighted_draw=False,
                weighted_positives=False,
            )

    def test_draws_are_reproducible(self, tmp_path: Path) -> None:
        source = self._source(tmp_path, weighted_draw=True)
        first = _block(source, Split.TRAIN, 16, seed=3).rows
        assert np.array_equal(first, _block(source, Split.TRAIN, 16, seed=3).rows)


class TestStarLayout:
    def test_only_anchor_neighbour_pairs_are_positive(self, tmp_path: Path) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        style = SingleCardStyle(chunks, PositiveLayout.STAR, InfoNceObjective())
        weights = np.array([[1.0, 0.5, 0.25]], dtype=np.float32)
        order = ContrastivePassPart(np.arange(1), np.array([[3, 9, 10]]), weights)
        masks: PairMasks = style.device_task(order, 4, None, _COPIES)
        assert masks.positives[0].tolist() == [0.0, 0.5, 0.25, 0.0]
        assert masks.positives[1].tolist() == [0.5, 0.0, 0.0, 0.0]
        # neighbour-neighbour and padding pairs are ignored
        assert bool(masks.ignored[1, 2]) and bool(masks.ignored[2, 1])
        assert bool(masks.ignored[3].all()) and bool(masks.ignored[:, 3].all())

    def test_cliques_keep_every_pair_positive(self, tmp_path: Path) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        style = SingleCardStyle(chunks, PositiveLayout.CLIQUE, InfoNceObjective())
        order = ContrastivePassPart(np.arange(1), np.array([[3, 9, 10]]))
        masks: PairMasks = style.device_task(order, 3, None, _COPIES)
        assert masks.positives.tolist() == [[0, 1, 1], [1, 0, 1], [1, 1, 0]]


class TestTeacherKl:
    def test_a_student_matching_the_teacher_scores_zero(self) -> None:
        targets = torch.randn(6, 4, generator=torch.Generator().manual_seed(0))
        compared = ~torch.eye(6, dtype=torch.bool)
        assert float(teacher_kl(targets, targets, compared, 0.5)) == pytest.approx(
            0.0, abs=1e-6
        )

    def test_a_uniform_student_scores_the_baseline(self) -> None:
        targets = torch.randn(6, 4, generator=torch.Generator().manual_seed(0))
        compared = ~torch.eye(6, dtype=torch.bool)
        uniform = torch.ones(6, 4)
        loss = teacher_kl(uniform, targets, compared, 0.5)
        assert float(loss) == pytest.approx(
            float(uniform_kl_baseline(targets, compared, 0.5)), rel=1e-5
        )

    def test_rows_without_comparisons_give_no_nan(self) -> None:
        embeddings = torch.randn(3, 4, requires_grad=True)
        compared = torch.zeros(3, 3, dtype=torch.bool)
        loss = teacher_kl(embeddings, torch.randn(3, 4), compared, 0.1)
        loss.backward()
        assert float(loss.detach()) == 0.0
        assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()

    def test_the_objective_compares_present_rows_of_other_cards(
        self, tmp_path: Path
    ) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        style = SingleCardStyle(chunks, PositiveLayout.STAR, TeacherKlObjective())
        order = ContrastivePassPart(np.arange(2), np.array([[3, 9], [3, 10]]))
        task: KlTask = style.device_task(order, 5, torch.ones(13, 4), _COPIES)
        assert task.targets.shape == (5, 4) and not task.targets[4].any()
        assert not bool(task.compared[0, 2])  # the same card twice
        assert bool(task.compared[0, 1]) and not bool(task.compared[0, 4])

    def test_the_objective_needs_targets(self, tmp_path: Path) -> None:
        chunks = build_context(tmp_path).tables.chunks_of(GameId.MTG)
        style = SingleCardStyle(chunks, PositiveLayout.STAR, TeacherKlObjective())
        with pytest.raises(ValueError, match="targets"):
            style.device_task(
                ContrastivePassPart(np.arange(1), np.array([[3, 9]])), 2, None, _COPIES
            )


class TestSpecs:
    def test_a_teacher_neighbour_dojo_builds_and_stores_its_tables(
        self, tmp_path: Path
    ) -> None:
        context = _context(tmp_path)
        dojo = _spec().built(context)
        assert dojo.example_count(Split.TRAIN) == 4
        assert dojo.deck_sources() == frozenset()
        step = contrastive_step(dojo, Split.TRAIN, 4, 16)
        loss = dojo.task_loss(torch.randn(16, 8), step.task)
        assert torch.isfinite(loss.value) and float(loss.baseline) > 0
        entry = tmp_path / "tables" / "neighbours.ppmi.mtg.k2"
        assert (entry / "stamp.json").exists()

    def test_teacher_kl_trains_on_covered_rows(self, tmp_path: Path) -> None:
        positives = TeacherNeighbourPositivesSpec("ppmi", NeighbourLoss.KL)
        dojo = _spec(positives=positives).built(_context(tmp_path))
        step = contrastive_step(dojo, Split.TRAIN, 4, 8)
        assert isinstance(step.task, KlTask)
        assert torch.isfinite(dojo.task_loss(torch.randn(8, 8), step.task).value)
        assert (tmp_path / "tables" / "neighbours.ppmi.mtg.k2.covered").exists()

    def test_kl_with_weighted_positives_is_refused(self) -> None:
        with pytest.raises(ValueError, match="info_nce only"):
            TeacherNeighbourPositivesSpec(
                "ppmi", NeighbourLoss.KL, weighted_positives=True
            )

    def test_a_run_without_teachers_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="teachers: section"):
            _spec().built(build_context(tmp_path))

    def test_a_test_view_gives_test_anchors(self, tmp_path: Path) -> None:
        dojo = _spec().built(_context(tmp_path, test=True))
        assert dojo.example_count(Split.TEST) == len(OWN_TIER_ROWS[Split.TEST])

    def test_misfits_leave_out_covered_rows(self, tmp_path: Path) -> None:
        context = build_context(tmp_path)
        covered = np.zeros(13, dtype=bool)
        covered[[3, 9]] = True
        derived = dataclasses.replace(
            context,
            covered_rows={GameId.MTG: {split: covered for split in Split}},
        )
        spec = _spec(name="misfits.mtg", positives=MisfitPositivesSpec("jitter"))
        assert spec.derived
        dojo = spec.built(derived)
        assert dojo.example_count(Split.TRAIN) == 2
        assert not dojo.card_rows_used(Split.TRAIN)[GameId.MTG].any()

    def test_misfits_need_covered_rows(self, tmp_path: Path) -> None:
        spec = _spec(name="misfits.mtg", positives=MisfitPositivesSpec("jitter"))
        with pytest.raises(ValueError, match="covered_rows"):
            spec.built(build_context(tmp_path))

    def test_misfit_variants_that_draw_nothing_are_refused(
        self, tmp_path: Path
    ) -> None:
        context = dataclasses.replace(build_context(tmp_path), covered_rows={})
        spec = _spec(name="misfits.mtg", positives=MisfitPositivesSpec("plain"))
        with pytest.raises(ValueError, match="draws nothing random"):
            spec.built(context)


class TestParsing:
    def test_both_kinds_parse(self) -> None:
        entries = [
            {
                "name": "teacher.mtg",
                "kind": "teacher_neighbours.single_card",
                "game": "mtg",
                "teacher": "ppmi",
                "loss": "kl",
                "weighted_draw": True,
            },
            {
                "name": "misfits.mtg",
                "kind": "misfits.single_card",
                "game": "mtg",
                "variants": "jitter",
            },
        ]
        sections = [
            ConfigSection(entry, f"dojos.{i}") for i, entry in enumerate(entries)
        ]
        teacher, misfits = parse_dojo_specs(sections, RESIDENT_DOJO_KINDS)
        assert isinstance(teacher, ContrastiveDojoSpec)
        assert teacher.positives == TeacherNeighbourPositivesSpec(
            "ppmi", NeighbourLoss.KL, weighted_draw=True
        )
        assert misfits.derived and not teacher.derived

    def test_a_bad_loss_names_the_entry(self) -> None:
        entry = {
            "name": "teacher.mtg",
            "kind": "teacher_neighbours.single_card",
            "game": "mtg",
            "teacher": "ppmi",
            "loss": "mse",
        }
        with pytest.raises(ValueError, match="dojos.0"):
            parse_dojo_specs([ConfigSection(entry, "dojos.0")], RESIDENT_DOJO_KINDS)


class TestNeighbourSlicer:
    def _tensors(self) -> NeighbourTensors:
        # Anchors 10, 11, 12 with lists [1, 2], [], [3]
        return NeighbourTensors(
            anchors=torch.tensor([10, 11, 12]),
            offsets=torch.tensor([0, 2, 2, 3]),
            members=torch.tensor([1, 2, 3]),
            weights=torch.tensor([0.5, 0.25, 1.0]),
            targets=torch.zeros(4, 2),
        )

    def test_anchors_keep_their_lists(self) -> None:
        tensors = self._tensors()

        sliced = NeighbourSlicer().sliced(tensors, torch.tensor([0, 2]))

        assert sliced.anchors.tolist() == [10, 12]
        assert sliced.offsets.tolist() == [0, 2, 3]
        assert sliced.members.tolist() == [1, 2, 3]
        assert sliced.weights.tolist() == [0.5, 0.25, 1.0]
        assert sliced.targets is tensors.targets
        one = NeighbourSlicer().sliced(tensors, torch.tensor([2]))
        assert one.members.tolist() == [3] and one.offsets.tolist() == [0, 1]

    def test_bytes_and_count_come_from_shapes(self) -> None:
        tensors = self._tensors()
        sliced = NeighbourSlicer().sliced(tensors, torch.tensor([0, 1]))

        expected = sum(
            value.numel() * value.element_size()
            for value in sliced
            if value is not None
        )
        assert NeighbourSlicer().sliced_bytes(tensors, torch.tensor([0, 1])) == expected
        assert NeighbourSlicer().example_count(tensors) == 3

    def test_ragged_tables_are_refused(self) -> None:
        bad = self._tensors()._replace(offsets=torch.tensor([0, 2, 3]))
        with pytest.raises(ValueError, match="offsets"):
            NeighbourSlicer().require_shaped(bad)
