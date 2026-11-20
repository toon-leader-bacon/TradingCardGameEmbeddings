import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.teacher.teacher_settings import TeacherViews
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.assembly import (
    AssemblyContext,
    assemble_structures,
)
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.positive_groups import DeckGroups
from src.training.resident_training.positive_kinds import decks
from src.training.resident_training.positive_kinds.decks import (
    DeckPositives,
    DeckStructures,
    parse_deck_positives,
)
from src.training.resident_training.positive_kinds.positive_kind import (
    DerivedKind,
    GameCoverage,
    KindBuildContext,
    KindParseContext,
    SourceSpec,
    coverage_of,
)
from src.training.resident_training.positive_kinds.registry import (
    KIND_PARSERS,
    kind_parser_of,
)
from src.training.resident_training.positive_kinds.teacher_neighbours import (
    NeighbourStructures,
)
from src.training.resident_training.sampling import SamplerSpec
from src.training.resident_training.variants.variant_parsing import parse_variant_spec
from tests.training.resident_fixtures import HOLDOUT
from tests.training.resident_runs import patch_run, run_context, run_document
from tests.training.resident_structures import deck_groups, rows_of

_ROWS = rows_of(10)


def _deck_item(
    train: list[list[int]], test: list[list[int]], rows: CardRows = _ROWS
) -> DeckStructures:
    source = SourceSpec(GameId.MTG, DeckPositives(), 1.0, Path("decks.db"))
    return DeckStructures(
        source,
        deck_groups(rows, Split.TRAIN, train),
        deck_groups(rows, Split.TEST, test),
    )


class TestRegistry:
    def test_known_names_give_their_parser(self) -> None:
        parser = kind_parser_of("decks", "config.sources.0.positives")

        assert parser is decks.parse_deck_positives
        assert set(KIND_PARSERS) == {
            "decks",
            "teacher_neighbours",
            "self_pairs",
            "misfits",
        }

    def test_an_unknown_name_is_refused_in_the_registry_format(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"config.positives is 'pairs', want one of "
            r"\['decks', 'misfits', 'self_pairs', 'teacher_neighbours'\]",
        ):
            kind_parser_of("pairs", "config.positives")

    def test_the_decks_parser_refuses_any_setting(self) -> None:
        section = ConfigSection({"staples": 1}, "config.positives.decks")

        with pytest.raises(ValueError, match="config.positives.decks.staples"):
            parse_deck_positives(section, _parse_context_unused())


class TestCoverage:
    def test_the_union_of_every_structure_per_split(self) -> None:
        first = _deck_item(train=[[1, 2]], test=[[5, 6]])
        second = _deck_item(train=[[2, 3]], test=[[6, 7]])

        coverage = coverage_of(_ROWS, [first, second])

        assert np.flatnonzero(coverage.covered(Split.TRAIN)).tolist() == [1, 2, 3]
        assert np.flatnonzero(coverage.covered(Split.TEST)).tolist() == [5, 6, 7]

    def test_no_structure_covers_nothing(self) -> None:
        coverage = coverage_of(_ROWS, [])

        for split in (Split.TRAIN, Split.TEST):
            assert not coverage.covered(split).any()
            assert coverage.covered(split).shape == (_ROWS.count,)

    def test_structures_of_other_rows_are_refused(self) -> None:
        other = _deck_item(train=[[1, 2]], test=[[3, 4]], rows=rows_of(12))

        with pytest.raises(ValueError, match="mtg.decks's structures"):
            coverage_of(_ROWS, [other])

    def test_masks_are_owned_read_only_copies(self) -> None:
        mask = np.zeros(_ROWS.count, dtype=bool)
        coverage = GameCoverage(_ROWS, {Split.TRAIN: mask, Split.TEST: mask})

        mask[1] = True

        assert not coverage.covered(Split.TRAIN)[1]
        with pytest.raises(ValueError):
            coverage.covered(Split.TRAIN)[1] = True

    def test_validation_is_not_kept(self) -> None:
        coverage = coverage_of(_ROWS, [])

        with pytest.raises(ValueError, match="TRAIN and TEST"):
            coverage.covered(Split.VALIDATION)

    def test_both_splits_are_required(self) -> None:
        mask = np.zeros(_ROWS.count, dtype=bool)

        with pytest.raises(ValueError, match="must hold TRAIN and TEST"):
            GameCoverage(_ROWS, {Split.TRAIN: mask})

    def test_a_mask_of_the_wrong_shape_is_refused(self) -> None:
        short = np.zeros(3, dtype=bool)

        with pytest.raises(ValueError, match="coverage must be bool"):
            GameCoverage(_ROWS, {Split.TRAIN: short, Split.TEST: short})


class TestCoveredRows:
    def test_validation_has_no_structures(self) -> None:
        item = _deck_item(train=[[1, 2]], test=[[3, 4]])

        with pytest.raises(ValueError, match="not validation"):
            item.covered_rows(Split.VALIDATION)

    def test_deck_members(self) -> None:
        item = _deck_item(train=[[1, 4], [4, 9]], test=[[2, 3]])

        assert np.flatnonzero(item.covered_rows(Split.TRAIN)).tolist() == [1, 4, 9]
        assert np.flatnonzero(item.covered_rows(Split.TEST)).tolist() == [2, 3]

    def test_stars_include_their_anchors(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        neighbours, _ = assemble_structures(
            run_context(run_document(tmp_path))
        ).structures
        assert isinstance(neighbours, NeighbourStructures)

        covered = neighbours.covered_rows(Split.TRAIN)

        lists = neighbours.train
        assert covered[lists.anchors.numpy()].all()
        assert covered[lists.neighbours.members.numpy()].all()
        expected = set(lists.anchors.tolist()) | set(lists.neighbours.members.tolist())
        assert set(np.flatnonzero(covered).tolist()) == expected


@dataclass(frozen=True, eq=False)
class _FakeDerivedStructures:
    """A DerivedKind's structures, enough for assemble_structures."""

    source: SourceSpec
    train: DeckGroups
    test: DeckGroups

    def batch_source_on(
        self, inputs: CardInputs, context: KindBuildContext
    ) -> BatchSource:
        raise NotImplementedError


@dataclass(frozen=True)
class _FakeDerivedKind(DerivedKind):
    """Records the coverage it was built with."""

    received: list[GameCoverage] = field(default_factory=list, compare=False)

    @property
    def name(self) -> str:
        return "fake_derived"

    @property
    def teacher(self) -> TeacherViews | None:
        return None

    def structures_for(
        self,
        source: SourceSpec,
        rows: CardRows,
        context: KindBuildContext,
        coverage: GameCoverage,
    ) -> _FakeDerivedStructures:
        self.received.append(coverage)
        return _FakeDerivedStructures(
            source,
            deck_groups(rows, Split.TRAIN, [[1, 2]]),
            deck_groups(rows, Split.TEST, [[1, 2]]),
        )


class TestTwoStageAssembly:
    def test_a_derived_kind_gets_its_games_coverage_in_config_order(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path))
        kind = _FakeDerivedKind()
        derived = SourceSpec(GameId.MTG, kind, 1.0, Path("unused.db"))
        # The derived source first: it must still be built after the others
        config = dataclasses.replace(
            context.config, sources=(derived, *context.config.sources)
        )

        structures = assemble_structures(
            AssemblyContext(context.shelf, config, context.model)
        ).structures

        assert [item.source.name for item in structures] == [
            "mtg.fake_derived",
            "mtg.teacher_neighbours",
            "mtg.decks",
        ]
        (coverage,) = kind.received
        data_items = [
            item
            for item in structures
            if isinstance(item, (DeckStructures, NeighbourStructures))
        ]
        for split in (Split.TRAIN, Split.TEST):
            union = np.logical_or.reduce([i.covered_rows(split) for i in data_items])
            assert union.any()
            assert np.array_equal(coverage.covered(split), union)

    def test_a_game_with_no_data_source_has_empty_coverage(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context = run_context(run_document(tmp_path))
        kind = _FakeDerivedKind()
        config = dataclasses.replace(
            context.config,
            sources=(SourceSpec(GameId.MTG, kind, 1.0, Path("unused.db")),),
        )

        assemble_structures(AssemblyContext(context.shelf, config, context.model))

        (coverage,) = kind.received
        assert not coverage.covered(Split.TRAIN).any()
        assert not coverage.covered(Split.TEST).any()


def _parse_context_unused() -> KindParseContext:
    """A real parse context (V = 1, no teacher); the decks parser ignores it."""
    return KindParseContext(
        HOLDOUT,
        None,
        parse_variant_spec(ConfigSection({}, "config.inputs")),
        SamplerSpec(4, 2),
    )
