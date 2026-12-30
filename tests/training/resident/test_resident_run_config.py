"""Tests for the resident run config: the run: section, the dojos: list
(shared keys, kinds' parsers), the plan over those dojos, and the
refusals the config alone can show."""

import copy
from dataclasses import dataclass
from typing import Any

import pytest

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    AllLeaves,
    FrontierDepth,
    Levels,
)

from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.head_reset_policy import (
    HeadResetPolicy,
    NeverReset,
    ResetEveryRounds,
    ResetOnSaturation,
)
from src.dojos.resident.resident_dojo import ResidentDojo
from src.encoder_model.feature_cache.feature_storage_dtype import FeatureStorageDtype
from src.schema.game_id import GameId
from src.training.config_parsing.config_section import ConfigSection
from src.training.config_parsing.shared_augmentation_parsing import (
    DEFAULT_SHARED_AUGMENTATIONS,
)
from src.training.config_parsing.resident_dojo_parsing import (
    DojoEntry,
    DojoSpecParser,
    parse_head_reset,
)
from src.training.resident.dojo_catalog import RESIDENT_DOJO_KINDS
from src.training.resident.step_spec import (
    DojoOrderSettings,
    ShareSettings,
    StepMode,
    StepSettings,
)
from src.training.resident.resident_run_config import (
    ResidentRunConfig,
    StepEngineKind,
    parse_resident_run_config,
)
from src.utils.step_planning.slot_budget import ReservedExpansion
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    StagingSpec,
    SweepSpec,
)


@dataclass(frozen=True)
class _Spec:
    """A kind's spec: one game; never built here."""

    name: str
    game: GameId
    augmentation: str | None
    head_reset: HeadResetPolicy
    derived: bool = False
    takes_shared_augmentations: bool = True
    base_depth: FrontierDepth = FIELD_DEPTH

    @property
    def games(self) -> frozenset[GameId]:
        return frozenset({self.game})

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any, Any]:
        raise AssertionError("never built in these tests")


def _parse_fake(section: ConfigSection, entry: DojoEntry) -> _Spec:
    game = GameId(section.required("game", str))
    return _Spec(
        entry.name,
        game,
        entry.augmentation,
        entry.head_reset,
        takes_shared_augmentations=entry.takes_shared_augmentations,
        base_depth=entry.base_depth,
    )


def _parse_misnamed(section: ConfigSection, entry: DojoEntry) -> _Spec:
    return _Spec("other", GameId.MTG, None, entry.head_reset)


KINDS: dict[str, DojoSpecParser] = {"fake": _parse_fake, "misnamed": _parse_misnamed}

DOCUMENT: dict[str, Any] = {
    "run": {
        "run_directory": "data/runs/r",
        "device": "cpu",
        "step_budget": 64,
        "log_every": 10,
        "vram_budget_mib": 1000,
        "activation_reserve_mib": 100,
        "slot_budget": 4096,
    },
    "seed": 0,
    "eval_examples_per_dojo": 50,
    "holdout": {"seed": 0, "tier_ratios": [8, 1, 1], "held_out_games": ["gwent"]},
    "model": {
        "chunker": "field",
        "frozen": {"text_encoder": "fake/encoder", "compute_precision": "fp32"},
        "reader": {"kind": "mean"},
        "head": {"kind": "linear_projection", "size": 8},
        "context": {"kind": "none"},
    },
    "chunk_mods": {
        "jittered": [{"kind": "shuffle"}],
        "borrowing": [{"kind": "borrow", "source": "same_game"}],
    },
    "dojos": [
        {
            "name": "decks.mtg",
            "kind": "fake",
            "game": "mtg",
            "augmentation": "jittered",
            "head_reset": {"kind": "every_rounds", "every": 3},
        },
        {"name": "decks.gundam", "kind": "fake", "game": "gundam"},
        {"name": "decks.gwent", "kind": "fake", "game": "gwent"},
    ],
    "held_out_dojos": ["decks.gwent"],
    "phases": [
        {
            "name": "warm",
            "diet": {"rule": "uniform"},
            "encoder_trainable": False,
            "encoder_lr": 0.0,
            "head_lr": 1e-3,
            "steps_per_round": 10,
            "max_rounds": 2,
            "saturation": {
                "epsilon": 0.01,
                "patience_rounds": 2,
                "reactivation_delta": 0.05,
                "target_saturated_fraction": 1.0,
            },
        }
    ],
}


def _parse(document: dict[str, Any]) -> ResidentRunConfig:
    return parse_resident_run_config(document, KINDS)


def _with(path: list[Any], value: Any) -> dict[str, Any]:
    document = copy.deepcopy(DOCUMENT)
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return document


def _without(path: list[Any]) -> dict[str, Any]:
    document = copy.deepcopy(DOCUMENT)
    target = document
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return document


class TestParses:
    def test_the_example_document(self) -> None:
        config = _parse(DOCUMENT)

        assert config.run.step_budget == 64
        assert config.run.planner_runway == 2
        assert config.run.slot_budget == 4096
        assert config.run.slot_policy == ReservedExpansion(0.2)
        assert config.run.vram_budget_bytes == 1000 * 2**20
        assert [spec.name for spec in config.dojos] == [
            "decks.mtg",
            "decks.gundam",
            "decks.gwent",
        ]
        assert config.dojos[0].head_reset == ResetEveryRounds(3)
        assert config.dojos[1].head_reset == NeverReset()
        assert config.dojos[0].augmentation == "jittered"
        assert set(config.chunk_mods) == {"jittered", "borrowing"}
        assert config.feature_cache is None

    def test_a_phase_without_dojos_trains_every_dojo_not_held_out(self) -> None:
        plan = _parse(DOCUMENT).plan

        assert plan.phases[0].dojo_names == ("decks.mtg", "decks.gundam")
        assert plan.held_out_dojos == frozenset({"decks.gwent"})

    def test_a_feature_cache_is_pooled_fp16(self) -> None:
        config = _parse(_with(["feature_cache"], {"ram": {"capacity_mib": 64}}))

        assert config.feature_cache is not None
        assert config.feature_cache.storage_dtype is FeatureStorageDtype.FP16

    def test_staging_defaults_when_absent_and_parses_when_given(self) -> None:
        assert _parse(DOCUMENT).staging == StagingSpec()
        staging = {
            "policy": {"kind": "exhaustion_rotation", "passes": 2},
            "sweep": {"every_rounds": 4, "examples_per_dojo": 65536},
        }
        config = _parse(_with(["staging"], staging))
        assert config.staging == StagingSpec(
            ExhaustionRotationSpec(2.0), SweepSpec(4, 65536)
        )


class TestBaseDepths:
    def test_dojos_read_fields_by_default(self) -> None:
        assert {spec.base_depth for spec in _parse(DOCUMENT).dojos} == {FIELD_DEPTH}

    def test_a_tree_run_may_read_whole_cards(self) -> None:
        document = _with(["model", "chunker"], "tree")
        document["dojos"][1]["base_depth"] = 0
        document["model"]["canonical_depth"] = 0

        config = _parse(document)

        assert config.dojos[1].base_depth == ROOT_DEPTH
        assert config.model.canonical_depth == ROOT_DEPTH

    @pytest.mark.parametrize("value, depth", [(2, Levels(2)), (-1, AllLeaves())])
    def test_a_tree_run_may_read_deeper(self, value: int, depth: FrontierDepth) -> None:
        document = _with(["model", "chunker"], "tree")
        document["dojos"][1]["base_depth"] = value
        document["model"]["canonical_depth"] = value

        config = _parse(document)

        assert config.dojos[1].base_depth == depth
        assert config.model.canonical_depth == depth


class TestStepSection:
    def test_the_default_is_one_dojo_on_the_runway(self) -> None:
        config = _parse(DOCUMENT)
        assert config.run.engine is StepEngineKind.RUNWAY
        assert config.step == StepSettings(DojoOrderSettings())

    def test_reserved_shares_on_the_program_engine(self) -> None:
        document = _with(["run", "engine"], "program")
        document["step"] = {
            "composer": {
                "kind": "reserved_shares",
                "draws_per_step": 4,
                "lesson_slack": 2,
            }
        }
        config = _parse(document)
        assert config.run.engine is StepEngineKind.PROGRAM
        assert config.step.composer == ShareSettings(draws_per_step=4, lesson_slack=2.0)

    def test_graph_mode_on_the_program_engine(self) -> None:
        document = _with(["run", "engine"], "program")
        document["step"] = {"mode": "graph"}
        assert _parse(document).step.mode is StepMode.GRAPH
        document["step"] = {"mode": "fast"}
        with pytest.raises(ValueError, match="step.mode.*unknown mode"):
            _parse(document)

    def test_pad_head_banks_on_the_program_engine(self) -> None:
        document = _with(["run", "engine"], "program")
        assert not _parse(document).step.pad_head_banks
        document["step"] = {"pad_head_banks": True}
        assert _parse(document).step.pad_head_banks

    def test_a_knob_out_of_range_names_its_place(self) -> None:
        document = _with(["run", "engine"], "program")
        document["step"] = {
            "composer": {"kind": "reserved_shares", "draws_per_step": 0}
        }
        with pytest.raises(ValueError, match="step.composer.*draws_per_step"):
            _parse(document)


class TestRefuses:
    @pytest.mark.parametrize(
        "document, match",
        [
            (_with(["run", "step_budget"], 0), "step_budget"),
            (
                _with(["staging"], {"sweep": {"examples_per_dojo": 49}}),
                "at least eval_examples_per_dojo",
            ),
            (_with(["run", "slot_budget"], 0), "slot_budget"),
            (_with(["run", "expansion_reserve"], 1.0), "expansion_reserve"),
            (_with(["run", "planner_runway"], -1), "planner_runway"),
            (_with(["run", "engine"], "fast"), "engine"),
            (
                _with(["step"], {"composer": {"kind": "reserved_shares"}}),
                "need run: engine: program",
            ),
            (_with(["step"], {"composer": {"kind": "mystery"}}), "unknown composer"),
            (_with(["step"], {"surprise": 1}), "surprise"),
            (_with(["step"], {"mode": "graph"}), "graph mode needs run: engine"),
            (_with(["step"], {"pad_head_banks": True}), "banks need run: engine"),
            (_with(["run", "surprise"], 1), "surprise"),
            (_with(["surprise"], 1), "surprise"),
            (_with(["held_out_dojos"], ["ghost"]), "ghost"),
            (_with(["phases", 0, "dojos"], ["decks.mtg", "ghost"]), "ghost"),
            (_with(["dojos", 1, "kind"], "unknown"), "want one of"),
            (_with(["dojos", 1, "name"], "decks.mtg"), "repeated"),
            (_with(["dojos", 1, "kind"], "misnamed"), "not the entry's"),
            (_with(["dojos", 1, "surprise"], 1), "surprise"),
            (_with(["dojos", 1, "augmentation"], "missing"), "not in chunk_mods"),
            (_with(["dojos", 2, "augmentation"], "borrowing"), "held-out"),
            (
                _with(["shared_augmentations"], {"every_card": "missing"}),
                "shared_augmentations.*not in chunk_mods",
            ),
            (
                _with(["shared_augmentations"], {"games": {"gwent": "borrowing"}}),
                "'decks.gwent'.*'borrowing'",
            ),
            (
                _with(["shared_augmentations"], {"every_card": "borrowing"}),
                "'decks.gwent'.*'borrowing'",
            ),
            (_with(["dojos", 1, "base_depth"], 0), "'decks.gundam'.*no root"),
            (_with(["model", "canonical_depth"], 0), "canonical_depth.*no root"),
            (_with(["dojos", 1, "base_depth"], -3), "base_depth"),
        ],
    )
    def test_a_bad_document(self, document: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _parse(document)

    def test_a_missing_run_section(self) -> None:
        with pytest.raises(ValueError, match="run"):
            _parse(_without(["run"]))


class TestHeadReset:
    @pytest.mark.parametrize(
        "raw, policy",
        [
            ({"kind": "never"}, NeverReset()),
            ({"kind": "every_rounds", "every": 2}, ResetEveryRounds(2)),
            ({"kind": "on_saturation"}, ResetOnSaturation()),
        ],
    )
    def test_each_kind(self, raw: dict[str, Any], policy: HeadResetPolicy) -> None:
        assert parse_head_reset(ConfigSection(raw, "h")) == policy

    @pytest.mark.parametrize(
        "raw", [{"kind": "every_rounds", "every": 0}, {"kind": "never", "every": 2}]
    )
    def test_bad_entries(self, raw: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            parse_head_reset(ConfigSection(raw, "h"))


class TestTeachers:
    TEACHER = {
        "games": ["mtg"],
        "method": {"kind": "ppmi_svd", "dim": 8},
        "neighbours": {"kind": "top_k", "k": 4},
    }

    def _document(self, teacher: str = "ppmi", game: str = "mtg") -> dict[str, Any]:
        document = _with(["teachers"], {"ppmi": copy.deepcopy(self.TEACHER)})
        document["dojos"].append(
            {
                "name": "teacher.x",
                "kind": "teacher_neighbours.single_card",
                "game": game,
                "teacher": teacher,
            }
        )
        return document

    def _parse(self, document: dict[str, Any]) -> ResidentRunConfig:
        return parse_resident_run_config(document, {**KINDS, **RESIDENT_DOJO_KINDS})

    def test_named_teachers_parse(self) -> None:
        config = self._parse(self._document())
        assert list(config.teachers) == ["ppmi"]
        assert config.teachers["ppmi"].games == (GameId.MTG,)

    def test_no_section_gives_no_teachers(self) -> None:
        assert _parse(DOCUMENT).teachers == {}

    @pytest.mark.parametrize(
        "teacher, game, match",
        [("ghost", "mtg", "not in teachers"), ("ppmi", "gundam", "no gundam teacher")],
    )
    def test_a_dojo_must_name_a_teacher_of_its_game(
        self, teacher: str, game: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            self._parse(self._document(teacher, game))

    def test_a_held_out_teacher_game_is_refused(self) -> None:
        document = self._document()
        document["teachers"]["ppmi"]["games"] = ["mtg", "gwent"]
        with pytest.raises(ValueError, match="teachers.ppmi.*held out"):
            self._parse(document)


class TestScoring:
    def test_absent_scoring_is_off(self) -> None:
        assert _parse(DOCUMENT).scoring is None

    def test_default_games_leave_out_test_held_out_games(self) -> None:
        scoring = _parse(_with(["scoring"], {"selection": "mean.deck_auc.all"})).scoring

        assert scoring is not None
        assert scoring.games == {GameId.MTG, GameId.GUNDAM}
        assert scoring.selection.scalar == "mean.deck_auc.all"

    def test_validation_games_are_scored_by_default(self) -> None:
        document = _with(["holdout", "validation_games"], ["gwent"])
        document["scoring"] = {}
        scoring = _parse(document).scoring
        assert scoring is not None and GameId.GWENT in scoring.games

        document["scoring"] = {"games": ["gwent", "mtg"]}
        scoring = _parse(document).scoring
        assert scoring is not None and scoring.games == {GameId.GWENT, GameId.MTG}

    def test_a_game_no_dojo_trains_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no dojo trains"):
            _parse(_with(["scoring"], {"games": ["hearthstone"]}))

    def test_a_repeated_label_grouping_is_refused(self) -> None:
        label = {"game": "mtg", "grouping": "color", "parquets": ["a.parquet"]}
        with pytest.raises(ValueError, match="twice"):
            _parse(_with(["scoring"], {"labels": [label, label]}))

    def test_a_test_held_out_game_is_never_scored(self) -> None:
        with pytest.raises(ValueError, match="TEST-tier"):
            _parse(_with(["scoring"], {"games": ["gwent"]}))

    def test_labels_and_decks(self) -> None:
        section = {
            "decks": {"count": 64, "min_cards": 3},
            "labels": [{"game": "mtg", "grouping": "color", "parquets": ["a.parquet"]}],
            "selection": "mtg.label.color.nearest_centroid",
        }
        scoring = _parse(_with(["scoring"], section)).scoring

        assert scoring is not None
        assert scoring.decks.count == 64 and scoring.decks.min_cards == 3
        assert scoring.labels[0].grouping == "color"
        assert scoring.selection.name == "mtg.label.color.nearest_centroid"

    def test_a_label_of_an_unscored_game_is_refused(self) -> None:
        section = {
            "games": ["mtg"],
            "labels": [
                {"game": "gundam", "grouping": "color", "parquets": ["a.parquet"]}
            ],
        }
        with pytest.raises(ValueError, match="not a scored game"):
            _parse(_with(["scoring"], section))

    def test_an_unknown_selection_is_refused(self) -> None:
        with pytest.raises(ValueError, match="selection"):
            _parse(_with(["scoring"], {"selection": "mean.mean_cosine"}))

    def test_a_label_selection_needs_that_games_grouping(self) -> None:
        section = {
            "labels": [{"game": "mtg", "grouping": "color", "parquets": ["a.parquet"]}],
            "selection": "gundam.label.color.nearest_centroid",
        }
        with pytest.raises(ValueError, match="selection"):
            _parse(_with(["scoring"], section))


class TestSharedAugmentations:
    def test_absent_is_the_default(self) -> None:
        config = _parse(DOCUMENT)

        assert config.shared_augmentations == DEFAULT_SHARED_AUGMENTATIONS
        assert all(spec.takes_shared_augmentations for spec in config.dojos)

    def test_a_named_section_parses(self) -> None:
        section = {"every_card": "jittered", "games": {"mtg": "none"}}

        shared = _parse(_with(["shared_augmentations"], section)).shared_augmentations

        assert shared.every_card == "jittered"
        assert shared.games == {GameId.MTG: None}

    def test_a_dojo_can_turn_the_suites_off(self) -> None:
        config = _parse(_with(["dojos", 1, "shared_augmentations"], False))

        assert [spec.takes_shared_augmentations for spec in config.dojos] == [
            True,
            False,
            True,
        ]

    def test_a_held_out_dojo_off_the_suites_may_borrow_in_them(self) -> None:
        document = _with(["shared_augmentations"], {"every_card": "borrowing"})
        document["dojos"][2]["shared_augmentations"] = False

        config = _parse(document)

        assert config.shared_augmentations.every_card == "borrowing"


class TestMetricHeads:
    def test_absent_is_today_s_heads(self) -> None:
        from src.dojos.resident.metric.head_capacity import DEFAULT_METRIC_HEADS

        assert _parse(DOCUMENT).metric_heads == DEFAULT_METRIC_HEADS

    def test_a_section_sets_the_run_s_capacities(self) -> None:
        from src.dojos.resident.metric.head_capacity import (
            LinearCapacity,
            ReadoutFamily,
        )

        heads = {"class": {"kind": "linear"}}
        config = _parse(_with(["metric_heads"], heads))

        assert config.metric_heads.capacity_of(ReadoutFamily.CLASS) == LinearCapacity()

    def test_a_bad_section_names_its_location(self) -> None:
        with pytest.raises(ValueError, match=r"config\.metric_heads\.clas"):
            _parse(_with(["metric_heads"], {"clas": {"kind": "linear"}}))
