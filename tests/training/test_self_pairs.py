import dataclasses
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from src.schema.game_id import GameId
from src.schema.holdout import anchor_tier
from src.schema.splits import Split
from src.training.common.config_parsing.config_document import ConfigDocument
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.resident_training.assembly import (
    AssemblyContext,
    assemble_sources,
    assemble_structures,
    structure_counts,
)
from src.training.resident_training.game_tensors import GameTensors, SplitPositives
from src.training.resident_training.positive_groups import (
    SingleCardGroups,
    build_single_card_groups,
)
from src.training.resident_training.positive_kinds.positive_kind import (
    SOURCE_SPLITS,
    GameCoverage,
    KindBuildContext,
    KindParseContext,
    SourceSpec,
    coverage_of,
)
from src.training.resident_training.positive_kinds.self_pairs import (
    SelfPairPositives,
    SelfPairSelection,
    SelfPairStructures,
    self_pair_parser_of,
)
from src.training.resident_training.resident_config import parse_resident_config
from src.training.resident_training.resident_trainer import ResidentTrainer
from src.training.resident_training.sampling import (
    SamplerSpec,
    SelfPairSampler,
    require_self_pair_slots,
)
from src.training.resident_training.variants.variant_factory import TEST_SLOT
from src.training.resident_training.variants.variant_parsing import parse_variant_spec
from scripts.run_resident_training import create_run_directory
from tests.training.resident_runs import (
    FakeShelf,
    patch_run,
    run_context,
    run_document,
)
from tests.training.resident_structures import (
    MIXED,
    deck_snapshot_of,
    inputs_of,
    rows_of,
)

_MIXED_ROWS = rows_of(40, MIXED)
_INPUTS = {
    "recipes": [
        {"name": "canonical", "weight": 2, "steps": []},
        {"name": "low", "weight": 1, "steps": [{"mask_random_keys": 1}]},
        {"name": "shuffled", "weight": 1, "steps": ["shuffle_keys"]},
    ]
}


def _generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _tier_rows(split: Split) -> set[int]:
    rows = _MIXED_ROWS
    return {
        row
        for row, uuid in enumerate(rows.card_uuids)
        if row != rows.unknown_row
        and rows.holdout.tier_of(uuid, rows.game) is anchor_tier(split)
    }


def _self_pair_tensors(
    cards: list[int], weights: tuple[float, ...] = (0.5, 0.25, 0.25)
) -> GameTensors[SingleCardGroups]:
    rows = rows_of(40)

    def groups(split: Split) -> SingleCardGroups:
        return SingleCardGroups(rows, split, torch.tensor(cards, dtype=torch.int32))

    return GameTensors(
        inputs_of(rows, weights),
        SplitPositives(groups(Split.TRAIN), groups(Split.TEST)),
    )


class TestAnchored:
    @pytest.mark.parametrize("split", list(Split))
    def test_marks_the_splits_own_tier(self, split: Split) -> None:
        anchored = _MIXED_ROWS.anchored[split]

        assert set(np.flatnonzero(anchored).tolist()) == _tier_rows(split)
        assert not anchored[_MIXED_ROWS.unknown_row]

    def test_the_masks_are_read_only(self) -> None:
        with pytest.raises(ValueError):
            _MIXED_ROWS.anchored[Split.TRAIN][1] = True

    def test_a_mask_true_at_the_sentinel_is_refused(self) -> None:
        bad = dict(_MIXED_ROWS.anchored)
        mask = bad[Split.TRAIN].copy()
        mask[_MIXED_ROWS.unknown_row] = True
        bad[Split.TRAIN] = mask

        with pytest.raises(ValueError, match="anchored train mask is True"):
            dataclasses.replace(_MIXED_ROWS, anchored=bad)

    def test_a_missing_split_is_refused(self) -> None:
        partial = {Split.TRAIN: _MIXED_ROWS.anchored[Split.TRAIN]}

        with pytest.raises(ValueError, match="anchored must hold every split"):
            dataclasses.replace(_MIXED_ROWS, anchored=partial)


class TestSingleCardGroups:
    def test_one_group_per_selected_row_ascending(self) -> None:
        selected = np.zeros(_MIXED_ROWS.count, dtype=bool)
        selected[[7, 2, 30]] = True

        groups = build_single_card_groups(_MIXED_ROWS, Split.TRAIN, selected)

        assert groups.cards.tolist() == [2, 7, 30]
        assert groups.cards.dtype == torch.int32
        assert (groups.group_count, groups.dropped, groups.max_cards_per_group) == (
            3,
            0,
            1,
        )

    def test_empty_is_allowed(self) -> None:
        selected = np.zeros(_MIXED_ROWS.count, dtype=bool)

        groups = build_single_card_groups(_MIXED_ROWS, Split.TEST, selected)

        assert (groups.group_count, groups.max_cards_per_group) == (0, 0)

    def test_a_mask_of_the_wrong_shape_is_refused(self) -> None:
        with pytest.raises(ValueError, match="selected must be bool"):
            build_single_card_groups(_MIXED_ROWS, Split.TRAIN, np.zeros(3, dtype=bool))

    @pytest.mark.parametrize(
        "cards, message",
        [
            ([0, 3], "sentinel"),
            ([3, 2], "ascending"),
            ([3, 3], "ascending"),
            ([3, 99], "must be rows"),
        ],
    )
    def test_bad_cards_are_refused(self, cards: list[int], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            SingleCardGroups(
                _MIXED_ROWS, Split.TRAIN, torch.tensor(cards, dtype=torch.int32)
            )

    def test_moved_to_keeps_the_cards(self) -> None:
        groups = SingleCardGroups(
            _MIXED_ROWS, Split.TRAIN, torch.tensor([1, 4], dtype=torch.int32)
        )

        moved = groups.moved_to(torch.device("cpu"))

        assert moved.cards.tolist() == [1, 4]
        assert moved.group_count == 2


class TestSelfPairSampler:
    def test_each_group_is_one_card_k_times(self) -> None:
        tensors = _self_pair_tensors([1, 5, 9])

        batch = SelfPairSampler(SamplerSpec(6, 3)).draw(
            tensors, Split.TRAIN, _generator()
        )

        groups = batch.rows.reshape(6, 3)
        assert (groups == groups[:, :1]).all()
        assert set(groups[:, 0].tolist()) <= {1, 5, 9}

    @pytest.mark.parametrize("seed", range(5))
    def test_train_slots_are_distinct_and_never_zero_weight(self, seed: int) -> None:
        tensors = _self_pair_tensors([1, 5, 9], weights=(0.5, 0.0, 0.25, 0.25))

        batch = SelfPairSampler(SamplerSpec(32, 3)).draw(
            tensors, Split.TRAIN, _generator(seed)
        )

        slots = batch.variants.reshape(32, 3)
        assert all(len(set(row)) == 3 for row in slots.tolist())
        assert not (slots == 1).any()

    def test_the_first_slot_follows_the_weights(self) -> None:
        tensors = _self_pair_tensors([1, 5, 9], weights=(0.5, 0.25, 0.25))
        sampler = SelfPairSampler(SamplerSpec(1000, 2))
        generator = _generator()

        counts: Counter[int] = Counter()
        for _ in range(20):
            batch = sampler.draw(tensors, Split.TRAIN, generator)
            counts.update(batch.variants.reshape(1000, 2)[:, 0].tolist())

        total = sum(counts.values())
        for slot, weight in enumerate((0.5, 0.25, 0.25)):
            assert counts[slot] / total == pytest.approx(weight, abs=0.02)

    def test_test_anchor_on_the_test_slot_copies_elsewhere(self) -> None:
        tensors = _self_pair_tensors([1, 5, 9], weights=(0.25, 0.25, 0.25, 0.25))

        batch = SelfPairSampler(SamplerSpec(16, 3)).draw(
            tensors, Split.TEST, _generator()
        )

        slots = batch.variants.reshape(16, 3)
        assert (slots[:, 0] == TEST_SLOT).all()
        assert not (slots[:, 1:] == TEST_SLOT).any()
        assert all(len(set(row)) == 3 for row in slots.tolist())

    def test_copies_are_positives_other_cards_negatives(self) -> None:
        tensors = _self_pair_tensors(list(range(1, 40)))

        batch = SelfPairSampler(SamplerSpec(8, 2)).draw(
            tensors, Split.TRAIN, _generator(3)
        )

        same_card = batch.rows.unsqueeze(1) == batch.rows.unsqueeze(0)
        group = torch.arange(16) // 2
        same_group = group.unsqueeze(1) == group.unsqueeze(0)
        off_diagonal = ~torch.eye(16, dtype=torch.bool)
        assert torch.equal(batch.positives, same_group & off_diagonal)
        assert torch.equal(batch.negatives, ~same_group & ~same_card)

    def test_a_card_in_two_groups_is_neither_across_them(self) -> None:
        tensors = _self_pair_tensors([7])

        batch = SelfPairSampler(SamplerSpec(2, 2)).draw(
            tensors, Split.TRAIN, _generator()
        )

        # One card, two groups: copies within a group positive, across neither
        assert batch.positives[0, 1] and batch.positives[2, 3]
        assert not batch.positives[0, 2] and not batch.negatives[0, 2]
        assert not batch.negatives.any()


class TestSlotRule:
    def test_k_positive_slots_fit(self) -> None:
        require_self_pair_slots((0.5, 0.25, 0.25), 3, "x")

    def test_fewer_than_k_positive_slots_are_refused(self) -> None:
        with pytest.raises(
            ValueError,
            match=r"x: self pairs need 3 variant slots with weight > 0 "
            r"\(one per copy\), inputs: has 2",
        ):
            require_self_pair_slots((0.5, 0.5, 0.0), 3, "x")

    def test_a_zero_weight_test_slot_with_k_others_fits(self) -> None:
        tensors = _self_pair_tensors([1, 5], weights=(0.0, 0.5, 0.5))

        SelfPairSampler(SamplerSpec(4, 2)).require_fits(tensors, "mtg.self_pairs")
        batch = SelfPairSampler(SamplerSpec(4, 2)).draw(
            tensors, Split.TEST, _generator()
        )
        slots = batch.variants.reshape(4, 2)
        assert (slots[:, 0] == TEST_SLOT).all()
        assert not (slots[:, 1] == TEST_SLOT).any()

    def test_the_sampler_refuses_by_source_name(self) -> None:
        tensors = _self_pair_tensors([1, 5], weights=(1.0,))

        with pytest.raises(ValueError, match="mtg.misfits: self pairs need 2"):
            SelfPairSampler(SamplerSpec(4, 2)).require_fits(tensors, "mtg.misfits")


def _structures(
    selection: SelfPairSelection, coverage: GameCoverage
) -> SelfPairStructures:
    kind = SelfPairPositives(selection)
    source = SourceSpec(GameId.MTG, kind, 1.0, Path("unused.db"))
    context = cast(KindBuildContext, None)  # the self-pair kinds never read it
    return kind.structures_for(source, _MIXED_ROWS, context, coverage)


def _cards(groups: SingleCardGroups) -> set[int]:
    return set(groups.cards.tolist())


class TestSelection:
    def test_self_pairs_take_each_splits_tier(self) -> None:
        item = _structures(SelfPairSelection.SELF_PAIRS, coverage_of(_MIXED_ROWS, []))

        assert _cards(item.train) == _tier_rows(Split.TRAIN)
        assert _cards(item.test) == _tier_rows(Split.TEST)
        validation = _tier_rows(Split.VALIDATION)
        assert validation
        assert not (_cards(item.train) | _cards(item.test)) & validation

    def test_misfits_leave_out_the_covered_rows(self) -> None:
        covered = {
            split: np.zeros(_MIXED_ROWS.count, dtype=bool) for split in SOURCE_SPLITS
        }
        train_tier = sorted(_tier_rows(Split.TRAIN))
        covered[Split.TRAIN][train_tier[:5]] = True
        coverage = GameCoverage(_MIXED_ROWS, covered)

        item = _structures(SelfPairSelection.MISFITS, coverage)

        assert _cards(item.train) == set(train_tier[5:])
        assert _cards(item.test) == _tier_rows(Split.TEST)

    def test_with_no_coverage_the_two_agree(self) -> None:
        coverage = coverage_of(_MIXED_ROWS, [])

        misfits = _structures(SelfPairSelection.MISFITS, coverage)
        self_pairs = _structures(SelfPairSelection.SELF_PAIRS, coverage)

        assert _cards(misfits.train) == _cards(self_pairs.train)
        assert _cards(misfits.test) == _cards(self_pairs.test)

    def test_names_and_teacher(self) -> None:
        for selection in SelfPairSelection:
            kind = SelfPairPositives(selection)
            assert kind.name == selection.value
            assert kind.teacher is None


def _parse_context(weights: tuple[float, ...], k: int) -> KindParseContext:
    recipes = [
        {
            "name": f"slot{i}",
            "weight": w,
            "steps": [] if i == 0 else [{"mask_random_keys": i}],
        }
        for i, w in enumerate(weights)
    ]
    variants = parse_variant_spec(ConfigSection({"recipes": recipes}, "config.inputs"))
    return KindParseContext(MIXED, None, variants, SamplerSpec(4, k))


class TestParser:
    def test_no_settings_and_no_teacher_needed(self) -> None:
        section = ConfigSection({}, "config.positives.misfits")

        kind = self_pair_parser_of(SelfPairSelection.MISFITS)(
            section, _parse_context((1, 1), 2)
        )

        assert kind == SelfPairPositives(SelfPairSelection.MISFITS)

    def test_too_few_slots_are_refused_at_the_section(self) -> None:
        section = ConfigSection({}, "config.positives.self_pairs")

        with pytest.raises(
            ValueError, match="config.positives.self_pairs: self pairs need 3"
        ):
            self_pair_parser_of(SelfPairSelection.SELF_PAIRS)(
                section, _parse_context((1, 1), 3)
            )

    def test_a_setting_is_refused(self) -> None:
        section = ConfigSection({"weighted": True}, "config.positives.misfits")

        with pytest.raises(ValueError, match="config.positives.misfits.weighted"):
            self_pair_parser_of(SelfPairSelection.MISFITS)(
                section, _parse_context((1, 1), 2)
            )


def _sparse_decks_run(
    tmp_path: Path, sources: list[dict[str, Any]]
) -> tuple[AssemblyContext, ConfigDocument]:
    """The fake run with only its first six decks, so some TRAIN and TEST
    cards are in no deck (misfits exist); no teacher block."""
    document = run_document(tmp_path / "run", sources=sources, inputs=_INPUTS)
    del document["teacher"]
    context = run_context(document)
    shelf = cast(FakeShelf, context.shelf)
    decks = [
        [int(row) for row in shelf.decks.card_indices[start:end]]
        for start, end in zip(
            shelf.decks.deck_offsets[:6], shelf.decks.deck_offsets[1:7]
        )
    ]
    shelf.decks = deck_snapshot_of(shelf.snapshot, decks)
    shelf.deck_splits = shelf.deck_splits[:6]
    return context, document


_ALL_KINDS = [
    {"game": "mtg", "positives": "decks", "weight": 3},
    {"game": "mtg", "positives": "misfits", "weight": 1},
    {"game": "mtg", "positives": "self_pairs", "weight": 1},
]


class TestInARun:
    def test_config_parses_both_kinds_with_and_without_settings(
        self, tmp_path: Path
    ) -> None:
        document = run_document(tmp_path / "run", sources=_ALL_KINDS, inputs=_INPUTS)
        del document["teacher"]
        document["positives"] = {"misfits": {}}

        config = parse_resident_config(document)

        assert [s.name for s in config.sources] == [
            "mtg.decks",
            "mtg.misfits",
            "mtg.self_pairs",
        ]

    def test_a_run_with_one_variant_is_refused_before_any_x(
        self, tmp_path: Path
    ) -> None:
        document = run_document(tmp_path / "run", sources=_ALL_KINDS)
        del document["teacher"]

        with pytest.raises(ValueError, match="config.positives.misfits: self pairs"):
            parse_resident_config(document)

    def test_misfits_are_the_uncovered_tier_and_ignore_self_pairs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context, document = _sparse_decks_run(tmp_path, _ALL_KINDS)

        decks, misfits, self_pairs = assemble_structures(context).structures

        for split in SOURCE_SPLITS:
            split_misfits = _cards(getattr(misfits, split.value))
            split_self_pairs = _cards(getattr(self_pairs, split.value))
            covered = set(np.flatnonzero(decks.covered_rows(split)).tolist())
            assert split_misfits
            assert split_misfits == split_self_pairs - covered

    def test_check_counts_and_cpu_training(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        patch_run(monkeypatch)
        context, document = _sparse_decks_run(tmp_path, _ALL_KINDS)

        structures = assemble_structures(context)
        counts = {(c.source, c.split): c for c in structure_counts(structures)}
        sources = assemble_sources(context, structures)
        trainer = ResidentTrainer(context.config, sources, context.model)
        create_run_directory(context.config, context.config.model, document)
        records = trainer.train()

        assert counts[("mtg.misfits", Split.TRAIN)].max_cards_per_group == 1
        assert counts[("mtg.self_pairs", Split.TEST)].kept > 0
        assert [s.name for s in sources] == [
            "mtg.decks",
            "mtg.misfits",
            "mtg.self_pairs",
        ]
        assert records
