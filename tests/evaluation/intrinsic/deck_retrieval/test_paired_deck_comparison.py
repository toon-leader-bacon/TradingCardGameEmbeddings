import csv
from pathlib import Path

import pytest

from src.evaluation.intrinsic.deck_retrieval import deck_retrieval_auc
from src.evaluation.intrinsic.deck_retrieval.paired_deck_comparison import (
    compare_deck_aucs,
)

_COLUMNS = (
    "deck_uuid",
    "source_game",
    "n_cards",
    "n_train_anchors",
    "n_heldout_anchors",
    "auc",
    "auc_train_anchor",
    "auc_heldout_anchor",
)


def _write(path: Path, rows: list[tuple]) -> Path:
    """rows: (deck, game, auc) or (deck, game, auc, train_auc, heldout_auc),
    a tier AUC of None written blank."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_COLUMNS)
        for row in rows:
            deck, game, auc, *tiers = row
            train, heldout = tiers if tiers else (auc, None)
            writer.writerow(
                [deck, game, 4, 3, 1, auc]
                + ["" if value is None else value for value in (train, heldout)]
            )
    return path


def test_the_fixture_columns_are_deck_retrieval_auc_s() -> None:
    assert _COLUMNS == deck_retrieval_auc._PER_DECK_COLUMNS


def test_a_uniform_shift_has_a_tight_interval_around_it(tmp_path: Path) -> None:
    # Deck difficulty varies widely, but the candidate beats the baseline on
    # every deck by exactly 0.05: the paired interval is that point
    baseline = [(f"d{i}", "mtg", 0.5 + 0.04 * i) for i in range(10)]
    candidate = [(deck, game, auc + 0.05) for deck, game, auc in baseline]

    result = compare_deck_aucs(
        _write(tmp_path / "c.csv", candidate), [_write(tmp_path / "b.csv", baseline)]
    )

    assert result["delta_deck_auc"] == pytest.approx(0.05)
    assert result["delta_deck_auc_lo95"] == pytest.approx(0.05)
    assert result["delta_deck_auc_hi95"] == pytest.approx(0.05)
    assert result["candidate_wins"] == 1.0
    assert result["n_paired_decks"] == 10


def test_games_are_weighted_equally(tmp_path: Path) -> None:
    baseline = [("a1", "mtg", 0.5), ("a2", "mtg", 0.5), ("a3", "mtg", 0.5)]
    baseline += [("g1", "gwent", 0.5)]
    candidate = [("a1", "mtg", 0.6), ("a2", "mtg", 0.6), ("a3", "mtg", 0.6)]
    candidate += [("g1", "gwent", 0.4)]

    result = compare_deck_aucs(
        _write(tmp_path / "c.csv", candidate), [_write(tmp_path / "b.csv", baseline)]
    )

    assert result["delta_deck_auc.mtg"] == pytest.approx(0.1)
    assert result["delta_deck_auc.gwent"] == pytest.approx(-0.1)
    assert result["delta_deck_auc"] == pytest.approx(0.0)
    assert result["candidate_wins"] == pytest.approx(0.75)


def test_several_baselines_are_averaged_per_deck(tmp_path: Path) -> None:
    first = _write(tmp_path / "b0.csv", [("d1", "mtg", 0.4), ("d2", "mtg", 0.6)])
    second = _write(tmp_path / "b1.csv", [("d1", "mtg", 0.6), ("d2", "mtg", 0.6)])
    candidate = _write(tmp_path / "c.csv", [("d1", "mtg", 0.7), ("d2", "mtg", 0.6)])

    result = compare_deck_aucs(candidate, [first, second])

    # d1: 0.7 - 0.5 = 0.2; d2: 0.6 - 0.6 = 0 (a tie: half a win)
    assert result["delta_deck_auc"] == pytest.approx(0.1)
    assert result["candidate_wins"] == pytest.approx(0.75)
    assert result["n_baselines"] == 2


def test_decks_missing_from_a_file_are_left_out_and_counted(tmp_path: Path) -> None:
    baseline = _write(tmp_path / "b.csv", [("d1", "mtg", 0.5), ("d2", "mtg", 0.5)])
    candidate = _write(tmp_path / "c.csv", [("d1", "mtg", 0.7), ("d3", "mtg", 0.9)])

    result = compare_deck_aucs(candidate, [baseline])

    assert result["delta_deck_auc"] == pytest.approx(0.2)
    assert result["n_paired_decks"] == 1
    assert result["n_unpaired_decks"] == 2


def test_tier_deltas_use_decks_with_that_tier_everywhere(tmp_path: Path) -> None:
    baseline = _write(
        tmp_path / "b.csv",
        [("d1", "mtg", 0.5, 0.5, 0.4), ("d2", "mtg", 0.5, 0.5, None)],
    )
    candidate = _write(
        tmp_path / "c.csv",
        [("d1", "mtg", 0.6, 0.6, 0.7), ("d2", "mtg", 0.6, 0.8, 0.9)],
    )

    result = compare_deck_aucs(candidate, [baseline])

    assert result["delta_deck_auc.train_anchor"] == pytest.approx(0.2)
    assert result["delta_deck_auc.heldout_anchor"] == pytest.approx(0.3)


def test_a_tier_no_deck_has_is_left_out(tmp_path: Path) -> None:
    baseline = _write(tmp_path / "b.csv", [("d1", "mtg", 0.5)])
    candidate = _write(tmp_path / "c.csv", [("d1", "mtg", 0.6)])

    result = compare_deck_aucs(candidate, [baseline])

    assert "delta_deck_auc.heldout_anchor" not in result


def test_the_bootstrap_is_seeded(tmp_path: Path) -> None:
    baseline = _write(tmp_path / "b.csv", [(f"d{i}", "mtg", 0.5) for i in range(8)])
    candidate = _write(
        tmp_path / "c.csv", [(f"d{i}", "mtg", 0.5 + 0.03 * i) for i in range(8)]
    )

    first = compare_deck_aucs(candidate, [baseline], seed=3)
    again = compare_deck_aucs(candidate, [baseline], seed=3)

    assert first == again
    assert first["delta_deck_auc_lo95"] < first["delta_deck_auc"]
    assert first["delta_deck_auc"] < first["delta_deck_auc_hi95"]


@pytest.mark.parametrize(
    "baseline_rows, candidate_rows, message",
    [
        ([("d1", "mtg", 0.5)], [("d2", "mtg", 0.5)], "no deck is in every"),
        ([("d1", "mtg", 0.5)], [("d1", "gwent", 0.5)], "different games"),
        ([("d1", "mtg", 0.5), ("d1", "mtg", 0.5)], [("d1", "mtg", 0.5)], "repeats"),
    ],
)
def test_mismatched_files_raise(
    tmp_path: Path, baseline_rows: list, candidate_rows: list, message: str
) -> None:
    baseline = _write(tmp_path / "b.csv", baseline_rows)
    candidate = _write(tmp_path / "c.csv", candidate_rows)

    with pytest.raises(ValueError, match=message):
        compare_deck_aucs(candidate, [baseline])


def test_a_missing_column_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("deck_uuid,source_game\nd1,mtg\n")

    with pytest.raises(ValueError, match="auc"):
        compare_deck_aucs(path, [path])


def test_no_baseline_raises(tmp_path: Path) -> None:
    candidate = _write(tmp_path / "c.csv", [("d1", "mtg", 0.5)])

    with pytest.raises(ValueError, match="baseline"):
        compare_deck_aucs(candidate, [])
