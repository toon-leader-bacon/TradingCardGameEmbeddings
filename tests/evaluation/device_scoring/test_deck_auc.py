import math

import numpy as np
import pytest
import torch

from src.evaluation.device_scoring import deck_auc
from src.evaluation.device_scoring.deck_auc import (
    DeckAucView,
    anchor_aucs,
    deck_auc_work_bytes,
    deck_aucs,
)
from tests.evaluation.device_scoring.scoring_fixtures import (
    scoring_decks,
    scoring_rows,
)


def _brute_anchor(cosines: np.ndarray, mates: list[int], negatives: list[int]) -> float:
    """Mann-Whitney by definition, pair by pair."""
    if not mates or not negatives:
        return math.nan
    total = 0.0
    for mate in mates:
        for negative in negatives:
            if cosines[mate] > cosines[negative]:
                total += 1.0
            elif cosines[mate] == cosines[negative]:
                total += 0.5
    return total / (len(mates) * len(negatives))


def _brute_deck_aucs(unit, decks, pool, train, played, view) -> list[float]:
    """Each deck's mean anchor AUC under view, by definition."""
    result = []
    n = unit.shape[0]
    for deck in decks:
        values = []
        for anchor in deck:
            if view == DeckAucView.HELDOUT_ANCHOR and anchor in train:
                continue
            if view == DeckAucView.TRAIN_TIER and anchor not in train:
                continue
            mates = [m for m in deck if m != anchor]
            negatives = [r for r in range(n) if r in pool and r not in deck]
            if view == DeckAucView.TRAIN_TIER:
                mates = [m for m in mates if m in train]
                negatives = [r for r in negatives if r in train]
            if view == DeckAucView.PLAYED:
                negatives = [r for r in negatives if r in played]
            value = _brute_anchor(unit @ unit[anchor], mates, negatives)
            if not math.isnan(value):
                values.append(value)
        result.append(float(np.mean(values)) if values else math.nan)
    return result


def _unit(rows: int, width: int, seed: int, integer: bool = False) -> torch.Tensor:
    generator = np.random.default_rng(seed)
    if integer:
        # Small integers, not normalised: every dot product is an exact
        # integer, so equal scores tie exactly in any summation order
        vectors = generator.integers(0, 3, size=(rows, width)).astype(np.float64)
        return torch.tensor(vectors, dtype=torch.float64)
    vectors = generator.normal(size=(rows, width))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return torch.tensor(vectors, dtype=torch.float64)


class TestAnchorAucs:
    def test_mates_always_closer_scores_one(self) -> None:
        cosines = torch.tensor([[1.0, 0.9, 0.1, 0.2]], dtype=torch.float64)
        mates = torch.tensor([[False, True, False, False]])
        negatives = torch.tensor([[False, False, True, True]])
        assert anchor_aucs(cosines, mates, negatives).tolist() == [1.0]

    def test_hand_computed_with_a_tie(self) -> None:
        # Mates 0.5 and 0.0; negatives 0.5 and -1 -> 0.5 + 1 + 0 + 1 = 2.5 of 4
        cosines = torch.tensor([[1.0, 0.5, 0.0, 0.5, -1.0]], dtype=torch.float64)
        mates = torch.tensor([[False, True, True, False, False]])
        negatives = torch.tensor([[False, False, False, True, True]])
        assert anchor_aucs(cosines, mates, negatives).item() == pytest.approx(2.5 / 4)

    def test_no_mate_or_no_negative_is_nan(self) -> None:
        cosines = torch.zeros(2, 3, dtype=torch.float64)
        mates = torch.tensor([[False, False, False], [False, True, False]])
        negatives = torch.tensor([[False, False, True], [False, False, False]])
        assert torch.isnan(anchor_aucs(cosines, mates, negatives)).all()

    def test_matches_brute_force_with_ties(self) -> None:
        unit = _unit(30, 4, seed=1, integer=True)
        cosines = unit[:5] @ unit.T
        generator = torch.Generator().manual_seed(0)
        mates = torch.rand(5, 30, generator=generator) < 0.3
        negatives = ~mates & (torch.rand(5, 30, generator=generator) < 0.6)
        for anchor in range(5):
            mates[anchor, anchor] = negatives[anchor, anchor] = False
        expected = [
            _brute_anchor(
                cosines[a].numpy(),
                mates[a].nonzero().flatten().tolist(),
                negatives[a].nonzero().flatten().tolist(),
            )
            for a in range(5)
        ]
        assert np.allclose(anchor_aucs(cosines, mates, negatives).numpy(), expected)

    def test_mismatched_shapes_are_refused(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            anchor_aucs(
                torch.zeros(2, 3),
                torch.zeros(2, 4, dtype=torch.bool),
                torch.zeros(2, 3, dtype=torch.bool),
            )

    def test_non_bool_masks_are_refused(self) -> None:
        with pytest.raises(ValueError, match="bool"):
            anchor_aucs(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(2, 3))


class TestDeckAucs:
    DECKS = [[1, 2, 3, 4], [5, 6, 7], [2, 8, 9, 10, 11]]
    POOL = [r for r in range(1, 20)]  # row 0 is the sentinel
    TRAIN = [1, 2, 3, 5, 6, 8, 9, 12, 13, 14, 15]
    PLAYED = [1, 2, 3, 4, 5, 6, 7, 12, 13]

    def _scored(self, view: DeckAucView, integer: bool = False) -> tuple[list, list]:
        unit = _unit(20, 3, seed=2, integer=integer)
        rows = scoring_rows(20, self.POOL, self.TRAIN, self.PLAYED)
        got = deck_aucs(unit, scoring_decks(self.DECKS), rows, view).tolist()
        expected = _brute_deck_aucs(
            unit.numpy(),
            self.DECKS,
            set(self.POOL),
            set(self.TRAIN),
            set(self.PLAYED),
            view,
        )
        return got, expected

    @pytest.mark.parametrize("view", list(DeckAucView))
    def test_every_view_matches_brute_force(self, view: DeckAucView) -> None:
        got, expected = self._scored(view)
        assert np.allclose(got, expected, equal_nan=True)

    @pytest.mark.parametrize("view", list(DeckAucView))
    def test_every_view_matches_brute_force_with_ties(self, view: DeckAucView) -> None:
        got, expected = self._scored(view, integer=True)
        assert np.allclose(got, expected, equal_nan=True)

    def test_a_deck_with_no_heldout_anchor_is_nan(self) -> None:
        unit = _unit(6, 3, seed=3)
        rows = scoring_rows(6, train_tier=[0, 1, 2, 3, 4, 5])
        values = deck_aucs(
            unit, scoring_decks([[1, 2]]), rows, DeckAucView.HELDOUT_ANCHOR
        )
        assert torch.isnan(values).all()

    def test_chunking_does_not_change_the_result(self, monkeypatch) -> None:
        unit = _unit(20, 3, seed=4)
        rows = scoring_rows(20, self.POOL, self.TRAIN, self.PLAYED)
        decks = scoring_decks(self.DECKS)
        whole = deck_aucs(unit, decks, rows, DeckAucView.ALL)
        # 20 rows per anchor: one anchor per chunk
        monkeypatch.setattr(deck_auc, "_CHUNK_ENTRIES", 20)
        chunked = deck_aucs(unit, decks, rows, DeckAucView.ALL)
        assert torch.allclose(whole, chunked)

    def test_embeddings_of_another_row_count_are_refused(self) -> None:
        with pytest.raises(ValueError, match="rows"):
            deck_aucs(
                _unit(5, 3, seed=5),
                scoring_decks([[1, 2]]),
                scoring_rows(6),
                DeckAucView.ALL,
            )

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_cuda_float32_agrees_with_cpu_float64(self) -> None:
        unit = _unit(20, 3, seed=6)
        rows = scoring_rows(20, self.POOL, self.TRAIN, self.PLAYED)
        decks = scoring_decks(self.DECKS)
        device = torch.device("cuda")
        on_gpu = deck_aucs(
            unit.float().to(device),
            decks.moved_to(device),
            rows.moved_to(device),
            DeckAucView.ALL,
        )
        on_cpu = deck_aucs(unit, decks, rows, DeckAucView.ALL)
        assert torch.allclose(on_gpu.double().cpu(), on_cpu, atol=1e-5)


class TestDeckAucWorkBytes:
    def test_no_member_needs_nothing(self) -> None:
        assert deck_auc_work_bytes(100, 0, 8, 16, 4) == 0

    def test_one_chunk_of_few_members(self) -> None:
        one = deck_auc_work_bytes(100, 1, 8, 16, 4)
        assert one > 0
        assert deck_auc_work_bytes(100, 3, 8, 16, 4) == 3 * one

    def test_a_chunk_is_capped_whatever_the_member_count(self) -> None:
        rows = 1000
        full_chunk = deck_auc._CHUNK_ENTRIES // rows
        assert deck_auc_work_bytes(rows, 10**8, 8, 16, 4) == deck_auc_work_bytes(
            rows, full_chunk, 8, 16, 4
        )

    def test_a_game_wider_than_a_chunk_takes_one_anchor(self) -> None:
        rows = deck_auc._CHUNK_ENTRIES * 2
        assert deck_auc_work_bytes(rows, 50, 8, 16, 4) == deck_auc_work_bytes(
            rows, 1, 8, 16, 4
        )

    def test_wider_floats_rows_and_decks_cost_more(self) -> None:
        base = deck_auc_work_bytes(100, 10, 8, 16, 4)
        assert deck_auc_work_bytes(100, 10, 8, 16, 8) > base
        assert deck_auc_work_bytes(100, 10, 8, 64, 4) > base
        assert deck_auc_work_bytes(100, 10, 40, 16, 4) > base
