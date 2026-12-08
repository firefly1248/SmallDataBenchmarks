"""Tests for the helpers of the calibration analysis scripts."""
import numpy as np
import pytest

from scripts.calibration_parametric import tiebreak_ranks
from scripts.calibration_set_size import allocation, draw


class TestTiebreakRanks:
    def test_breaks_calibrated_ties_by_the_raw_score(self):
        calibrated = np.array([[0.2], [0.2], [0.5], [0.2]])
        raw = np.array([[0.30], [0.10], [0.90], [0.20]])
        assert tiebreak_ranks(calibrated, raw)[:, 0].tolist() == [3, 1, 4, 2]

    def test_merges_scores_within_the_rounding(self):
        calibrated = np.array([[0.2], [0.2 + 1e-15]])
        raw = np.array([[0.1], [0.1]])
        assert len(set(tiebreak_ranks(calibrated, raw)[:, 0])) == 1


class TestAllocation:
    @pytest.mark.parametrize("counts, n", [([300, 90, 3, 1], 50), ([100, 100, 100], 50), ([40, 10], 50)])
    def test_sums_to_n_and_never_exceeds_a_class(self, counts, n):
        alloc = allocation(np.array(counts), n)
        assert alloc.sum() == n and (alloc <= counts).all() and (alloc >= 1).all()

    def test_is_proportional_in_the_rows_left(self):
        assert allocation(np.array([300, 100]), 42).tolist() == [31, 11]


class TestDraw:
    def test_is_stratified_sorted_and_reproducible(self):
        y = np.r_[np.zeros(300), np.ones(100)].astype(int)
        a, b = draw(y, 50, 3), draw(y, 50, 3)
        assert (a == b).all() and (np.diff(a) > 0).all() and len(a) == 50
        assert np.bincount(y[a]).tolist() == allocation(np.bincount(y), 50).tolist()
        assert not (draw(y, 50, 4) == a).all()
