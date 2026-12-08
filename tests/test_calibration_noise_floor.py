"""Tests of the S2 simulation (calibration_strict_split_plan.md)."""
import numpy as np
import pandas as pd
import pytest

import scripts.calibration_noise_floor as nf


class TestTrueError:
    def test_a_map_equal_to_the_truth_has_no_error(self):
        rng = np.random.default_rng(0)
        s = rng.random(100_000)
        out = nf.true_errors(None, s, s, distinct=False)
        assert out["true_pos"] < 1e-3 and out["true_top"] < 1e-3 and abs(out["true_brier"]) < 1e-9

    def test_a_shifted_map_has_the_shift_as_its_error(self):
        rng = np.random.default_rng(0)
        s = rng.uniform(0.2, 0.6, 100_000)
        out = nf.true_errors(None, s + 0.1, s, distinct=False)
        assert out["true_pos"] == pytest.approx(0.1, abs=1e-3)
        assert out["true_brier"] > 0

    def test_distinct_values_group_by_the_mapped_value(self):
        mapped = np.repeat([0.2, 0.8], 500)
        truth = np.r_[np.full(500, 0.3), np.full(500, 0.7)]
        assert nf.binned_gap(mapped, truth, distinct=True) == pytest.approx(0.1)


class TestEstimators:
    def test_brier_estimate_subtracts_the_oracle_brier_in_expectation(self):
        rng = np.random.default_rng(1)
        g = rng.uniform(0.1, 0.9, 200_000)
        y = (rng.random(200_000) < g).astype(int)
        out = nf.estimators(y, g, g)
        assert abs(out["brier"]) < 5e-3 and out["top_ece"] < 0.02 and out["pos_ece"] < 0.02


class TestSimulate:
    def test_rows_cover_every_size_calibrator_and_draw(self):
        rng = np.random.default_rng(2)
        preds, labels = [], []
        for _ in range(4):
            p = rng.random(150)
            preds.append(np.column_stack([1 - p, p]))
            labels.append((rng.random(150) < p).astype(int))
        rows = nf.simulate("d", {"preds": preds, "labels": labels}, seed=0, n_draws=2)
        df = pd.DataFrame(rows)
        assert set(df.variant) == {"raw", "isotonic", "platt", "temperature", "beta"}
        assert set(df.n_c) == set(nf.SIZES) and set(df.draw) == {0, 1} and len(df) == 4 * 2 * 5
        assert df.true_pos.notna().all() and df.top_ece.between(0, 1).all()
