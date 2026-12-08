"""Tests for benchmark.calibration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sklearn.isotonic import IsotonicRegression

from benchmark.calibration import (
    _ivap,
    beta_calibrate,
    brier_score,
    classwise_ece,
    expected_calibration_error,
    fit_beta,
    fit_platt,
    fit_temperature,
    isotonic_calibrate,
    log_loss_floored,
    platt_calibrate,
    scale_temperature,
    slopes_on_bound,
    smooth_ece,
    temperature_calibrate,
    venn_abers_calibrate,
)

ALL = [isotonic_calibrate, venn_abers_calibrate, platt_calibrate, temperature_calibrate,
       beta_calibrate]
PARAMETRIC = [platt_calibrate, temperature_calibrate, beta_calibrate]

Y = np.array([0, 0, 1, 1])
CONFIDENT_RIGHT = np.array([[1.0, 0], [1, 0], [0, 1], [0, 1]])
CONFIDENT_WRONG = CONFIDENT_RIGHT[:, ::-1]


class TestBrierScore:
    def test_bounds(self):
        assert brier_score(Y, CONFIDENT_RIGHT) == 0.0
        assert brier_score(Y, CONFIDENT_WRONG) == 2.0

    def test_uninformative(self):
        assert brier_score(Y, np.full((4, 2), 0.5)) == pytest.approx(0.5)

    def test_scores_against_the_trained_label_set(self):
        """A fold missing a class must still be scored as 3-class."""
        prob = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1],
                         [0.1, 0.8, 0.1], [0.2, 0.7, 0.1]])
        expected = np.mean(np.sum((prob - np.eye(3)[Y]) ** 2, axis=1))
        assert brier_score(Y, prob) == pytest.approx(expected)


class TestExpectedCalibrationError:
    def test_confident_and_right_is_calibrated(self):
        assert expected_calibration_error(Y, CONFIDENT_RIGHT) == 0.0

    def test_confident_and_wrong_is_maximally_miscalibrated(self):
        assert expected_calibration_error(Y, CONFIDENT_WRONG) == pytest.approx(1.0)

    def test_coin_flip_predictor_is_calibrated(self):
        """Half right at 50 % confidence is honest, however useless."""
        assert expected_calibration_error(Y, np.full((4, 2), 0.5)) == 0.0

    def test_overconfidence_is_the_gap(self):
        """Claims 0.9, right half the time."""
        prob = np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.9, 0.1]])
        assert expected_calibration_error(Y, prob) == pytest.approx(0.4)

    def test_constant_confidence(self):
        """One occupied bin: the whole gap is that bin's."""
        prob = np.full((10, 2), 0.5)
        assert expected_calibration_error(np.zeros(10, dtype=int), prob) == pytest.approx(0.5)


def _overconfident(n=2000, sharpen=3.0, seed=0):
    """A binary model with real signal whose logits are inflated *sharpen* times."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(scale=0.15, size=n), 0.02, 0.98)
    p = 1 / (1 + np.exp(-np.log(p / (1 - p)) * sharpen))
    prob = np.column_stack([1 - p, p])
    return [(prob[i::4], y[i::4]) for i in range(4)]


def _mean_ece(folds, probs):
    return np.mean([expected_calibration_error(y, p) for p, (_, y) in zip(probs, folds)])


class TestPostHocCalibration:
    @pytest.mark.parametrize("calibrate", ALL)
    def test_repairs_an_overconfident_model(self, calibrate):
        folds = _overconfident()
        before = _mean_ece(folds, [p for p, _ in folds])
        assert _mean_ece(folds, calibrate(folds)) < before / 2

    @pytest.mark.parametrize("calibrate", ALL)
    def test_returns_distributions_of_the_same_shape(self, calibrate):
        folds = _overconfident(n=400)
        for (prob, _), out in zip(folds, calibrate(folds)):
            assert out.shape == prob.shape
            assert out.sum(axis=1) == pytest.approx(np.ones(len(out)))

    @pytest.mark.parametrize("calibrate", ALL)
    def test_calibrator_never_sees_the_fold_it_corrects(self, calibrate):
        """Flipping one fold's labels must leave that fold's own calibrated scores unchanged:
        a fit that reads the fold it corrects, or all four folds, would move them."""
        folds = _overconfident()
        poisoned = list(folds)
        prob, y = poisoned[0]
        poisoned[0] = (prob, 1 - y)
        np.testing.assert_array_equal(calibrate(poisoned)[0], calibrate(folds)[0])
        assert not np.array_equal(calibrate(poisoned)[1], calibrate(folds)[1])

    def test_handles_a_class_absent_from_the_fitting_folds(self):
        rng = np.random.default_rng(0)
        prob = rng.dirichlet(np.ones(3), size=400)
        y = prob.argmax(axis=1)
        y[y == 2] = 0            # class 2 is predicted, never observed
        folds = [(prob[i::4], y[i::4]) for i in range(4)]
        for calibrate in ALL:
            for out in calibrate(folds):
                assert np.isfinite(out).all()
                assert out.sum(axis=1) == pytest.approx(np.ones(len(out)))


def test_isotonic_keeps_float32_scores_apart():
    """Scores 1e-7 apart in float32 fall inside sklearn's merge tolerance for that dtype."""
    prob = np.array([[0.5, 0.5], [0.5 - 1e-7, 0.5 + 1e-7]] * 20, dtype=np.float32)
    y = np.array([0, 1] * 20)
    folds = [(prob, y)] * 4
    for out in isotonic_calibrate(folds):
        assert len(np.unique(out[:, 1])) == 2


class TestVennAbers:
    def test_matches_a_full_refit_per_test_point(self):
        """Coarse rounding forces ties, the case the knot merging has to get right."""
        rng = np.random.default_rng(1)
        cal = np.round(rng.uniform(size=80), 1)
        labels = (rng.uniform(size=80) < cal).astype(float)
        test = np.round(rng.uniform(size=15), 1)
        lower, upper = _ivap(cal, labels, test)
        for j, t in enumerate(test):
            for label, got in ((0, lower[j]), (1, upper[j])):
                fit = IsotonicRegression(y_min=0, y_max=1).fit(
                    np.append(cal, t), np.append(labels, label))
                assert got == pytest.approx(fit.predict([t])[0], abs=1e-12)

    def test_interval_is_ordered(self):
        rng = np.random.default_rng(2)
        cal = rng.uniform(size=200)
        lower, upper = _ivap(cal, (rng.uniform(size=200) < cal).astype(float),
                             rng.uniform(size=100))
        assert np.all(lower <= upper)

    def test_binary_is_the_canonical_one_column_method(self):
        """Both columns calibrated and renormalised must equal Venn-ABERS on column 1 alone."""
        folds = _overconfident(n=400)
        for i, out in enumerate(venn_abers_calibrate(folds)):
            rest = folds[:i] + folds[i + 1:]
            lower, upper = _ivap(np.concatenate([p[:, 1] for p, _ in rest]),
                                 np.concatenate([y for _, y in rest]), folds[i][0][:, 1])
            assert out[:, 1] == pytest.approx(upper / (1 - lower + upper), abs=1e-12)

    def test_keeps_more_ranking_than_isotonic(self):
        folds = _overconfident()

        def distinct(probs):
            return sum(len(np.unique(p[:, 1])) for p in probs)

        assert distinct(venn_abers_calibrate(folds)) > 2 * distinct(isotonic_calibrate(folds))


def _reference_fixture():
    """The data tests/data/calibration_reference.npz was computed on, at commit 8d78078."""
    rng = np.random.default_rng(12)
    y2 = rng.integers(0, 2, 600)
    p = np.clip(0.5 + 0.25 * (2 * y2 - 1) + rng.normal(scale=0.15, size=600), 0.02, 0.98)
    p = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))
    prob3 = rng.dirichlet(np.ones(3), size=600)
    y3 = np.array([rng.choice(3, p=r) for r in prob3])
    return {"binary": (np.column_stack([1 - p, p]), y2), "multiclass": (prob3, y3)}


@pytest.mark.parametrize("task", ["binary", "multiclass"])
@pytest.mark.parametrize("calibrate", [isotonic_calibrate, venn_abers_calibrate])
def test_refactor_keeps_the_stored_outputs(task, calibrate):
    prob, y = _reference_fixture()[task]
    folds = [(prob[i::4], y[i::4]) for i in range(4)]
    stored = np.load(Path(__file__).parent / "data" / "calibration_reference.npz")
    name = calibrate.__name__.removesuffix("_calibrate")
    np.testing.assert_allclose(np.vstack(calibrate(folds)), stored[f"{task}_{name}"],
                               rtol=0, atol=1e-12)


def _calibrated(n=20_000, seed=3):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < p).astype(int)
    prob = np.column_stack([1 - p, p])
    return [(prob[i::4], y[i::4]) for i in range(4)]


def _overconfident_3class(n=3000, sharpen=3.0, seed=4):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 3))
    true = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=r) for r in true])
    sharp = np.exp(sharpen * logits)
    prob = sharp / sharp.sum(axis=1, keepdims=True)
    return [(prob[i::4], y[i::4]) for i in range(4)]


class TestParametricCalibration:
    @pytest.mark.parametrize("calibrate", PARAMETRIC)
    def test_leaves_a_calibrated_model_calibrated(self, calibrate):
        folds = _calibrated()
        before = _mean_ece(folds, [p for p, _ in folds])
        assert _mean_ece(folds, calibrate(folds)) < before + 0.005

    @pytest.mark.parametrize("calibrate", PARAMETRIC)
    def test_repairs_an_overconfident_3class_model(self, calibrate):
        folds = _overconfident_3class()
        before = _mean_ece(folds, [p for p, _ in folds])
        out = calibrate(folds)
        assert _mean_ece(folds, out) < before / 2
        for o in out:
            assert o.sum(axis=1) == pytest.approx(np.ones(len(o)))

    @pytest.mark.parametrize("fit", [fit_platt, fit_beta])
    def test_separable_data_give_bounded_parameters_and_the_same_ranking(self, fit):
        rng = np.random.default_rng(5)
        s = np.concatenate([rng.uniform(0.01, 0.4, 200), rng.uniform(0.6, 0.99, 200)])
        y = np.repeat([0, 1], 200)
        apply = fit(np.column_stack([1 - s, s]), y)
        w = apply.params[1]
        assert np.isfinite(w).all() and np.all(np.abs(w) <= 30)
        test = rng.uniform(0.001, 0.999, 500)
        out = apply(np.column_stack([1 - test, test]))[:, 1]
        assert np.all(np.diff(out[np.argsort(test)]) >= 0)
        assert out[test > 0.5].min() > out[test < 0.5].max()

    @pytest.mark.parametrize("calibrate", PARAMETRIC)
    def test_binary_map_is_non_decreasing(self, calibrate):
        folds = _overconfident()
        for (prob, _), out in zip(folds, calibrate(folds)):
            order = np.argsort(prob[:, 1], kind="stable")
            assert np.all(np.diff(out[order, 1]) >= 0)

    def test_temperature_one_is_the_identity(self):
        prob = np.random.default_rng(6).dirichlet(np.ones(4), size=50)
        np.testing.assert_allclose(scale_temperature(prob, 0.0), prob, rtol=0, atol=1e-12)

    def test_temperature_undoes_the_sharpening(self):
        """Logits inflated 3 times: the fitted T is about 3."""
        folds = _overconfident_3class()
        apply = fit_temperature(np.vstack([p for p, _ in folds]),
                                np.concatenate([y for _, y in folds]))
        assert np.exp(apply.log_temperature) == pytest.approx(3.0, rel=0.15)


class TestSensitivityMetrics:
    def test_classwise_ece_bounds(self):
        assert classwise_ece(Y, CONFIDENT_RIGHT, n_bins=2) == 0.0
        assert classwise_ece(Y, CONFIDENT_WRONG, n_bins=2) == pytest.approx(1.0)

    def test_classwise_ece_reads_every_class(self):
        """Top-label ECE misses a class scored wrong below the top: classwise does not."""
        y = np.zeros(400, dtype=int)
        prob = np.tile([0.8, 0.2, 0.0], (400, 1))
        y[::5] = 1                     # class 1 is right a fifth of the time, as claimed
        assert classwise_ece(y, prob, n_bins=10) == pytest.approx(0.0, abs=1e-12)
        prob = np.tile([0.8, 0.0, 0.2], (400, 1))   # now class 2 claims what class 1 has
        assert classwise_ece(y, prob, n_bins=10) == pytest.approx((0.2 + 0.2) / 3)

    def test_log_loss_floor(self):
        assert log_loss_floored(Y, CONFIDENT_RIGHT) == 0.0
        assert log_loss_floored(Y, CONFIDENT_WRONG) == pytest.approx(-np.log(1e-6))

    def test_smooth_ece_tracks_miscalibration(self):
        calibrated = _calibrated()
        over = _overconfident()
        cal = smooth_ece(np.concatenate([y for _, y in calibrated]), np.vstack([p for p, _ in calibrated]))
        bad = smooth_ece(np.concatenate([y for _, y in over]), np.vstack([p for p, _ in over]))
        assert cal < 0.02 < bad


class TestClasswiseEce:
    def test_ignores_the_order_of_tied_rows(self):
        """A calibrated constant predictor scores 0 whatever the label order."""
        y = np.r_[np.ones(300), np.zeros(700)].astype(int)
        prob = np.column_stack([np.full(1000, 0.7), np.full(1000, 0.3)])
        shuffled = np.random.default_rng(0).permutation(1000)
        assert classwise_ece(y, prob) == pytest.approx(0.0)
        assert classwise_ece(y[shuffled], prob[shuffled]) == pytest.approx(0.0)


class TestBinaryFloat32:
    def test_platt_and_beta_keep_the_ranking_of_the_positive_column(self):
        """Float32 rows whose columns do not sum to one: the one-column maps stay monotone."""
        rng = np.random.default_rng(0)
        pos = rng.random(400).astype(np.float32)
        prob = np.column_stack([1 - pos + np.float32(3e-8) * rng.random(400).astype(np.float32), pos])
        y = (rng.random(400) < pos).astype(int)
        for fit in (fit_platt, fit_beta):
            out = fit(prob, y)(prob)[:, 1]
            order = np.argsort(prob[:, 1], kind="stable")
            assert (np.diff(out[order]) >= -1e-12).all()


class TestSlopesOnBound:
    def test_anti_ranked_scores_end_on_the_lower_bound(self):
        rng = np.random.default_rng(0)
        s = rng.random(500)
        y = (rng.random(500) < 1 - s).astype(int)
        for fit in (fit_platt, fit_beta):
            assert slopes_on_bound(fit(np.column_stack([1 - s, s]), y)) == (1, 1)

    def test_informative_scores_do_not(self):
        rng = np.random.default_rng(0)
        s = rng.random(500)
        y = (rng.random(500) < s).astype(int)
        assert slopes_on_bound(fit_platt(np.column_stack([1 - s, s]), y)) == (0, 1)
