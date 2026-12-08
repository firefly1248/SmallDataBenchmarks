"""Calibration metrics and post-hoc calibrators over stored predictions.

PR AUC measures ranking only: a model that scores every positive above every
negative is perfect regardless of whether its 0.9 means 90 %. The metrics
here read the probabilities themselves, and the calibrators try to repair them
without refitting anything.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, log_softmax, logit
from sklearn.isotonic import IsotonicRegression, isotonic_regression
from sklearn.metrics import brier_score_loss

Folds = list[tuple[np.ndarray, np.ndarray]]


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Multiclass Brier score, 0 (perfect) to 2.

    ``labels`` comes from the width of ``y_prob``, so a test fold missing a
    class still scores against the full trained label set — the same reasoning
    as ``benchmark.metrics.pr_auc_score``.
    """
    return float(brier_score_loss(y_true, y_prob,
                                  labels=np.arange(y_prob.shape[1]),
                                  scale_by_half=False))


def confidence_gap(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean top-class probability minus the share of rows whose top class is right.

    Negative: underconfident. ECE reads the size of the miscalibration; this reads
    its direction.
    """
    return float(y_prob.max(axis=1).mean() - (y_prob.argmax(axis=1) == y_true).mean())


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Top-label ECE: |confidence - accuracy| per bin, weighted by bin size.

    Bins are equal-width over the confidence range actually observed, not over
    [0, 1]: a 3-class model never predicts below 1/3, so fixed [0, 1] bins would
    spend the lower third on empty bins and read the rest at a third of the
    resolution.
    """
    confidence = y_prob.max(axis=1)
    correct = (y_prob.argmax(axis=1) == y_true).astype(float)

    edges = np.linspace(confidence.min(), confidence.max(), n_bins + 1)
    binned = np.digitize(confidence, edges[1:-1])

    # Per bin, size * |mean confidence - mean accuracy| is the difference of the
    # two sums, so the bin sizes never have to be divided out.
    gap = np.abs(np.bincount(binned, weights=confidence, minlength=n_bins)
                 - np.bincount(binned, weights=correct, minlength=n_bins))
    return float(gap.sum() / len(confidence))


def classwise_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Classwise ECE (Kull et al. 2019): per class, the binned gap between its one-vs-rest
    score and its frequency, averaged over classes.

    Bins are equal-mass: the rows sorted by the class score, cut into ``n_bins`` groups of
    near-equal size. Tied scores can straddle a cut, so each row's hit is replaced by its
    tie group's hit rate: the result does not depend on the order of the rows.
    """
    gaps = []
    for k in range(y_prob.shape[1]):
        _, group, count = np.unique(y_prob[:, k], return_inverse=True, return_counts=True)
        hit = (np.bincount(group, weights=(y_true == k).astype(float)) / count)[group]
        order = np.argsort(y_prob[:, k], kind="stable")
        score, hit = y_prob[order, k], hit[order]
        gaps.append(sum(abs(s.sum() - h.sum()) for s, h in
                        zip(np.array_split(score, n_bins), np.array_split(hit, n_bins))) / len(score))
    return float(np.mean(gaps))


def log_loss_floored(y_true: np.ndarray, y_prob: np.ndarray, floor: float = 1e-6) -> float:
    """Log loss with the true class's probability floored at 1e-6: isotonic can give a class
    exactly zero, which would make the loss infinite."""
    return float(-np.mean(np.log(np.maximum(y_prob[np.arange(len(y_true)), y_true], floor))))


def smooth_ece(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Top-label smooth ECE (Blasiok and Nakkiran 2024), ``relplot.smECE``: kernel smoothing
    in place of bins."""
    import relplot  # only the smooth-ECE analysis needs it
    return float(relplot.smECE(y_prob.max(axis=1), (y_prob.argmax(axis=1) == y_true).astype(float)))


def _cross_fitted(folds: Folds, fit: Callable) -> list[np.ndarray]:
    """Recalibrate each fold with a map fitted on the other folds only.

    Fitting on the fold being corrected would let the calibrator read the labels
    it is scored against, which reports a repair that does not exist out of
    sample.
    """
    out = []
    for i, (prob, _) in enumerate(folds):
        rest = folds[:i] + folds[i + 1:]
        apply = fit(np.vstack([p for p, _ in rest]),
                    np.concatenate([y for _, y in rest]))
        out.append(apply(prob))
    return out


def _normalise(prob: np.ndarray) -> np.ndarray:
    prob = np.clip(prob, 1e-12, None)
    return prob / prob.sum(axis=1, keepdims=True)


def fit_isotonic(prob: np.ndarray, y: np.ndarray) -> Callable:
    """Isotonic regression, one-vs-rest per class then renormalised.

    Free to bend the probabilities into any monotone shape. A class absent from the fitting
    rows is mapped to zero and survives only as the floor ``_normalise`` applies.
    """
    # sklearn merges scores closer than its dtype's resolution: 1e-6 on the
    # float32 the torch models emit, which ties scores the model kept apart.
    prob = prob.astype(np.float64)
    models = [
        IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        .fit(prob[:, k], (y == k).astype(float))
        for k in range(prob.shape[1])
    ]
    return lambda p: _normalise(
        np.column_stack([m.predict(p[:, k]) for k, m in enumerate(models)])
    )


def isotonic_calibrate(folds: Folds) -> list[np.ndarray]:
    """Cross-fitted ``fit_isotonic``."""
    return _cross_fitted(folds, fit_isotonic)


def _ivap(cal_scores: np.ndarray, cal_labels: np.ndarray,
          test_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inductive Venn-ABERS: the isotonic fit at a test point forced to 0 and to 1.

    This is what separates it from plain isotonic — the point being calibrated
    joins the calibration set before the fit, once with each label, so the pair
    brackets what a calibrator that already knew the answer would have said.
    Refitting once per test point is exact rather than approximated: equal
    scores merge into one weighted knot, so the fit is a weighted PAVA over the
    distinct scores and the inserted point is read straight off it.
    """
    scores, inverse = np.unique(cal_scores, return_inverse=True)
    weight = np.bincount(inverse).astype(float)
    label_sum = np.bincount(inverse, weights=cal_labels.astype(float))

    unique_test, back = np.unique(test_scores, return_inverse=True)
    at = np.searchsorted(scores, unique_test)
    merges = at < len(scores)
    merges[merges] = scores[at[merges]] == unique_test[merges]

    n = len(scores)
    bounds = np.empty((2, len(unique_test)))
    w_buf, sum_buf = np.empty(n + 1), np.empty(n + 1)
    for j, (k, merged) in enumerate(zip(at, merges)):
        if merged:
            size = n
            w_buf[:n], sum_buf[:n] = weight, label_sum
            w_buf[k] += 1.0
        else:
            size = n + 1
            w_buf[:k], sum_buf[:k] = weight[:k], label_sum[:k]
            w_buf[k] = 1.0
            w_buf[k + 1:size], sum_buf[k + 1:size] = weight[k:], label_sum[k:]
        for label in (0, 1):
            sum_buf[k] = (label_sum[k] if merged else 0.0) + label
            bounds[label, j] = isotonic_regression(
                sum_buf[:size] / w_buf[:size], sample_weight=w_buf[:size],
                y_min=0.0, y_max=1.0)[k]
    return bounds[0][back], bounds[1][back]


def fit_venn_abers(prob: np.ndarray, y: np.ndarray) -> Callable:
    """Venn-ABERS, one-vs-rest then renormalised.

    Applied exactly like ``fit_isotonic``, on the same isotonic machinery,
    so the two differ only in construction. What that buys is resolution: plain
    isotonic maps a whole score interval onto one plateau, where
    ``p1 / (1 - p0 + p1)`` still separates the points inside it. On binary
    problems the two columns' predictions already sum to one, up to the rounding
    in the model's own output, so this is the canonical one-column method; on
    multiclass the renormalisation is a heuristic.
    """
    def apply(p: np.ndarray) -> np.ndarray:
        columns = []
        for k in range(p.shape[1]):
            lower, upper = _ivap(prob[:, k], (y == k).astype(float), p[:, k])
            columns.append(upper / (1.0 - lower + upper))
        return _normalise(np.column_stack(columns))
    return apply


def venn_abers_calibrate(folds: Folds) -> list[np.ndarray]:
    """Cross-fitted ``fit_venn_abers``."""
    return _cross_fitted(folds, fit_venn_abers)


FLOOR = 1e-12
MAX_ITER = 1000


def _clip(prob: np.ndarray) -> np.ndarray:
    return np.clip(prob.astype(np.float64), FLOOR, 1 - FLOOR)


def _fit_sigmoid(features: np.ndarray, y: np.ndarray, bounds: list, x0: list) -> np.ndarray:
    """Weights of ``sigmoid(features @ w)`` minimizing the log loss against Platt's (1999)
    smoothed targets, by L-BFGS-B (scipy) with at most ``MAX_ITER`` iterations.

    The smoothing keeps the optimum finite on separable data, where plain maximum
    likelihood has none and the answer would depend on the solver's stopping rule.
    """
    n_pos = y.sum()
    target = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (len(y) - n_pos + 2))

    def loss(w):
        z = features @ w
        return np.logaddexp(0, z).sum() - target @ z, features.T @ (expit(z) - target)

    return minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": MAX_ITER}).x


def _one_vs_rest(features: Callable, bounds: list, x0: list) -> Callable:
    """A per-class sigmoid map: one-vs-rest then renormalized on multiclass data; on binary
    data only the positive column is fitted and the other is one minus it.

    A class with a single label in the fitting rows maps to the floor (never seen) or
    to one minus it (always seen), as isotonic does.
    """
    def fit(prob: np.ndarray, y: np.ndarray) -> Callable:
        prob = _clip(prob)
        columns = [1] if prob.shape[1] == 2 else range(prob.shape[1])
        params = {}
        for k in columns:
            target = (y == k).astype(float)
            params[k] = (None if target.min() == target.max()
                         else _fit_sigmoid(features(prob[:, k]), target, bounds, x0))

        def apply(p: np.ndarray) -> np.ndarray:
            p = _clip(p)
            out = np.column_stack([
                np.full(len(p), 1 - FLOOR if (y == k).all() else FLOOR) if params[k] is None
                else expit(features(p[:, k]) @ params[k])
                for k in columns])
            if p.shape[1] == 2:
                return _clip(np.column_stack([1 - out[:, 0], out[:, 0]]))
            return _normalise(out)

        apply.params = params
        return apply
    return fit


fit_platt = _one_vs_rest(
    lambda s: np.column_stack([logit(s), np.ones_like(s)]),
    bounds=[(0, 30), (-30, 30)], x0=[1.0, 0.0])
fit_platt.__doc__ = """Platt scaling on the log-odds of the class score: ``sigmoid(A * logit(s) + B)``.

A in [0, 30], so the map never reverses the ranking, and B in [-30, 30]. sklearn's
``method="sigmoid"`` fits the raw score instead.
"""

fit_beta = _one_vs_rest(
    lambda s: np.column_stack([np.log(s), -np.log1p(-s), np.ones_like(s)]),
    bounds=[(0, 30), (0, 30), (-30, 30)], x0=[1.0, 1.0, 0.0])
def slopes_on_bound(apply: Callable) -> tuple[int, int]:
    """(fits with a slope at its lower bound 0, fits) of a ``fit_platt`` / ``fit_beta`` map: the
    map is then flat in that class score, the ranking is lost and PR AUC falls to the prevalence."""
    fitted = [w for w in apply.params.values() if w is not None]
    n_slopes = len(fitted[0]) - 1 if fitted else 0
    return sum(bool((w[:n_slopes] < 1e-6).any()) for w in fitted), len(fitted)


fit_beta.__doc__ = """Beta calibration (Kull et al. 2017): ``logit = c + a * ln(s) - b * ln(1 - s)``.

a, b in [0, 30] and c in [-30, 30]. Platt is the case a = b. On multiclass data the
one-vs-rest renormalization is a heuristic, as for Venn-ABERS.
"""


def scale_temperature(prob: np.ndarray, log_t: float) -> np.ndarray:
    """``softmax(log(s) / T)`` with T = exp(log_t)."""
    return _clip(np.exp(log_softmax(np.log(_clip(prob)) / np.exp(log_t), axis=1)))


def fit_temperature(prob: np.ndarray, y: np.ndarray) -> Callable:
    """Temperature scaling: ``scale_temperature`` with one T for all classes.

    T minimizes the log loss over the fitting rows by a bounded search over log T in
    [-3, 3]; ``apply.log_temperature`` keeps it, so a search that ends on a bound can be
    counted. On binary data it is Platt with B = 0 when the two columns are complementary; it
    reads both, so float32 rows that do not sum to one can order ties differently from the
    positive column alone.
    """
    log_prob = np.log(_clip(prob))
    rows = np.arange(len(y))
    log_t = minimize_scalar(
        lambda t: -log_softmax(log_prob / np.exp(t), axis=1)[rows, y].mean(),
        bounds=(-3, 3), method="bounded").x

    def apply(p: np.ndarray) -> np.ndarray:
        return scale_temperature(p, log_t)

    apply.log_temperature = log_t
    return apply


def platt_calibrate(folds: Folds) -> list[np.ndarray]:
    """Cross-fitted ``fit_platt``."""
    return _cross_fitted(folds, fit_platt)


def temperature_calibrate(folds: Folds) -> list[np.ndarray]:
    """Cross-fitted ``fit_temperature``."""
    return _cross_fitted(folds, fit_temperature)


def beta_calibrate(folds: Folds) -> list[np.ndarray]:
    """Cross-fitted ``fit_beta``."""
    return _cross_fitted(folds, fit_beta)
