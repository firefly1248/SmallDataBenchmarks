"""Tests of calibration_default_arm_plan.md: the log-loss floor, the P1 statistic, the P1-style calibrators,
the default builders, the fit layout and the contrast helpers."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import scripts.calibration_default_arm as da
from scripts.calibration_strict_split import Frame, split_indices
from config import RANDOM_STATE


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = np.clip(0.5 + 0.35 * (2 * y - 1) * rng.beta(2, 3, n) + rng.normal(0, 0.1, n), 1e-4, 1 - 1e-4)
    return np.column_stack([1 - s, s]), y


def test_log_loss_eps_is_float64_eps_whatever_the_dtype():
    y = np.array([1, 0, 1])
    p = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)  # first row is an exact error
    assert da.log_loss_eps(y, p) == pytest.approx(-np.log(np.finfo(np.float64).eps) / 3, rel=1e-12)
    hand = -np.mean(np.log(np.maximum(p.astype(np.float64)[np.arange(3), y], 2.220446049250313e-16)))
    assert da.log_loss_eps(y, p) == pytest.approx(hand, rel=1e-12)


def test_evaluate_p_adds_the_floors():
    prob, y = synthetic()
    out = da.evaluate_p([y], [prob], ("brier", "log_loss_1e-12", "log_loss_eps"))
    assert set(out) == {"brier", "log_loss_1e-12", "log_loss_eps"}
    assert out["log_loss_eps"] == pytest.approx(out["log_loss_1e-12"], rel=1e-9)  # no score below 1e-12


def test_p1_relative_rule():
    base = np.array([1.0, 0.0, 0.005, 2.0])
    new = np.array([0.9, 0.5, 0.004, 2.0 + 1e-13])
    rel = da.p1_relative(base, new)  # zero baseline dropped, |d| < 1e-12 counted as 0
    assert rel == pytest.approx([-10.0, -20.0, 0.0])
    sens = da.p1_relative(base, new, drop_below=0.01)
    assert sens == pytest.approx([-10.0, 0.0])
    assert "improved   50 %" in da.p1_summary(sens, 4)


def test_p1_table_uses_average_rows_against_raw_full():
    rows = []
    for d in range(3):
        for b in (1, 2):
            for split in (0, 1, "avg"):
                for v, val in (("raw_A", 1.0), ("platt", 0.8)):
                    rows.append(dict(model="m", dataset=f"d{d}", block=b, split=split, size="full", variant=v, brier=val))
            rows.append(dict(model="m", dataset=f"d{d}", block=b, split="avg", size="full", variant="raw_full", brier=0.9))
    long = pd.DataFrame(rows)
    datasets = ["d0", "d1", "d2"]
    cells = da.p1_table(long, ("m",), ("platt",), "brier", "raw_A", datasets, 1e-12)[0]
    avg = da.p1_table(long, ("m",), ("platt",), "brier", "raw_full", datasets, 1e-12)[0]
    assert "cells 12 of 12" in cells and "cells 6 of 6" in avg
    assert "-11.1 %" in avg


def test_fit_lr_c1_is_p1s_code_path_and_the_newton_solve():
    prob, y = synthetic()
    s = prob[:, 1]
    mine = da.fit_lr("lr_prob_c1", prob, y)(prob)
    theirs = LogisticRegression(random_state=RANDOM_STATE).fit(s.reshape(-1, 1), y).predict_proba(s.reshape(-1, 1))
    assert np.abs(mine - theirs).max() < 1e-12
    assert mine.sum(axis=1) == pytest.approx(1.0)
    w = da.newton_lr(s, y.astype(float))
    assert np.abs(mine[:, 1] - 1 / (1 + np.exp(-(w[0] * s + w[1])))).max() < 1e-4


def test_fit_lr_casts_float32_and_flags_separable_sets():
    prob, y = synthetic()
    assert np.allclose(da.fit_lr("lr_prob_c1", prob.astype(np.float32), y)(prob.astype(np.float32)),
                       da.fit_lr("lr_prob_c1", prob.astype(np.float32).astype(np.float64), y)(prob), atol=1e-9)
    s = np.where(y == 1, 0.7, 0.3)
    sep = np.column_stack([1 - s, s])
    for name in da.LR_VARIANTS[:3]:
        assert da.fit_lr(name, sep, y).separable
        assert not da.fit_lr(name, prob, y).separable


def test_logit_variant_clips_at_the_repo_floor():
    prob, y = synthetic()
    prob[:5] = [[0.0, 1.0]] * 5
    out = da.fit_lr("lr_logit_nopen", prob, y)(prob)
    assert np.isfinite(out).all()


def test_isotonic_p1_emits_exact_zero_and_one():
    prob, y = synthetic()
    out = da.fit_isotonic_p1(prob, y)(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert out.min() == 0.0 or out.max() == 1.0 or out.sum(axis=1) == pytest.approx(1.0)
    pure = da.fit_isotonic_p1(np.column_stack([1 - np.linspace(0, 1, 50), np.linspace(0, 1, 50)]), np.r_[np.zeros(25), np.ones(25)].astype(int))
    got = pure(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert got[0, 1] == 0.0 and got[1, 1] == 1.0


def test_default_builders_predict_and_catboost_is_bare():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("abcde"))
    y = (X.a + rng.normal(0, 0.5, 120) > 0).astype(int).to_numpy()
    for model in ("nb", "knn", "hgb", "random_forest", "lgbm", "xgboost"):
        p = da.build_default(model, 2, [], da.PARALLEL[model][1]).fit(X, y).predict_proba(X)
        assert p.shape == (120, 2) and np.isfinite(p).all(), model
    params = da.build_default("catboost", 2, [], 3).get_params()
    assert params["prior_start"] is False and "bootstrap_type" not in params and "loss_function" not in params
    assert params["thread_count"] == 3


def test_a_c_test_partition_and_one_full_fit_per_fold():
    y = np.random.default_rng(1).integers(0, 3, 160)
    for block in (1, 2):
        for a, c in split_indices(y, block):
            assert np.array_equal(np.sort(np.r_[a, c]), np.arange(len(y))) and not set(a) & set(c)

    class Counting:
        fits = 0

        def fit(self, X, y):
            Counting.fits += 1
            self.n = len(y)
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    X = pd.DataFrame({"a": np.arange(40.0)})
    parts = [(f, X, np.zeros(40, dtype=int), X.iloc[:10], None) for f in range(4)]
    out = da.fit_full((Counting, 1), parts)
    assert Counting.fits == 4 and len(out["test_scores"]) == 4 and out["test_scores"][0].shape == (10, 2)


def long_frame(gap):
    rows = []
    for d in range(10):
        for b in (1, 2):
            for v, val in (("raw_A", 0.30), ("platt", 0.30 + gap * (d + 1) / 10), ("beta", 0.30)):
                rows.append(dict(model="m", dataset=f"d{d}", block=b, split="avg", size="full", variant=v, brier=val))
    return pd.DataFrame(rows)


def test_family_helpers_on_known_differences():
    fr = Frame(long_frame(-0.01), None, (1, 2))
    datasets = [f"d{i}" for i in range(10)]
    tests = da._tests(fr, [("platt", ("m",), "platt", "raw_A"), ("beta", ("m",), "beta", "raw_A")], "brier", datasets)
    assert tests["platt"]["mean"] == pytest.approx(-0.0055) and tests["platt"]["wins"] == 10
    assert tests["beta"]["all_zero"] and tests["beta"]["level"]
    held = da._block("F", tests)
    assert "Holm p" in held[1]
    nl = da._tests(fr, [("platt", ("m",), "platt", "raw_A")], "brier", datasets, level=False)
    assert not nl["platt"]["level"]


def test_cell_rows_without_lr_variants_on_multiclass():
    rng = np.random.default_rng(0)
    labels = [rng.integers(0, 3, 60) for _ in range(4)]

    def scores(n):
        e = np.exp(rng.normal(size=(n, 3)))
        return e / e.sum(axis=1, keepdims=True)

    entries = {(1, q): {"C_idx": [None] * 4, "C_labels": [rng.integers(0, 3, 90) for _ in range(4)],
                        "C_scores": [scores(90) for _ in range(4)], "test_scores": [scores(60) for _ in range(4)]}
               for q in range(4)}
    for q in range(4):
        for f in range(4):
            entries[(1, q)]["C_labels"][f][:3] = [0, 1, 2]
    rows = da.cell_rows("m_default", "d", 1, entries, labels, [scores(60) for _ in range(4)], 3, ("isotonic", "platt") + da.LR_VARIANTS,
                        ("brier", "log_loss_eps"))
    variants = {r["variant"] for r in rows}
    assert variants == {"raw_A", "isotonic", "platt", "raw_full"}
    assert sum(r["split"] == "avg" for r in rows) == 4
