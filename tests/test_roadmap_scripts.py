import numpy as np
import pandas as pd

from scripts import feature_selection_arms as fs
from scripts.roadmap_numbers import sign_table


def test_selections_keep_at_least_one_feature_and_rank_by_score():
    scores = np.array([0.1, 0.9, 0.5, 0.0])
    assert list(fs.select_filter(np.array([0.9, 0.1, 0.5]), 2)) == [0, 2]  # original column order
    assert list(fs.select_filter(scores, 4)) == [0, 1, 2, 3] and list(fs.select_model(scores, 0.0)) == [0, 1, 2, 3]
    assert list(fs.select_model(scores, 1.0)) == [1, 2]
    assert list(fs.select_model(np.ones(3), 1.5)) == [0]  # nothing passes: the best one stays
    assert fs.labels_filter(1) == [1] and fs.labels_filter(4) == [4, 3, 2, 1]


def test_stored_params_are_cast():
    p = fs.stored_params()["bupa", 0]
    assert isinstance(p["depth"], int) and isinstance(p["learning_rate"], float) and len(p) == 8


def test_run_fold_on_noise_plus_signal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 8)), columns=list("abcdefgh"))
    y = (X["a"] + 0.3 * rng.normal(size=200) > 0).astype(int).to_numpy()
    params = dict(learning_rate=0.1, n_estimators=30, depth=3, min_data_in_leaf=5, subsample=0.8,
                  colsample_bylevel=0.8, l2_leaf_reg=3.0, random_strength=1.0)
    row = fs.run_fold(X.iloc[:150].reset_index(drop=True), y[:150], X.iloc[150:].reset_index(drop=True), y[150:],
                      params, 2, [])
    assert all(0 <= row[a] <= 1 for a in fs.ARMS)
    assert row["kept_filter"] <= 8 and row["kept_model"] >= 1 and row["n_features"] == 8
    assert row["choice_filter"] in fs.labels_filter(8) and row["choice_model"] in fs.Q_FACTORS


def test_bootstrap_interval_contains_the_median():
    diff = np.random.default_rng(1).normal(0.01, 0.02, 60)
    lo, hi = fs.paired_bootstrap(diff)
    assert lo < np.median(diff) < hi


def test_sign_table_reads_sign_of_the_mean_and_holm():
    rng = np.random.default_rng(2)
    base = rng.normal(size=40)
    frame = pd.DataFrame({"a": base + 1.0 + 0.05 * rng.normal(size=40), "b": base, "c": base + 0.001 * rng.normal(size=40)})
    s = sign_table(frame)
    assert s["a", "b"] == 1 and s["a", "c"] == 1 and s["b", "c"] == 0


def test_proper_arms_do_not_see_the_test_rows():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(160, 6)), columns=list("abcdef"))
    y = (X["a"] + 0.5 * rng.normal(size=160) > 0).astype(int).to_numpy()
    params = dict(learning_rate=0.1, n_estimators=20, depth=3, min_data_in_leaf=5, subsample=0.8,
                  colsample_bylevel=0.8, l2_leaf_reg=3.0, random_strength=1.0)
    Xtr, Xte = X.iloc[:120].reset_index(drop=True), X.iloc[120:].reset_index(drop=True)
    one = fs.run_fold(Xtr, y[:120], Xte, y[120:], params, 2, [])
    other = fs.run_fold(Xtr, y[:120], Xte * -3.0, 1 - y[120:], params, 2, [])
    for key in ("choice_filter", "choice_model", "kept_filter", "kept_model"):
        assert one[key] == other[key]
