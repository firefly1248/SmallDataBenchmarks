"""Roadmap numbers, Part C: does feature selection inside the outer fold help on real data?

Arms, all on the tuned CatBoost of results/best_params.csv, model "catboost" (131 datasets; not
catboost_uniform_start, the old uniform-start variant), with its parameters of the same outer fold:
  none    every feature
  filter  top-k by mutual information with the target (a univariate statistic)
  model   features whose CatBoost importance is at least q times the mean importance (sees the other features)
The stored parameters were tuned on all the features and are fixed for every arm. That favours "none":
the arm without selection runs on parameters tuned for exactly its case, the selecting arms on borrowed
ones (colsample_bylevel tuned for p features is applied to k), and the inner folds are the ones the
parameters were tuned on. A null or negative result for selection is therefore conservative; a positive one
is stronger.
k and q are chosen in the inner loop: the ranking is recomputed on every inner-train part and the
candidate that scores best on the inner-validation parts wins. Both grids contain "keep every feature"
(k = all, q = 0) and put it first, so a tie goes to keeping everything; then the arm equals none exactly.
Every ranking is fitted on the outer-train rows only. The leaky variants of the two selecting arms rank
the features on all rows of the dataset, test rows included, and reuse the k or q the proper arm chose; for
the model arm the number of features kept can differ, kept_model_leaky is stored.
The mutual information mixes the plug-in estimate for categorical columns with the nearest-neighbour one
for numeric columns; the scales differ, so the ranking on datasets with categoricals is approximate.

Usage: .venv/bin/python -m scripts.feature_selection_arms check    bupa only, writes into OUT_DIR
       .venv/bin/python -c 'from scripts.feature_selection_arms import main; main()' run [JOBS]   resumable per unit
       .venv/bin/python -c 'from scripts.feature_selection_arms import main; main()' analyse > results/feature_selection_arms_summary.txt
Delete OUT_DIR after any change of code or grids: unit files carry no version.
"""
import os
import sys
import time
from functools import cache
from math import ceil

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold

from benchmark.checkpoints import ckpt_path
from benchmark.data import datasets_to_run, load_data_df
from benchmark.encoding import CAT_STRATEGY_TREE, CatFeaturesEncoder
from benchmark.metrics import pr_auc_score
from benchmark.models.build import build_catboost
from benchmark.stats import wilcoxon_holm
from config import N_INNER_FOLDS, N_OUTER_FOLDS, RANDOM_STATE

OUT_DIR = "results/feature_selection"
K_FRACTIONS = (1.0, 0.75, 0.5, 0.25, 0.1)   # share of the features kept by the filter; all first
Q_FACTORS = (0.0, 0.25, 0.5, 1.0, 1.5)    # model arm keeps importance >= q * mean importance; q = 0 keeps all
INT_PARAMS = ("n_estimators", "depth", "min_data_in_leaf")
ARMS = ("none", "filter", "model", "filter_leaky", "model_leaky")
N_BOOT = 10_000


# ---------------------------------------------------------------- parameters, encoding, fits

@cache
def stored_params() -> dict:
    """{(dataset, fold): CatBoost arguments} from best_params.csv."""
    table = pd.read_csv("results/best_params.csv")
    table = table[table.model == "catboost"]
    out = {}
    for (dataset, fold), g in table.groupby(["dataset", "fold"]):
        out[dataset, fold] = {p: int(v) if p in INT_PARAMS else float(v) for p, v in zip(g.param, g.value)}
    return out


def fit(params, n_classes, cat_cols, X, y, cols):
    """CatBoost as the benchmark builds it, on one thread, on the columns ``cols`` of X."""
    model = build_catboost(params, n_classes, cat_cols)
    model.set_params(thread_count=1)
    return model.fit(X.iloc[:, cols], y)


def score(model, X, y, cols):
    return pr_auc_score(y, model.predict_proba(X.iloc[:, cols]))


# ---------------------------------------------------------------- rankings and selections

def rank_filter(X, y, params, n_classes, cat_cols):
    """Mutual information of every feature with the target, on the ordinal codes (missing: column median); constants 0."""
    Z = CatFeaturesEncoder(strategy=CAT_STRATEGY_TREE).fit(X).transform(X).reset_index(drop=True)
    Z = Z.fillna(Z.median()).fillna(0.0)
    mask = np.array([c in cat_cols for c in Z.columns])
    mi = mutual_info_classif(Z.to_numpy(), y, discrete_features=mask, random_state=RANDOM_STATE)
    return np.where(Z.nunique().to_numpy() > 1, mi, 0.0)  # the estimator jitters a constant column into a positive score


def rank_model(X, y, params, n_classes, cat_cols):
    """CatBoost's own importance, from a fit on all the features it is given."""
    model = fit(params, n_classes, cat_cols, X, y, np.arange(X.shape[1]))
    return np.asarray(model._model.get_feature_importance())


def labels_filter(n_features):
    return sorted({max(1, ceil(f * n_features)) for f in K_FRACTIONS}, reverse=True)


def labels_model(n_features):
    return list(Q_FACTORS)


def select_filter(scores, k):
    return np.sort(np.argsort(-scores, kind="stable")[:k])  # original column order: CatBoost depends on it


def select_model(scores, q):
    keep = np.flatnonzero(scores >= q * scores.mean())
    return keep if len(keep) else np.array([int(np.argmax(scores))])


SELECTION = {"filter": (rank_filter, labels_filter, select_filter),
             "model": (rank_model, labels_model, select_model)}


def choose(arm, X, y, params, n_classes, cat_cols):
    """The k or q with the best mean inner-validation PR AUC; the ranking is refitted on each inner-train part."""
    rank, labels, select = SELECTION[arm]
    inner = StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {label: [] for label in labels(X.shape[1])}
    for tr, va in inner.split(X, y):
        Xtr, Xva = X.iloc[tr].reset_index(drop=True), X.iloc[va].reset_index(drop=True)
        scores = rank(Xtr, y[tr], params, n_classes, cat_cols)
        done = {}  # the same columns under two labels are one fit
        for label in results:
            cols = select(scores, label)
            key = tuple(cols)
            if key not in done:
                done[key] = score(fit(params, n_classes, cat_cols, Xtr, y[tr], cols), Xva, y[va], cols)
            results[label].append(done[key])
    return max(results, key=lambda label: np.mean(results[label]))  # ties go to the first label: keep every feature


# ---------------------------------------------------------------- one outer fold, one dataset

def run_fold(X_train, y_train, X_test, y_test, params, n_classes, cat_cols):
    t0 = time.time()
    every = np.arange(X_train.shape[1])
    row = {"n_features": X_train.shape[1],
           "none": score(fit(params, n_classes, cat_cols, X_train, y_train, every), X_test, y_test, every)}
    X_all, y_all = pd.concat([X_train, X_test], ignore_index=True), np.concatenate([y_train, y_test])
    for arm, (rank, _, select) in SELECTION.items():
        label = choose(arm, X_train, y_train, params, n_classes, cat_cols)
        for name, (X_rank, y_rank) in ((arm, (X_train, y_train)), (f"{arm}_leaky", (X_all, y_all))):
            cols = select(rank(X_rank, y_rank, params, n_classes, cat_cols), label)
            row[name] = score(fit(params, n_classes, cat_cols, X_train, y_train, cols), X_test, y_test, cols)
            row[f"kept_{name}"] = len(cols)
        row[f"choice_{arm}"] = label
    row["seconds"] = time.time() - t0
    return row


def unit_path(dataset, fold):
    return os.path.join(OUT_DIR, f"{dataset}.fold{fold}.joblib")


def run_unit(dataset: str, fold: int) -> None:
    """One outer fold of one dataset: the unit of work, resumable."""
    if os.path.exists(unit_path(dataset, fold)):
        return
    X, y, cat_cols = load_data_df(dataset)
    n_classes = int(np.unique(y).size)
    tr, te = list(StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y))[fold]
    row = run_fold(X.iloc[tr].reset_index(drop=True), y[tr], X.iloc[te].reset_index(drop=True), y[te],
                   stored_params()[dataset, fold], n_classes, cat_cols)
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump(row, unit_path(dataset, fold) + ".tmp")
    os.replace(unit_path(dataset, fold) + ".tmp", unit_path(dataset, fold))
    print(f"{dataset} fold {fold}: " + " ".join(f"{a} {row[a]:.4f}" for a in ARMS) + f"  {row['seconds']:.0f}s", flush=True)


def run_unit_logged(dataset: str, fold: int) -> bool:
    """One failing unit must not stop the others; main reports the failed ones."""
    try:
        run_unit(dataset, fold)
        return True
    except Exception as exc:
        print(f"{dataset} fold {fold}: FAILED {type(exc).__name__}: {exc}", flush=True)
        return False


def order_by_size(datasets):
    """Largest first by the CPU time the stored tuning took: the tail of a run is then short units."""
    stored = joblib.load(ckpt_path("catboost"))
    return sorted(datasets, key=lambda d: -stored[d]["time"])


# ---------------------------------------------------------------- analysis

def paired_bootstrap(diff: np.ndarray, level=0.95):
    """Interval of the median difference, resampling datasets."""
    rng = np.random.default_rng(RANDOM_STATE)
    meds = np.median(diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))], axis=1)
    return np.quantile(meds, [(1 - level) / 2, 1 - (1 - level) / 2])


def contrast(name, a, b):
    diff = (a - b).to_numpy()
    lo, hi = paired_bootstrap(diff)
    p = 1.0 if np.all(diff == 0) else wilcoxon(diff).pvalue
    print(f"  {name:28s} n={len(diff)} (equal {int((diff == 0).sum())})  median {np.median(diff):+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f"  mean {diff.mean():+.4f}  ahead {int((diff > 0).sum())} behind {int((diff < 0).sum())}  p_raw {p:.4g}")


def population() -> list[str]:
    """The published population of the benchmark (duplicates and trivial datasets dropped), in run order."""
    from benchmark.results import scores as published
    keep = set(published(automl=True).dataset)
    return [d for d in datasets_to_run() if d in keep]


def analyse():
    rows, missing = [], []
    for dataset in population():
        folds = [unit_path(dataset, f) for f in range(N_OUTER_FOLDS)]
        if not all(os.path.exists(f) for f in folds):
            missing.append(dataset)
            continue
        folds = [joblib.load(f) for f in folds]
        rows.append({"dataset": dataset, "n_features": folds[0]["n_features"],
                     **{a: np.mean([f[a] for f in folds]) for a in ARMS},
                     **{f"fold{i}_{a}": f[a] for i, f in enumerate(folds) for a in ARMS},
                     **{f"kept_{a}": np.mean([f[f"kept_{a}"] for f in folds]) for a in ARMS[1:]},
                     "keep_all_filter": sum(f["kept_filter"] == f["n_features"] for f in folds),
                     "keep_all_model": sum(f["kept_model"] == f["n_features"] for f in folds),
                     "seconds": sum(f["seconds"] for f in folds)})
    pop = pd.DataFrame(rows)
    pop.to_csv("results/feature_selection_arms.csv", index=False)
    stored = joblib.load(ckpt_path("catboost"))
    offenders = [r.dataset for r in pop.itertuples() if abs(r.none - np.mean(stored[r.dataset]["scores"])) > 1e-9]
    print(f"population: {len(pop)} datasets of {len(population())} published (duplicates and trivial dropped), "
          f"4 outer folds, weighted PR AUC; not run or incomplete: {missing or 'none'}")
    print(f"arm none against the stored catboost scores: {len(offenders)} datasets differ by more than 1e-9 {offenders or ''}")
    pop = pop.set_index("dataset")
    print("means " + ", ".join(f"{a} {pop[a].mean():.4f}" for a in ARMS))
    print("\ncontrasts (a minus b), median over datasets with a paired bootstrap interval:")
    for a, b in (("filter", "none"), ("model", "none"), ("model", "filter")):
        contrast(f"{a} - {b}", pop[a], pop[b])
    print("\nWilcoxon with Holm over the family of three contrasts:")
    print(wilcoxon_holm(pop[["none", "filter", "model"]]).loc[[("filter", "none"), ("model", "none"), ("model", "filter")]])
    print("\nselection before the split (ranking on all rows of the dataset), whole population:")
    for arm in ("filter", "model"):
        contrast(f"{arm}_leaky - none", pop[f"{arm}_leaky"], pop["none"])
        contrast(f"{arm}_leaky - {arm}", pop[f"{arm}_leaky"], pop[arm])
    print("Wilcoxon with Holm over the family of three, leaky arms against none and each other:")
    print(wilcoxon_holm(pop[["none", "filter_leaky", "model_leaky"]]).loc[
        [("filter_leaky", "none"), ("model_leaky", "none"), ("model_leaky", "filter_leaky")]])
    print("\nkept features, mean share of the features: " +
          ", ".join(f"{a} {np.mean(pop[f'kept_{a}'] / pop.n_features):.2f}" for a in ARMS[1:]))
    print(f"outer folds where the arm kept every feature (so equals none): filter {int(pop.keep_all_filter.sum())}, "
          f"model {int(pop.keep_all_model.sum())} of {4 * len(pop)}")
    if missing or offenders:
        sys.exit(1)


def main():
    mode = sys.argv[1]
    if mode == "check":
        for fold in range(N_OUTER_FOLDS):
            run_unit("bupa", fold)
    elif mode == "run":
        jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 14
        done = Parallel(n_jobs=jobs)(delayed(run_unit_logged)(d, f) for d in order_by_size(population())
                                     for f in range(N_OUTER_FOLDS))
        print(f"units failed: {done.count(False)} of {len(done)}", flush=True)
        if False in done:
            sys.exit(1)
    else:
        analyse()


if __name__ == "__main__":
    main()
