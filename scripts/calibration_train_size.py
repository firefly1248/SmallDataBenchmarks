"""E5: does the size of the training part A, with the calibration set C held fixed, move raw miscalibration and
what Platt gains? Stored B8 layout (block 1) on the binary datasets with c_min >= 1000, stored tuned
hyperparameters per outer fold, A subsampled to SIZES rows (stratified, nested prefixes of one order), C and test
rows as in B8. The "full" anchor is the stored B8 A-model, evaluated by the same code. Exploratory.

Usage: .venv/bin/python -m scripts.calibration_train_size --run [--models M ...] [--datasets D ...] [--n-jobs N]
       .venv/bin/python -m scripts.calibration_train_size --build --report
"""
import torch  # must precede catboost to win the OpenMP init race

import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmark.calibration import expected_calibration_error
from benchmark.checkpoints import CKPT_DIR, atomic_dump, ckpt_path
from config import N_INNER_FOLDS, RANDOM_STATE
from scripts.calibration_default_arm import PARALLEL as DEFAULT_PARALLEL
from scripts.calibration_default_arm import build_default, evaluate_p, fit_variant
from scripts.calibration_own_oof import fit_predict, outer_training_parts
from scripts.calibration_strict_split import BOOSTERS, PARALLEL, TWIN, population, split_indices
from scripts.calibration_strict_split import OUT_DIR as B8_DIR

OUT_DIR = os.path.join(CKPT_DIR, "train-size")
OUTPUT = "results/calibration_train_size"
DEFAULTS = tuple(f"default:{m}" for m in BOOSTERS)  # library defaults, no tuning: size-neutral control
MODELS = BOOSTERS + tuple(TWIN.values()) + DEFAULTS
SIZES = (125, 250, 500, 1000, 2000, 3000)
BLOCK = 1
VARIANTS = ("platt", "lr_prob_c1", "lr_logit_nopen")
METRICS = ("ece", "brier")
ARMS = {"tuned PR AUC": BOOSTERS, "twins": tuple(TWIN.values()), "library defaults": DEFAULTS}


def datasets() -> list[str]:
    pop = population()
    return sorted(pop[(pop.task == "binary") & (pop.c_min >= 1000)].dataset)


def stratified_order(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row order whose every prefix is stratified: rows are ranked by (rank within class + jitter) / class size."""
    key = np.empty(len(y))
    for k in np.unique(y):
        idx = np.flatnonzero(y == k)
        key[idx] = (rng.permutation(len(idx)) + rng.random(len(idx))) / len(idx)
    return np.argsort(key, kind="stable")


def fit_job(model, params, n_classes, cat_cols, threads, X_A, y_A, X_C, X_test):
    """Fit on A, score C and the test rows in one call."""
    n_c = len(X_C)
    X_pred = pd.concat([X_C, X_test], ignore_index=True)
    if model in DEFAULTS:
        p = build_default(model.split(":")[1], n_classes, cat_cols, threads).fit(X_A, y_A).predict_proba(X_pred)
    else:
        p = fit_predict(model, params, n_classes, cat_cols, threads, X_A, y_A, X_pred)
    return p[:n_c], p[n_c:]


def fit_cell(model, dataset, stored, n_jobs):
    """{(q, size): {"C_scores", "C_labels", "test_scores": per outer fold lists, "n_a": [rows of A per fold]}}."""
    parts, n_classes, cat_cols = outer_training_parts(dataset, stored)
    n_at_once, threads = (DEFAULT_PARALLEL[model.split(":")[1]] if model in DEFAULTS else PARALLEL[model])
    n_at_once = n_jobs or n_at_once
    splits = {fold: split_indices(y_train, BLOCK) for fold, _, y_train, _ in parts}
    sizes = [s for s in SIZES if s < min(len(a) for sp in splits.values() for a, _ in sp)]
    jobs, meta = [], []
    for fold, X_train, y_train, X_test in parts:
        for q, (a, c) in enumerate(splits[fold]):
            order = stratified_order(y_train[a], np.random.default_rng([RANDOM_STATE, fold, q]))
            for size in sizes + (["full"] if model in DEFAULTS else []):
                sub = a[order[:size]] if size != "full" else a
                assert np.unique(y_train[sub]).size == n_classes, (dataset, fold, q, size)
                jobs.append((model, stored["best_params"][fold], n_classes, cat_cols, threads, X_train.iloc[sub],
                             y_train[sub], X_train.iloc[c], X_test))
                meta.append((fold, q, size, len(sub), y_train[c]))
    preds = Parallel(n_jobs=n_at_once)(delayed(fit_job)(*j) for j in jobs)
    entries = {}
    for (fold, q, size, n_a, y_c), (p_c, p_t) in zip(meta, preds):
        e = entries.setdefault((q, size), {"C_scores": [], "C_labels": [], "test_scores": [], "n_a": []})
        assert len(e["C_scores"]) == fold  # folds arrive in order
        e["C_scores"].append(p_c), e["C_labels"].append(y_c), e["test_scores"].append(p_t), e["n_a"].append(n_a)
    return entries


def stored_path(model: str) -> str:
    """Checkpoint of the tuned model whose labels and folds the entry follows (defaults share their booster's)."""
    return ckpt_path(model.split(":")[1] if model in DEFAULTS else model)


def entry_path(model: str) -> str:
    return os.path.join(OUT_DIR, f"{model.replace(':', '_')}.joblib")


def run(models, dsets, n_jobs):
    os.makedirs(OUT_DIR, exist_ok=True)
    for model in models:
        stored, path = joblib.load(stored_path(model)), entry_path(model)
        done = joblib.load(path) if os.path.exists(path) else {}
        for d in dsets:
            if d in done:
                continue
            start = time.perf_counter()
            done[d] = fit_cell(model, d, stored[d], n_jobs)
            atomic_dump(done, path)
            print(f"{model:18s} {d:24s} {time.perf_counter() - start:7.1f}s", flush=True)
        del stored


def evaluate_entry(entry, test_labels) -> list[dict]:
    """Raw and calibrated metrics of one entry (per outer fold lists), plus the raw ECE on the pooled C rows."""
    folds = range(len(entry["test_scores"]))
    rows = []
    c_y, c_p = np.concatenate(entry["C_labels"]), np.vstack(entry["C_scores"])
    probs = {"raw": list(entry["test_scores"])}
    for v in VARIANTS:
        maps = [fit_variant(v, entry["C_scores"][f], entry["C_labels"][f]) for f in folds]
        probs[v] = [m(entry["test_scores"][f]) for f, m in zip(folds, maps)]
    for v, p in probs.items():
        rows.append(dict(variant=v, **evaluate_p(test_labels, p, METRICS)) | ({"ece_c": expected_calibration_error(c_y, c_p)} if v == "raw" else {}))
    return rows


def build_csv():
    pop = population().set_index("dataset")
    rows = []
    for model in MODELS:
        grown = joblib.load(entry_path(model))
        full = {} if model in DEFAULTS else joblib.load(os.path.join(B8_DIR, f"{model}.joblib"))
        stored = joblib.load(stored_path(model))
        for d, entries in grown.items():
            labels = stored[d]["labels"]
            cells = entries if model in DEFAULTS else entries | {(q, "full"): full[d][(BLOCK, q)] for q in range(N_INNER_FOLDS)}
            for (q, size), e in cells.items():
                n_a = float(np.mean(e["n_a"])) if "n_a" in e else float(np.mean([len(x) for x in e["A_labels"]]))
                rows += [dict(model=model, dataset=d, q=q, size=str(size), n_a=n_a, c_min=pop.c_min[d]) | r
                         for r in evaluate_entry(e, labels)]
        del grown, full, stored
    pd.DataFrame(rows).to_csv(f"{OUTPUT}.csv", index=False)


def report(df=None) -> list[str]:
    df = pd.read_csv(f"{OUTPUT}.csv") if df is None else df
    order = [str(s) for s in SIZES] + ["full"]
    top = str(SIZES[-1])
    all_d = sorted(df.dataset.unique())
    common_d = sorted(set(df[df["size"] == top].dataset))
    df = df[df.dataset.isin(common_d)]
    out = ["E5, exploratory: A subsampled with C fixed. Dataset means over the models of an arm and the four splits (block 1).",
           "d_x = calibrator Brier minus raw Brier at the same A; Brier sums both classes (twice the single-class scale). full = the stored B8 A-model (9/16 of the rows); for library defaults, a refit on all of A.",
           "Hyperparameters of the first two arms are the stored ones, tuned at full A and reused at every size, so size is confounded with complexity not scaled to it; the library-defaults arm is the size-neutral control.",
           "ECE_C is the raw ECE on the pooled C rows, a different and smaller sample than the test ECE; both are biased upward at finite n, do not read their gap as an effect.",
           "The direction of that bias is unknown: min_child_samples reaches 60 to 80 in some folds and class_weight balanced is in the stored configs of several folds, so raw ECE levels mix weighted and unweighted folds.",
           "Datasets have |C| of 1000 to 1875, so this says nothing about the small-C regime of B8. mushroom and mushroom-expanded are near-duplicates and near-separable; read the medians.",
           "With 7 or 8 datasets the only supportable statement is how many move the same way; no interval is given.",
           f"Table over the {len(common_d)} of {len(all_d)} datasets that have size {top}; left out: {', '.join(sorted(set(all_d) - set(common_d))) or 'none'}.", ""]
    for arm, models in ARMS.items():
        a = df[df.model.isin(models)]
        w = a.pivot_table(index=["dataset", "size"], columns="variant", values=["ece", "brier"], aggfunc="mean")
        w.columns = [f"{m}_{v}" for m, v in w.columns]
        w = w.reset_index()
        for v in VARIANTS:
            w[f"d_{v}"] = w[f"brier_{v}"] - w["brier_raw"]
        raw = a[a.variant == "raw"].groupby(["dataset", "size"], as_index=False)[["ece_c", "n_a"]].mean()
        w = w.merge(raw)
        out.append(f"{arm}")
        out.append(f"  {'size':>6s} {'n':>2s} {'mean A rows':>12s} {'raw ECE':>8s} {'median':>7s} {'ECE_C':>7s} {'raw Brier':>10s} {'median':>7s}"
                   f" {'d platt':>9s} {'median':>8s} {'d P1-style':>11s} {'median':>8s} {'d logit nopen':>14s} {'median':>8s}")
        for s in order:
            g = w[w["size"] == s]
            out.append(f"  {s:>6s} {len(g):2d} {g.n_a.mean():12.0f} {g.ece_raw.mean():8.4f} {g.ece_raw.median():7.4f} {g.ece_c.mean():7.4f}"
                       f" {g.brier_raw.mean():10.4f} {g.brier_raw.median():7.4f}"
                       f" {g.d_platt.mean():+9.4f} {g.d_platt.median():+8.4f} {g.d_lr_prob_c1.mean():+11.4f}"
                       f" {g.d_lr_prob_c1.median():+8.4f} {g.d_lr_logit_nopen.mean():+14.4f} {g.d_lr_logit_nopen.median():+8.4f}")
        for col, title in (("ece_raw", "raw ECE"), ("d_platt", "d platt")):
            out.append(f"  per dataset, {title} by size ({', '.join(order)}):")
            for d, g in w.groupby("dataset"):
                gg = g.set_index("size").reindex(order)
                out.append(f"    {d:22s} " + " ".join(f"{x:+.4f}" for x in gg[col]))
        out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--build", action="store_true", help="evaluate the checkpoints into the csv")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=None, help="fits at once; default is B8's table per model")
    a = ap.parse_args()
    if a.run:
        run(a.models, a.datasets or datasets(), a.n_jobs)
    if a.build:
        build_csv()
    if a.report:
        lines = report()
        open(f"{OUTPUT}.txt", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
