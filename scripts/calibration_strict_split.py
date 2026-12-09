"""Calibration with disjoint train, calibration and test rows (calibration_strict_split_plan.md, B8).

Per model, dataset, outer fold, block and split: the stored configuration is refit on A (9/16 of
the dataset), a calibrator is fitted on the class scores of C (3/16) and applied to the outer test
rows (4/16). Class scores of C and of the test rows go to results/ckpt/strict-split/<model>.joblib;
every variant is recomputed from them without refits. Block 0 is the contamination diagnostic,
blocks 1 and 2 are primary. B8b (size sweep), the controls and the reliability tables run on block 1.

Usage: uv run python -m scripts.calibration_strict_split --check          (inputs, class coverage)
       uv run python -m scripts.calibration_strict_split --gate           (G0, G1, G2)
       uv run python -m scripts.calibration_strict_split --time           (ten datasets, projection)
       uv run python -m scripts.calibration_strict_split --blocks 1 [--models M ...] [--datasets D ...]
       uv run python -m scripts.calibration_strict_split --s1
       uv run python -m scripts.calibration_strict_split --report [--fresh]
       uv run python -m scripts.calibration_strict_split --audit
"""
import torch  # must precede catboost to win the OpenMP init race

import argparse
import json
import os
import time
import warnings
from functools import partial

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

from benchmark.calibration import (brier_score, classwise_ece, expected_calibration_error, fit_beta,
                                   fit_isotonic, fit_platt, fit_temperature, fit_venn_abers,
                                   log_loss_floored, slopes_on_bound, smooth_ece)
from benchmark.checkpoints import CKPT_DIR, atomic_dump, ckpt_path
from benchmark.metrics import pr_auc_score
from benchmark.plots import MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION
from benchmark.stats import holm
from config import N_INNER_FOLDS, N_OUTER_FOLDS, N_TRIALS, RANDOM_STATE
from scripts.calibration_own_oof import OUT_DIR as INNER_DIR
from scripts.calibration_own_oof import PARALLEL as B4_PARALLEL
from scripts.calibration_own_oof import fit_predict, inner_oof, outer_training_parts
from scripts.calibration_parametric import EXTRA, tiebreak_ranks
from scripts.calibration_set_size import draw

OUT_DIR = os.path.join(CKPT_DIR, "strict-split")
EVAL_DIR = os.path.join(OUT_DIR, "eval")
OUTPUT = "results/calibration_strict_split"
MODELS = ("catboost", "xgboost", "lgbm", "random_forest", "svc",
          "catboost_logloss", "xgboost_logloss", "lgbm_logloss")
NN_MODELS = ("resnet", "mlp")
BOOSTERS = ("catboost", "xgboost", "lgbm")
TWIN = {"catboost": "catboost_logloss", "xgboost": "xgboost_logloss", "lgbm": "lgbm_logloss"}
# (fits at once, threads per fit): B4's, plus the keys B4 did not run.
PARALLEL = B4_PARALLEL | {"xgboost_logloss": (16, 1), "lgbm_logloss": (16, 1), "mlp": (4, None)}
B4_PARALLEL.update(PARALLEL)  # B4's inner_oof reads its own module table; G2 recomputes with it for these keys
FITS = {"isotonic": fit_isotonic, "venn_abers": fit_venn_abers, "platt": fit_platt,
        "temperature": fit_temperature, "beta": fit_beta}
NO_VENN = ("isotonic", "platt", "temperature", "beta")
SIZES = (50, 100, 200, 400)
DRAWS = range(5)
MARGIN = 0.002
N_BOOT = 2_000
N_JOBS = 8
FULL = ("ece", "brier", "classwise_ece", "smooth_ece", "log_loss_1e-3", "log_loss", "prauc", "brier_rel", "brier_res")
LIGHT = ("ece", "brier", "classwise_ece", "log_loss_1e-3", "prauc")
S1_DATASETS = {"binary": ["monks1", "qsar-biodegradation", "thyroid-sick-euthyroid", "bupa",
                          "hill-valley-with-noise", "eeg-eye-state", "monks3", "blood-transfusion-service"],
               "multiclass": ["autoUniv-au6-1000", "thyroid-ann", "nursery-4class", "balance-scale",
                              "thyroid-sick", "volcanoes-b2", "autoUniv-au7-700", "mfeat-fourier"]}
S1_MODELS = ("catboost", "xgboost")
THREAD_PARAMS = ("n_jobs", "thread_count")


# ---------------------------------------------------------------- splits, population

def split_indices(y_train: np.ndarray, block: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four (A, C) index pairs of one block over an outer training part."""
    skf = StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE + block)
    return list(skf.split(np.zeros(len(y_train)), y_train))


def label_profile(y: np.ndarray) -> dict:
    """Label-only facts: class coverage of A and C in every fold, block and split, |C|, class counts in C."""
    n_classes = int(np.unique(y).size)
    outer = StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    covered = {0: True, 1: True, 2: True}
    c_sizes, c_counts = [], []
    for train_idx, _ in outer.split(np.zeros(len(y)), y):
        for block in covered:
            for a, c in split_indices(y[train_idx], block):
                ok = (np.unique(y[train_idx][a]).size == n_classes and np.unique(y[train_idx][c]).size == n_classes)
                covered[block] &= bool(ok)
                if block == 1:
                    c_sizes.append(len(c))
                    c_counts.append(np.bincount(y[train_idx][c], minlength=n_classes).min())
    return {"n_classes": n_classes, "c_min": int(min(c_sizes)), "min_class_c": int(min(c_counts)),
            **{f"covered_{b}": v for b, v in covered.items()}}


def profile(dataset: str) -> dict:
    from benchmark.data import load_data_df
    _, y, _ = load_data_df(dataset)
    return {"dataset": dataset} | label_profile(y)


def population(refresh: bool = False) -> pd.DataFrame:
    """The 108 calibration datasets with task, |C| and class coverage (cached under results/ckpt)."""
    path = os.path.join(OUT_DIR, "profile.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)
    os.makedirs(OUT_DIR, exist_ok=True)
    names = sorted(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
    pop = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(profile)(d) for d in names))
    pop["task"] = np.where(pop.n_classes == 2, "binary", "multiclass")
    pop.to_csv(path, index=False)
    return pop


def excluded() -> dict:
    path = os.path.join(OUT_DIR, "excluded.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def exclude(model: str, dataset: str, block: int, reason: str) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    out = excluded()
    out.setdefault(model, {})[f"{dataset}|{block}"] = reason
    json.dump(out, open(os.path.join(OUT_DIR, "excluded.json"), "w"), indent=1)


# ---------------------------------------------------------------- fitting

def fit_job(model, params, n_classes, cat_cols, threads, X_A, y_A, X_C, X_test, with_train):
    """Fit on A, score C and the test rows in one call (and A itself when asked)."""
    n_c, n_test = len(X_C), len(X_test)
    parts = [X_C, X_test] + ([X_A] if with_train else [])
    p = fit_predict(model, params, n_classes, cat_cols, threads, X_A, y_A, pd.concat(parts, ignore_index=True))
    return p[:n_c], p[n_c:n_c + n_test], (p[n_c + n_test:] if with_train else None)


def fit_cell(model, dataset, stored, block):
    """One (dataset, block): four splits x four outer folds; {q: entry} with per-fold lists."""
    parts, n_classes, cat_cols = outer_training_parts(dataset, stored)
    n_at_once, threads = PARALLEL[model]
    jobs, meta = [], []
    for fold, X_train, y_train, X_test in parts:
        for q, (a, c) in enumerate(split_indices(y_train, block)):
            assert np.unique(y_train[a]).size == n_classes == np.unique(y_train[c]).size, (dataset, fold, q)
            jobs.append((fold, q, a, c, y_train, X_train, X_test))
    start = time.perf_counter()
    preds = Parallel(n_jobs=n_at_once)(
        delayed(fit_job)(model, stored["best_params"][fold], n_classes, cat_cols, threads,
                         X_train.iloc[a], y_train[a], X_train.iloc[c], X_test, block == 1)
        for fold, q, a, c, y_train, X_train, X_test in jobs)
    wall = time.perf_counter() - start
    entries = {q: {"C_idx": [], "C_scores": [], "C_labels": [], "test_scores": [], "time": wall}
               | ({"A_labels": [], "A_scores": []} if block == 1 else {}) for q in range(N_INNER_FOLDS)}
    for (fold, q, a, c, y_train, *_), (p_c, p_t, p_a) in zip(jobs, preds):
        e = entries[q]
        e["C_idx"].append(c), e["C_scores"].append(p_c), e["C_labels"].append(y_train[c]), e["test_scores"].append(p_t)
        if block == 1:
            e["A_labels"].append(y_train[a]), e["A_scores"].append(p_a)
    return entries


def run(models, datasets, blocks):
    os.makedirs(OUT_DIR, exist_ok=True)
    pop = population().set_index("dataset")
    for model in models:
        stored, path = joblib.load(ckpt_path(model)), os.path.join(OUT_DIR, f"{model}.joblib")
        done = joblib.load(path) if os.path.exists(path) else {}
        for dataset in datasets:
            for block in blocks:
                if not pop.loc[dataset, f"covered_{block}"] or f"{dataset}|{block}" in excluded().get(model, {}):
                    continue
                if all((block, q) in done.get(dataset, {}) for q in range(N_INNER_FOLDS)):
                    continue
                for attempt in range(3):
                    try:
                        entries = fit_cell(model, dataset, stored[dataset], block)
                        break
                    except Exception as err:  # noqa: BLE001 - a failing cell is retried twice, then excluded
                        print(f"{model} {dataset} block {block} attempt {attempt + 1} failed: {err!r}", flush=True)
                else:
                    exclude(model, dataset, block, repr(err))
                    continue
                done.setdefault(dataset, {}).update({(block, q): e for q, e in entries.items()})
                atomic_dump(done, path)
                print(f"{model:18s} {dataset:40s} block {block} {entries[0]['time']:7.1f}s "
                      f"(tuning {stored[dataset]['time']:.0f}s)", flush=True)


# ---------------------------------------------------------------- calibrators and metrics

def honest_fit(name, c_scores, c_labels, idx=None):
    """The one path to a calibrator: fitted on the stored class scores of C, or on a subset of them."""
    if idx is not None:
        c_scores, c_labels = c_scores[idx], c_labels[idx]
    return FITS[name](c_scores, c_labels)


def exempt_fit(name, scores, labels):
    """Controls only: a calibrator fitted on rows other than C."""
    return FITS[name](scores, labels)


def murphy(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Reliability and resolution of the positive-class Brier score on equal-mass bins of the
    positive-class score, in the units of ``brier_score`` (twice the positive-class value, as it sums
    over both classes). Each row's outcome is replaced by its tie group's rate, so ties across a bin
    cut do not make the result depend on row order."""
    s, hit = prob[:, 1], (y == 1).astype(float)
    _, group, count = np.unique(s, return_inverse=True, return_counts=True)
    rate = (np.bincount(group, weights=hit) / count)[group]
    order = np.argsort(s, kind="stable")
    s, rate = s[order], rate[order]
    base, rel, res = hit.mean(), 0.0, 0.0
    for sb, rb in zip(np.array_split(s, n_bins), np.array_split(rate, n_bins)):
        rel += len(sb) * (sb.mean() - rb.mean()) ** 2
        res += len(sb) * (rb.mean() - base) ** 2
    return 2 * rel / len(s), 2 * res / len(s)


def evaluate(labels, probs, metrics=FULL) -> dict:
    """Metrics on the test rows: pooled over folds, except PR AUC (mean over folds)."""
    y, p = np.concatenate(labels), np.vstack(probs)
    funcs = {"ece": expected_calibration_error, "brier": brier_score, "classwise_ece": classwise_ece,
             "smooth_ece": smooth_ece, "log_loss_1e-3": partial(log_loss_floored, floor=1e-3),
             "log_loss": log_loss_floored}
    out = {m: f(y, p) for m, f in funcs.items() if m in metrics}
    if "prauc" in metrics:
        out["prauc"] = float(np.mean([pr_auc_score(l, pp) for l, pp in zip(labels, probs)]))
    if p.shape[1] == 2 and "brier_rel" in metrics:
        out["brier_rel"], out["brier_res"] = murphy(y, p)
    return out


def split_variants(entry, names):
    """Per outer fold, the A-model's raw test class scores and each calibrator's (fitted on C only)."""
    folds = range(len(entry["test_scores"]))
    out, flat = {"raw_A": list(entry["test_scores"])}, {}
    for name in names:
        maps = [honest_fit(name, entry["C_scores"][f], entry["C_labels"][f]) for f in folds]
        out[name] = [m(entry["test_scores"][f]) for f, m in zip(folds, maps)]
        if name in ("platt", "beta"):
            flat[name] = [slopes_on_bound(m) for m in maps]
    return out, flat


def reliability(labels, probs, n_bins=10):
    """Equal-mass deciles of the top-label confidence: (n, mean confidence, accuracy) per decile."""
    y, p = np.concatenate(labels), np.vstack(probs)
    order = np.argsort(p.max(axis=1), kind="stable")
    conf, hit = p.max(axis=1)[order], (p.argmax(axis=1) == y)[order].astype(float)
    return [(i, len(c), c.mean(), h.mean()) for i, (c, h) in
            enumerate(zip(np.array_split(conf, n_bins), np.array_split(hit, n_bins)))]


def cell_rows(model, dataset, block, entries, stored, n_classes):
    """All rows of one (model, dataset, block) from its stored class scores; and the reliability rows."""
    warnings.filterwarnings("ignore", message="The y_prob values do not sum to one")
    names = NO_VENN if block == 0 else tuple(FITS)
    test_labels = stored["labels"]
    base = dict(model=model, dataset=dataset, n_classes=n_classes,
                task="binary" if n_classes == 2 else "multiclass", block=block)
    rows, rel, per_q = [], [], {}
    for q in range(N_INNER_FOLDS):
        entry = entries[(block, q)]
        variants, flat = split_variants(entry, names)
        per_q[q] = variants
        for v, probs in variants.items():
            row = base | dict(variant=v, size="full", draw=0, split=q) | evaluate(test_labels, probs)
            if v in ("isotonic", "venn_abers") and n_classes == 2:
                row["prauc_tiebreak"] = float(np.mean([pr_auc_score(l, tiebreak_ranks(p, r)) for l, p, r in
                                                       zip(test_labels, probs, variants["raw_A"])]))
            if v in flat:
                row["flat_fits"], row["fits"] = sum(f for f, _ in flat[v]), sum(n for _, n in flat[v])
            rows.append(row)
        if block == 1:
            rows += _controls(base, entry, test_labels, q)
    rows = _average(rows, base)
    for v in ("raw_A",) + names:
        if block == 1:
            rel += [base | dict(variant=v, decile=d, n=n, confidence=c, accuracy=a) for d, n, c, a in
                    reliability(test_labels * N_INNER_FOLDS, [p for q in range(N_INNER_FOLDS) for p in per_q[q][v]])]
    if block != 0:
        rows += _averaged_variants(base, per_q, test_labels, names)
    rows.append(base | dict(variant="raw_full", size="full", draw=0, split="avg")
                | evaluate(test_labels, stored["preds"]))
    if block == 1:
        rows += _sweep(base, entries, test_labels)
    return rows, rel


def _controls(base, entry, test_labels, q):
    rows = []
    for name in ("isotonic", "platt"):
        maps = [exempt_fit(name, entry["A_scores"][f], entry["A_labels"][f]) for f in range(len(test_labels))]
        probs = [m(entry["test_scores"][f]) for f, m in enumerate(maps)]
        rows.append(base | dict(variant=f"insample_{name}", size="full", draw=0, split=q)
                    | evaluate(test_labels, probs))
    probs = [exempt_fit("isotonic", entry["test_scores"][f], test_labels[f])(entry["test_scores"][f])
             for f in range(len(test_labels))]
    rows.append(base | dict(variant="oracle_isotonic", size="full", draw=0, split=q)
                | evaluate(test_labels, probs, metrics=("brier",)))
    return rows


def _average(rows, base):
    """Add one 'avg' row per (variant, size, draw): the mean over the splits and the SD of brier."""
    frame = pd.DataFrame(rows)
    keys = ["variant", "size", "draw"]
    metrics = [c for c in frame.columns if c in FULL or c in ("prauc_tiebreak", "flat_fits", "fits")]
    mean = frame.groupby(keys)[metrics].mean().reset_index()
    mean["sd_split"] = frame.groupby(keys).brier.std(ddof=1).to_numpy()
    mean["split"] = "avg"
    return rows + [base | r for r in mean.to_dict("records")]


def _averaged_variants(base, per_q, test_labels, names):
    """bagged_raw and crossfit_<cal>: the mean over the four splits of the test class scores."""
    out = []
    for label, v in [("bagged_raw", "raw_A")] + [(f"crossfit_{n}", n) for n in names if n != "venn_abers"]:
        probs = [np.mean([per_q[q][v][f] for q in per_q], axis=0) for f in range(len(test_labels))]
        out.append(base | dict(variant=label, size="full", draw=0, split="avg") | evaluate(test_labels, probs))
    return out


def _sweep(base, entries, test_labels):
    """B8b: calibrators fitted on n_c rows drawn from C; the model and the test class scores are fixed."""
    out = []
    c_min = min(len(l) for q in range(N_INNER_FOLDS) for l in entries[(1, q)]["C_labels"])
    for n_c in (s for s in SIZES if s <= c_min):
        for seed in DRAWS:
            per_q = {name: [] for name in NO_VENN}
            for q in range(N_INNER_FOLDS):
                e = entries[(1, q)]
                idx = [draw(l, n_c, seed) for l in e["C_labels"]]
                for name in NO_VENN:
                    probs = [honest_fit(name, e["C_scores"][f], e["C_labels"][f], idx[f])(e["test_scores"][f])
                             for f in range(len(test_labels))]
                    per_q[name].append(evaluate(test_labels, probs, metrics=LIGHT))
            for name, results in per_q.items():
                frame = pd.DataFrame(results)
                out.append(base | dict(variant=name, size=str(n_c), draw=seed, split="avg")
                           | frame.mean().to_dict() | {"sd_split": frame.brier.std(ddof=1)})
    return out


def eval_model(model, blocks, fresh=False):
    """Cell rows of one model for the finished blocks, cached in results/ckpt/strict-split/eval."""
    os.makedirs(EVAL_DIR, exist_ok=True)
    cache_path = os.path.join(EVAL_DIR, f"{model}.joblib")
    cache = {} if fresh or not os.path.exists(cache_path) else joblib.load(cache_path)
    ckpt, stored = joblib.load(os.path.join(OUT_DIR, f"{model}.joblib")), joblib.load(ckpt_path(model))
    todo = [(d, b) for d, e in ckpt.items() for b in blocks
            if (d, b) not in cache and all((b, q) in e for q in range(N_INNER_FOLDS))]
    results = Parallel(n_jobs=N_JOBS)(
        delayed(cell_rows)(model, d, b, ckpt[d], stored[d], stored[d]["preds"][0].shape[1]) for d, b in todo)
    cache.update({key: res for key, res in zip(todo, results)})
    atomic_dump(cache, cache_path)
    return cache


# ---------------------------------------------------------------- gates

def check_inputs():
    """Step 1: the ten checkpoints hold the 108 datasets with finite scores; class coverage of every block."""
    pop = population()
    for model in MODELS + NN_MODELS:
        stored = joblib.load(ckpt_path(model))
        missing = [d for d in pop.dataset if d not in stored]
        bad = [d for d in pop.dataset if d in stored and not all(np.isfinite(p).all() for p in stored[d]["preds"])]
        print(f"{model:18s} datasets {len(pop) - len(missing)}/{len(pop)}  non-finite {len(bad)}", flush=True)
        assert not missing and not bad, (model, missing, bad)
    print("class coverage failures per block:",
          {b: list(pop.dataset[~pop[f"covered_{b}"]]) for b in (0, 1, 2)})
    for label, mask in [("c_min >= 50", pop.c_min >= 50), ("c_min >= 100", pop.c_min >= 100),
                        ("c_min >= 400", pop.c_min >= 400), ("all", pop.c_min >= 0)]:
        print(f"{label:14s} {mask.sum():3d} datasets ({(mask & (pop.task == 'binary')).sum()} binary, "
              f"{(mask & (pop.task == 'multiclass')).sum()} multiclass)")


def gate0():
    """G0: raw_full is the stored predictions; its pooled ECE reproduces B2's row where B2 has one."""
    b2 = pd.read_csv("results/calibration_parametric.csv")
    b2 = b2[b2.variant == "raw"].set_index(["model", "dataset"]).ece
    pop = population()
    for model in MODELS:
        label = EXTRA if model == "catboost_logloss" else MODEL_LABELS.get(model)
        stored, worst, checked = joblib.load(ckpt_path(model)), 0.0, 0
        for dataset in pop.dataset:
            e = stored[dataset]
            outer_training_parts(dataset, e)  # asserts the stored labels against the outer split
            if (label, dataset) in b2.index:
                ece = expected_calibration_error(np.concatenate(e["labels"]), np.vstack(e["preds"]))
                worst, checked = max(worst, abs(ece - b2[(label, dataset)])), checked + 1
        print(f"G0 {model:18s} B2 rows {checked:3d}  max|diff| {worst:.1e}  labels checked on {len(pop)}", flush=True)
        assert worst < 1e-12, (model, worst)


def gate1(datasets):
    """G1: one outer fold's final model refit on all of T_f against the stored predictions."""
    for model in MODELS + NN_MODELS:
        stored = joblib.load(ckpt_path(model))
        for dataset in datasets:
            parts, n_classes, cat_cols = outer_training_parts(dataset, stored[dataset])
            _, X_train, y_train, X_test = parts[0]
            threads = PARALLEL[model][1]
            p = fit_predict(model, stored[dataset]["best_params"][0], n_classes, cat_cols, threads,
                            X_train, y_train, X_test)
            diff = float(np.abs(p - stored[dataset]["preds"][0]).max())
            print(f"G1 {model:18s} {dataset:40s} max|diff| {diff:.1e}", flush=True)
            assert model in NN_MODELS or diff < 1e-6, (model, dataset, diff)


def gate2(datasets):
    """G2: block 0, every split, every outer fold: the A-model's class scores on C (this pipeline's
    ``fit_cell``) equal B4's inner out-of-fold scores of the same rows (the stored B4 file, or B4's
    own ``inner_oof`` recomputed where there is none), and the labels agree."""
    for model in MODELS + NN_MODELS:
        stored = joblib.load(ckpt_path(model))
        path = os.path.join(INNER_DIR, f"{model}.joblib")
        b4 = joblib.load(path) if os.path.exists(path) else {}
        for dataset in datasets:
            entries = fit_cell(model, dataset, stored[dataset], 0)
            how = "stored B4"
            theirs = b4.get(dataset)
            if theirs is None:
                how, theirs = "recomputation", inner_oof(model, dataset, stored[dataset])
            worst = 0.0
            for q, e in entries.items():
                for fold in range(N_OUTER_FOLDS):
                    c = e["C_idx"][fold]
                    assert np.array_equal(theirs["labels"][fold][c], e["C_labels"][fold]), (model, dataset, q, fold)
                    worst = max(worst, float(np.abs(theirs["oof"][fold][c] - e["C_scores"][fold]).max()))
            print(f"G2 {model:18s} {dataset:40s} max|diff| {worst:.1e} ({how})", flush=True)
            assert model in NN_MODELS or worst < 1e-6, (model, dataset, worst)


def gate_datasets(n=5):
    """The datasets B4's gate used: sizes at ranks 0, 27, 54, 81, 107 of the 108."""
    by_size = pd.read_csv("results/datasets.csv").set_index("dataset").loc[population().dataset].n_rows.sort_values()
    return [by_size.index[i] for i in (0, 27, 54, 81, 107)][:n]


def timing_datasets(pop):
    """The first five binary and the first five multiclass datasets of the primary population."""
    primary = pop[pop.c_min >= 50]
    return list(primary[primary.task == "binary"].dataset[:5]) + list(primary[primary.task == "multiclass"].dataset[:5])


def projection(datasets, pop):
    """Per-model projection of one block over the 108 from the timed datasets' stored tuning time."""
    for model in MODELS:
        stored, done = joblib.load(ckpt_path(model)), joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
        own = sum(done[d][(1, 0)]["time"] for d in datasets if d in done)
        tuned = sum(stored[d]["time"] for d in datasets)
        total = sum(stored[d]["time"] for d in pop.dataset)
        print(f"{model:18s} ten datasets {own / 60:6.1f} min vs tuning {tuned / 3600:5.2f} h; "
              f"projected block on the 108 (fits only): {own / tuned * total / 3600:5.2f} h", flush=True)


# ---------------------------------------------------------------- S1: strict retuning

def retune(model, X_A, y_A, n_classes, cat_cols, seed_shift):
    """The search of benchmark/nested_cv.py on A alone (in-memory study, same sampler seed plus a shift)."""
    import optuna
    from benchmark.models.registry import MODELS as SPECS
    spec = SPECS[model]
    study = optuna.create_study(direction="maximize", sampler=spec.sampler(seed=spec.sampler_seed + seed_shift))
    inner = StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    study.optimize(lambda t: spec.objective(t, X_A, y_A, inner, n_classes, cat_cols),
                   n_trials=spec.n_trials or N_TRIALS, catch=(Exception,))
    return dict(study.best_params)


def s1_run():
    """S1: split 0 of block 1, every outer fold, three configurations (stored, retune, retune with seed + 1)."""
    path = os.path.join(OUT_DIR, "s1.joblib")
    done = joblib.load(path) if os.path.exists(path) else {}
    names = [d for task in ("binary", "multiclass") for d in S1_DATASETS[task]]
    for model in S1_MODELS:
        stored = joblib.load(ckpt_path(model))
        for dataset in names:
            if (model, dataset) in done:
                continue
            parts, n_classes, cat_cols = outer_training_parts(dataset, stored[dataset])
            n_at_once, threads = PARALLEL[model]
            start, result = time.perf_counter(), {}
            for fold, X_train, y_train, X_test in parts:
                a, c = split_indices(y_train, 1)[0]
                arms = {"stored": stored[dataset]["best_params"][fold]}
                arms["retune"] = retune(model, X_train.iloc[a], y_train[a], n_classes, cat_cols, 0)
                arms["retune2"] = retune(model, X_train.iloc[a], y_train[a], n_classes, cat_cols, 1)
                for arm, params in arms.items():
                    p_c, p_t, _ = fit_job(model, params, n_classes, cat_cols, threads, X_train.iloc[a], y_train[a],
                                          X_train.iloc[c], X_test, False)
                    result[(fold, arm)] = dict(params=params, C_scores=p_c, C_labels=y_train[c], test_scores=p_t)
            done[(model, dataset)] = result | {"time": time.perf_counter() - start}
            atomic_dump(done, path)
            print(f"S1 {model:10s} {dataset:40s} {done[(model, dataset)]['time']:7.1f}s", flush=True)


# ---------------------------------------------------------------- tests of the contrasts

def bootstrap_ci(values: np.ndarray, stat, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (N_BOOT, len(values)))
    return tuple(np.percentile([stat(values[i]) for i in idx], [2.5, 97.5]))


def hodges_lehmann(d: np.ndarray) -> float:
    walsh = (d[:, None] + d[None, :]) / 2
    return float(np.median(walsh[np.triu_indices(len(d))]))


def contrast_test(d: np.ndarray) -> dict:
    """Mean difference with a bootstrap interval (a fresh generator per test), Hodges-Lehmann with its
    own interval, the Wilcoxon p (zeros dropped; all zero is p = 1) and the level verdict."""
    d = np.asarray(d, dtype=float)
    boot = np.random.default_rng(0)
    idx = boot.integers(0, len(d), (N_BOOT, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    hl_lo, hl_hi = np.percentile([hodges_lehmann(d[i]) for i in idx], [2.5, 97.5])
    nonzero = d[d != 0]
    return dict(n=len(d), mean=float(d.mean()), lo=float(lo), hi=float(hi), hl=hodges_lehmann(d),
                hl_lo=float(hl_lo), hl_hi=float(hl_hi), median=float(np.median(d)),
                wins=int((d < 0).sum()), zero=int((d == 0).sum()),
                p=1.0 if len(nonzero) == 0 else float(wilcoxon(nonzero).pvalue),
                all_zero=len(nonzero) == 0, level=bool(-MARGIN <= lo and hi <= MARGIN))


def holm_family(tests: dict) -> dict:
    adjusted = holm({k: t["p"] for k, t in tests.items()})
    return {k: t | {"holm": adjusted[k]} for k, t in tests.items()}


def ols_slope(sizes, values) -> float:
    x = np.log2(np.asarray(sizes, dtype=float))
    return float(np.polyfit(x, np.asarray(values, dtype=float), 1)[0])


# ---------------------------------------------------------------- report

HEADER = '''Pre-registered in calibration_strict_split_plan.md (commit {commit}); deviations from it are listed under "Deviations".
Test rows are disjoint from A (training) and C (calibration); the calibrator sees only the class scores of the model it corrects.
Primary metric: Brier (sums over both classes). ECE and every other metric are descriptive; S2 gives the bias of the binned estimators.
Differences are calibrated minus reference unless stated: negative means the calibrator is better. "level": the whole 95 % bootstrap
interval of the mean difference lies within +-0.002. Wilcoxon over datasets, per-dataset mean over the models of the family.
'''


class Frame:
    """The csv, with the per-dataset tables the tests read."""

    def __init__(self, long: pd.DataFrame, pop: pd.DataFrame, blocks):
        self.blocks = tuple(blocks)
        avg = long[(long.split == "avg") & (long["size"] == "full")]
        self.main = avg[avg.block.isin(blocks)]
        self.sweep = long[(long.split == "avg") & (long["size"] != "full")]
        self.block0 = avg[avg.block == 0]
        self.long = long

    def datasets(self, models, population):
        """Datasets of the population that every model has with every finished primary block."""
        count = self.main[(self.main.variant == "raw_A") & self.main.model.isin(models)] \
            .groupby(["dataset", "model"]).block.nunique()
        have = count[count == len(self.blocks)].reset_index().groupby("dataset").model.nunique()
        return [d for d in population if have.get(d, 0) == len(models)]

    def per_dataset(self, models, variant, metric, population, frame=None):
        frame = self.main if frame is None else frame
        sub = frame[frame.model.isin(models) & (frame.variant == variant)]
        return sub.groupby(["dataset", "model"])[metric].mean().groupby("dataset").mean().reindex(population)

    def diff(self, models, a, b, metric, population, agg="mean"):
        """Per dataset, variant a minus variant b over the models (mean or median)."""
        ds = self.datasets(models, population)
        sub = self.main[self.main.model.isin(models)]
        pa = sub[sub.variant == a].groupby(["dataset", "model"])[metric].mean()
        pb = sub[sub.variant == b].groupby(["dataset", "model"])[metric].mean()
        d = (pa - pb).dropna().groupby("dataset")
        d = d.mean() if agg == "mean" else d.median()
        return d.reindex(ds).dropna()


def line(name, t, extra=""):
    flag = " all zero" if t.get("all_zero") else (" LEVEL" if t["level"] else "")
    holm_p = f"  Holm p {t['holm']:.2g}" if "holm" in t else ""
    return (f"  {name:42s} n {t['n']:3d}  mean {t['mean']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]  "
            f"HL {t['hl']:+.4f} [{t['hl_lo']:+.4f}, {t['hl_hi']:+.4f}]  median {t['median']:+.4f}  "
            f"ahead {t['wins']}  raw p {t['p']:.2g}{holm_p}{flag}{extra}")


def report(long, reliab, pop, commit, deviations):
    pop = pop.set_index("dataset", drop=False)
    blocks = [b for b in (1, 2) if _block_finished(long, pop, b)]
    fr = Frame(long, pop, blocks)
    primary = list(pop[pop.c_min >= 50].dataset)
    sens = {"all 108": list(pop.dataset), "c_min >= 100": list(pop[pop.c_min >= 100].dataset)}
    task_of = pop.task
    ex = excluded()
    out = [HEADER.format(commit=commit),
           f"Primary blocks finished: {blocks}. Populations: primary c_min >= 50 {len(primary)} datasets "
           f"({sum(task_of[primary] == 'binary')} binary, {sum(task_of[primary] == 'multiclass')} multiclass); "
           f"all {len(pop)}; c_min >= 100 {len(sens['c_min >= 100'])}; c_min >= 400 {(pop.c_min >= 400).sum()}.",
           f"|C| over the 108 (min over folds and splits, block 1): quartiles "
           + " / ".join(f"{q:.0f}" for q in pop.c_min.quantile([0.25, 0.5, 0.75])) + f", min {pop.c_min.min()}, max {pop.c_min.max()}.",
           f"Exclusions: {json.dumps(ex) if ex else 'none'}.", f"Deviations: {deviations}", ""]
    boosters = [m for m in BOOSTERS]

    def per_task(models, pop_list, a, b, metric, agg="mean"):
        return {t: fr.diff(models, a, b, metric, [d for d in pop_list if task_of[d] == t], agg)
                for t in ("binary", "multiclass")}

    # Family P
    out.append("Family P (Holm over 8): Brier, primary population, mean over catboost, xgboost, lgbm")
    tests = {}
    for tag, (a, b) in {"P1/P2 platt - raw_A": ("platt", "raw_A"), "P3/P4 isotonic - raw_A": ("isotonic", "raw_A"),
                        "P5/P6 temperature - raw_A": ("temperature", "raw_A"),
                        "P7/P8 platt - isotonic": ("platt", "isotonic")}.items():
        for task, d in per_task(boosters, primary, a, b, "brier").items():
            tests[(tag, task)] = contrast_test(d.to_numpy())
    for (tag, task), t in holm_family(tests).items():
        out.append(line(f"{tag} {task}", t))

    # Family K
    out.append("\nFamily K (Holm over 4): Brier, primary population, mean over the boosters with a log-loss twin;"
               " PR AUC-tuned A-model + calibrator on C minus the twin's raw_full")
    tests, extra = {}, []
    for task in ("binary", "multiclass"):
        ds = [d for d in primary if task_of[d] == task]
        twins = [TWIN[m] for m in boosters]
        use = fr.datasets(boosters + twins, ds)
        twin_full = fr.per_dataset(twins, "raw_full", "brier", use)
        twin_a = fr.per_dataset(twins, "raw_A", "brier", use)
        for tag, v in (("platt on C - twin raw_full", "platt"), ("crossfit_platt - twin raw_full", "crossfit_platt")):
            tests[(tag, task)] = contrast_test((fr.per_dataset(boosters, v, "brier", use) - twin_full).to_numpy())
        extra.append((task, "platt on C - twin raw_A", contrast_test(
            (fr.per_dataset(boosters, "platt", "brier", use) - twin_a).to_numpy())))
        extra.append((task, "twin temperature - twin raw_full", contrast_test(
            (fr.per_dataset(twins, "temperature", "brier", use) - twin_full).to_numpy())))
        extra.append((task, "PR AUC platt - twin raw_full", contrast_test(
            (fr.per_dataset(boosters, "platt", "prauc", use) - fr.per_dataset(twins, "raw_full", "prauc", use)).to_numpy())))
    for (tag, task), t in holm_family(tests).items():
        out.append(line(f"{tag} {task}", t))
    out.append("Descriptive next to K:")
    out += [line(f"{tag} {task}", t) for task, tag, t in extra]

    # Family Q
    out.append("\nFamily Q (Holm over 2): size sweep, all-sizes population (about n_rows >= 2,100, so a small C on a"
               " large dataset): OLS slope on log2(n_c) of (platt - isotonic) Brier, per dataset")
    sizes_pop = list(pop[pop.c_min >= 400].dataset)
    tests = {}
    sw = fr.sweep[fr.sweep.model.isin(boosters)] if len(fr.sweep) else fr.sweep
    for task in ("binary", "multiclass"):
        slopes = []
        for d in (x for x in sizes_pop if task_of[x] == task):
            vals = []
            for s in SIZES:
                g = sw[(sw.dataset == d) & (sw["size"] == str(s))]
                if g.empty:
                    break
                vals.append(g[g.variant == "platt"].groupby("model").brier.mean().mean()
                            - g[g.variant == "isotonic"].groupby("model").brier.mean().mean())
            if len(vals) == len(SIZES):
                slopes.append(ols_slope(SIZES, vals))
        if len(slopes) > 2:
            tests[("slope", task)] = contrast_test(np.array(slopes))
    for (tag, task), t in holm_family(tests).items():
        out.append(line(f"{tag} {task}", t) + "  (negative: Platt gains on isotonic as C grows)")

    out += _descriptive(fr, boosters, primary, sens, pop, task_of, reliab, per_task)
    return "\n".join(out)


def _block_finished(long, pop, block):
    """A primary block is finished when every model has it for every covered dataset it was not excluded from."""
    need = set(pop.dataset[pop[f"covered_{block}"]])
    for m in MODELS:
        gone = {k.split("|")[0] for k in excluded().get(m, {}) if k.endswith(f"|{block}")}
        have = set(long[(long.model == m) & (long.block == block) & (long.variant == "raw_A")].dataset)
        if not (need - gone) <= have:
            return False
    return True


def _descriptive(fr, boosters, primary, sens, pop, task_of, reliab, per_task):
    out = ["\n=== Descriptive from here: no tests are pre-specified for what follows ==="]
    cals = ("isotonic", "venn_abers", "platt", "temperature", "beta")
    out.append("\nOther metrics, P-type contrasts (mean over the three boosters, primary population):")
    for metric in ("ece", "classwise_ece", "smooth_ece", "log_loss_1e-3", "log_loss", "brier_rel", "brier_res"):
        for a, b in (("platt", "raw_A"), ("isotonic", "raw_A"), ("temperature", "raw_A"), ("platt", "isotonic")):
            for task, d in per_task(boosters, primary, a, b, metric).items():
                if len(d) > 2:
                    out.append(line(f"{metric} {a} - {b} {task}", contrast_test(d.to_numpy())))
    out.append("\nEach calibrator against raw_A, Brier and ECE, by task and by |C| stratum (mean over the boosters, all 108):")
    strata = {"[0,100)": (0, 100), "[100,200)": (100, 200), "[200,400)": (200, 400), "[400,inf)": (400, 10 ** 9)}
    for metric in ("brier", "ece"):
        for cal in cals:
            for task in ("binary", "multiclass"):
                for name, (lo, hi) in strata.items():
                    ds = [d for d in pop.index if task_of[d] == task and lo <= pop.c_min[d] < hi]
                    d = fr.diff(boosters, cal, "raw_A", metric, ds)
                    if len(d) > 2:
                        out.append(line(f"{metric} {cal} - raw_A {task} {name}", contrast_test(d.to_numpy())))
    out.append("\nPer model, Brier and ECE, calibrator minus raw_A on the primary population, with sign consistency "
               "(models whose mean has the sign of the boosters' mean):")
    for metric in ("brier", "ece"):
        for cal in cals:
            for task in ("binary", "multiclass"):
                ds = [d for d in primary if task_of[d] == task]
                ref = fr.diff(boosters, cal, "raw_A", metric, ds).mean()
                signs, cells = 0, []
                for m in MODELS:
                    d = fr.diff([m], cal, "raw_A", metric, ds)
                    if len(d):
                        signs += int(np.sign(d.mean()) == np.sign(ref))
                        cells.append(f"{m} {d.mean():+.4f}")
                out.append(f"  {metric} {cal:12s} {task:10s} agree {signs}/{len(cells)}: " + ", ".join(cells))
    out.append("\nSensitivity populations and the median over models (Brier, boosters):")
    for name, ds_all in sens.items():
        for a, b in (("platt", "raw_A"), ("isotonic", "raw_A"), ("temperature", "raw_A"), ("platt", "isotonic")):
            for task, d in per_task(boosters, ds_all, a, b, "brier").items():
                if len(d) > 2:
                    out.append(line(f"{name} {a} - {b} {task}", contrast_test(d.to_numpy())))
    for a, b in (("platt", "raw_A"), ("isotonic", "raw_A"), ("temperature", "raw_A")):
        for task, d in per_task(boosters, primary, a, b, "brier", agg="median").items():
            out.append(line(f"median over models {a} - {b} {task}", contrast_test(d.to_numpy())))
    out.append("\nStrata by the smallest class count in C (multiclass, calibrator minus raw_A, Brier, boosters):")
    for name, (lo, hi) in {"<10": (0, 10), "10 to 30": (10, 31), ">30": (31, 10 ** 9)}.items():
        ds = [d for d in primary if task_of[d] == "multiclass" and lo <= pop.min_class_c[d] < hi]
        for cal in ("platt", "isotonic", "temperature", "beta"):
            d = fr.diff(boosters, cal, "raw_A", "brier", ds)
            if len(d) > 2:
                out.append(line(f"min class in C {name} {cal} - raw_A", contrast_test(d.to_numpy())))
    out.append("\nraw_A minus raw_full, Brier (the price of giving a quarter of the training part to calibration):")
    for task, d in per_task(list(MODELS), primary, "raw_A", "raw_full", "brier").items():
        out.append(line(f"all eight models {task}", contrast_test(d.to_numpy())))
    out.append("\ncrossfit and bagged variants against raw_A, Brier (boosters, primary population):")
    for v in ("bagged_raw", "crossfit_isotonic", "crossfit_platt", "crossfit_temperature", "crossfit_beta"):
        for task, d in per_task(boosters, primary, v, "raw_A", "brier").items():
            out.append(line(f"{v} - raw_A {task}", contrast_test(d.to_numpy())))
    out.append("\nControls, block 1 (Brier, boosters; oracle_isotonic is an optimistic bound):")
    for v in ("insample_isotonic", "insample_platt", "oracle_isotonic", "isotonic", "platt"):
        for task, d in per_task(boosters, primary, v, "raw_A", "brier").items():
            out.append(line(f"{v} - raw_A {task}", contrast_test(d.to_numpy())))
    out.append("\nPR AUC, binary (boosters, primary): calibrator minus raw_A; tie-break control for isotonic and Venn-ABERS:")
    bin_ds = [d for d in primary if task_of[d] == "binary"]
    for cal in ("isotonic", "venn_abers", "platt", "beta"):
        d = fr.diff(boosters, cal, "raw_A", "prauc", bin_ds)
        t = contrast_test(d.to_numpy()) if len(d) > 2 else None
        if t:
            out.append(line(f"prauc {cal} - raw_A", t, f"  datasets with exactly zero change: {t['zero']}"))
    for cal in ("isotonic", "venn_abers"):
        d = (fr.per_dataset(boosters, cal, "prauc_tiebreak", bin_ds) - fr.per_dataset(boosters, "raw_A", "prauc", bin_ds)).dropna()
        if len(d) > 2:
            out.append(line(f"prauc with tie-break {cal} - raw_A", contrast_test(d.to_numpy())))
    d = fr.diff(boosters, "isotonic", "raw_A", "prauc", [d for d in primary if task_of[d] != "binary"])
    d2 = fr.diff(boosters, "venn_abers", "raw_A", "prauc", [d for d in primary if task_of[d] != "binary"])
    for name, x in (("isotonic", d), ("venn_abers", d2)):
        if len(x) > 2:
            out.append(line(f"multiclass prauc {name} - raw_A (ties plus reordering by renormalization)", contrast_test(x.to_numpy())))
    out.append("\nPlatt and beta fits with a slope on the bound (flat fits / fits, summed over the primary population, block means):")
    for v in ("platt", "beta"):
        sub = fr.main[(fr.main.variant == v) & fr.main.dataset.isin(primary)]
        out.append(f"  {v}: {sub.flat_fits.sum() / max(len(fr.blocks), 1):.0f} of {sub.fits.sum() / max(len(fr.blocks), 1):.0f}")
    out.append("\nBlock 0 (contamination diagnostic): (calibrator - raw_A, Brier) in block 0 minus the mean over blocks 1 and 2, "
               "per model, bootstrap interval over datasets:")
    for m in MODELS:
        for cal in NO_VENN:
            for task in ("binary", "multiclass"):
                ds = [d for d in primary if task_of[d] == task]
                b0 = fr.block0[fr.block0.model == m].set_index(["dataset", "variant"]).brier
                try:
                    d0 = (b0.xs(cal, level="variant") - b0.xs("raw_A", level="variant")).reindex(ds).dropna()
                except KeyError:
                    continue
                d1 = fr.diff([m], cal, "raw_A", "brier", ds)
                both = (d0 - d1).dropna()
                if len(both) > 2:
                    out.append(line(f"{m} {cal} {task}", contrast_test(both.to_numpy())))
    out.append("\nSweep (block 1): calibrator minus raw_A Brier, all-sizes population, mean over the boosters:")
    if len(fr.sweep):
        for cal in NO_VENN:
            for task in ("binary", "multiclass"):
                cells = []
                for s in SIZES:
                    ds = [d for d in pop.index[pop.c_min >= 400] if task_of[d] == task]
                    g = fr.sweep[(fr.sweep["size"] == str(s)) & (fr.sweep.variant == cal) & fr.sweep.model.isin(boosters)
                                 & fr.sweep.dataset.isin(ds)].groupby("dataset").brier.mean()
                    ra = fr.main[(fr.main.variant == "raw_A") & fr.main.model.isin(boosters) & fr.main.dataset.isin(ds)]
                    ra = ra[ra.block == 1].groupby("dataset").brier.mean()
                    cells.append(f"{s}: {(g - ra).dropna().mean():+.4f}")
                out.append(f"  {cal:12s} {task:10s} " + "  ".join(cells))
    out.append("\nReliability, block 1 (boosters, primary population), top-label confidence deciles: mean confidence / accuracy:")
    r = reliab[reliab.model.isin(boosters) & reliab.dataset.isin(primary)]
    r = r.assign(w=r.n)
    for v in ("raw_A",) + cals:
        g = r[r.variant == v].groupby("decile").apply(
            lambda x: pd.Series({"conf": np.average(x.confidence, weights=x.w), "acc": np.average(x.accuracy, weights=x.w)}),
            include_groups=False)
        out.append(f"  {v:12s} " + " ".join(f"{c:.3f}/{a:.3f}" for c, a in zip(g.conf, g.acc)))
    return out


def build_csv(blocks, fresh=False):
    rows, rel = [], []
    for model in MODELS + NN_MODELS:
        if not os.path.exists(os.path.join(OUT_DIR, f"{model}.joblib")):
            continue
        cache = eval_model(model, blocks, fresh)
        for (d, b), (r, rl) in cache.items():
            rows += r
            rel += rl
    long, reliab = pd.DataFrame(rows), pd.DataFrame(rel)
    cols = ["model", "dataset", "n_classes", "task", "variant", "size", "draw", "block", "split", *FULL, "sd_split",
            "prauc_tiebreak", "flat_fits", "fits"]
    long = long[[c for c in cols if c in long.columns]]
    long.to_csv(f"{OUTPUT}.csv", index=False)
    reliab.to_csv(f"{OUTPUT}_reliability.csv", index=False)
    return long, reliab


def s1_report():
    """S1: calibrator minus raw_A under three configurations, selection optimism and the Platt slope."""
    path = os.path.join(OUT_DIR, "s1.joblib")
    if not os.path.exists(path):
        return "S1 not run."
    done = joblib.load(path)
    rows = []
    for (model, dataset), res in done.items():
        stored = joblib.load(ckpt_path(model))[dataset]
        n_classes = res[(0, "stored")]["C_scores"].shape[1]
        for arm in ("stored", "retune", "retune2"):
            folds = [res[(f, arm)] for f in range(N_OUTER_FOLDS)]
            labels = stored["labels"]
            base = evaluate(labels, [f["test_scores"] for f in folds], metrics=("brier", "ece", "prauc"))
            c_prauc = np.mean([pr_auc_score(f["C_labels"], f["C_scores"]) for f in folds])
            for cal in NO_VENN:
                probs = [honest_fit(cal, f["C_scores"], f["C_labels"])(f["test_scores"]) for f in folds]
                m = evaluate(labels, probs, metrics=("brier", "ece", "prauc"))
                slope_c = np.mean([_platt_slope(f["C_scores"], f["C_labels"]) for f in folds]) if n_classes == 2 else np.nan
                slope_t = np.mean([_platt_slope(f["test_scores"], labels[i]) for i, f in enumerate(folds)]) if n_classes == 2 else np.nan
                rows.append(dict(model=model, dataset=dataset, task="binary" if n_classes == 2 else "multiclass", arm=arm,
                                 calibrator=cal, **{f"d_{k}": m[k] - base[k] for k in m},
                                 optimism=c_prauc - base["prauc"], slope_C=slope_c, slope_test=slope_t))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUTPUT}_s1.csv", index=False)
    out = ["S1: strict retuning (split 0 of block 1; no tests). Mean over the datasets listed; (calibrated - raw_A) per arm,",
           "and the noise reference: retune - stored against retune2 - retune."]
    for (model, task, cal), g in df.groupby(["model", "task", "calibrator"]):
        w = g.pivot(index="dataset", columns="arm", values=["d_brier", "d_ece", "d_prauc"])
        out.append(f"  {model:9s} {task:10s} {cal:12s} " + "  ".join(
            f"{k} {w[k].mean().round(4).to_dict()}" for k in ("d_brier", "d_ece")))
    opt = df.drop_duplicates(["model", "dataset", "arm"]).groupby(["model", "arm"]).optimism.mean()
    out.append("PR AUC on C minus on test (selection optimism), mean over datasets:\n" + opt.round(4).to_string())
    slopes = df[(df.task == "binary") & (df.calibrator == "platt")].groupby(["model", "arm"])[["slope_C", "slope_test"]].mean()
    out.append("Platt slope fitted on C against fitted on the test rows (binary):\n" + slopes.round(3).to_string())
    return "\n".join(out)


def _platt_slope(scores, labels):
    return float(fit_platt(scores, labels).params[1][0])


# ---------------------------------------------------------------- audit (G4)

def own_ece(y, p, n_bins=15):
    conf, hit = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(conf.min(), conf.max(), n_bins + 1)[1:-1]
    b = np.searchsorted(edges, conf, side="right")
    return sum(abs(conf[b == k].sum() - hit[b == k].sum()) for k in range(n_bins)) / len(conf)


def own_brier(y, p):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def own_prauc(y, p):
    """Weighted average precision from the definition: precision at each positive's threshold, ties kept together."""
    def ap(t, s):
        order = np.argsort(-s, kind="stable")
        t, s = t[order], s[order]
        last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
        tp = np.cumsum(t)[last]
        precision, recall = tp / (last + 1), tp / t.sum()
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if p.shape[1] == 2:
        return ap((y == 1).astype(float), p[:, 1])
    k = p.shape[1]
    support = np.array([(y == j).sum() for j in range(k)], dtype=float)
    return float(sum(ap((y == j).astype(float), p[:, j]) * support[j] for j in range(k) if support[j] > 0) / support.sum())


def audit(n=20, seed=0):
    """G4: recompute random cells of the csv from the stored scores with independent numpy code."""
    long = pd.read_csv(f"{OUTPUT}.csv")
    cells = long[(long.split.astype(str) != "avg") & (long["size"].astype(str) == "full")
                 & long.variant.isin(("raw_A", "isotonic", "platt", "temperature", "beta"))]
    rng = np.random.default_rng(seed)
    checked = 0
    for i in rng.choice(len(cells), n, replace=False):
        r = cells.iloc[i]
        entry = joblib.load(os.path.join(OUT_DIR, f"{r.model}.joblib"))[r.dataset][(int(r.block), int(r.split))]
        labels = joblib.load(ckpt_path(r.model))[r.dataset]["labels"]
        probs = list(entry["test_scores"]) if r.variant == "raw_A" else [
            honest_fit(r.variant, c, l)(t) for c, l, t in zip(entry["C_scores"], entry["C_labels"], entry["test_scores"])]
        probs = [pp.astype(np.float64) for pp in probs]  # stored scores are float32; sum in float64 as the package does
        y, p = np.concatenate(labels), np.vstack(probs)
        got = {"ece": own_ece(y, p), "brier": own_brier(y, p),
               "prauc": float(np.mean([own_prauc(l, pp) for l, pp in zip(labels, probs)]))}
        for m, v in got.items():
            assert abs(v - r[m]) < 1e-9, (r.model, r.dataset, r.variant, r.block, r.split, m, v, r[m])
        checked += 1
    print(f"G4: {checked} cells recomputed independently, all within 1e-9")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--blocks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--s1", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--commit", default="unrecorded")
    parser.add_argument("--deviations", default="none recorded in this run")
    args = parser.parse_args()
    pop = population()
    if args.check:
        check_inputs()
    elif args.gate:
        gate0()
        gate1(gate_datasets())
        gate2(gate_datasets())
    elif args.time:
        ten = timing_datasets(pop)
        print("Timing datasets:", ", ".join(ten), flush=True)
        run(args.models or list(MODELS), ten, [1])
        projection(ten, pop)
    elif args.s1:
        s1_run()
    elif args.report:
        long, reliab = build_csv(args.blocks if args.blocks != [1, 2] else [0, 1, 2], args.fresh)
        text = report(long, reliab, pop, args.commit, args.deviations) + "\n\n" + s1_report()
        open(f"{OUTPUT}.txt", "w").write(text + "\n")
        print(text)
    elif args.audit:
        audit()
    else:
        run(args.models or list(MODELS), args.datasets or list(pop.dataset), args.blocks)


if __name__ == "__main__":
    main()
