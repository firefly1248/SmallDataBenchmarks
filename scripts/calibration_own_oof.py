"""Calibrators fitted on a model's own held-out scores (mlp_calibration_plan.md, B4).

For each outer fold, the final model's configuration is refit on the four inner splits
of the outer training part; their held-out scores calibrate the stored test predictions.
The final model is not refit. Inner scores go to results/ckpt/inner-oof/<model>.joblib
(per dataset: ``oof`` and ``labels``, one array per outer fold, and ``time``).

The report compares each calibrator fitted this way with its cross-fold counterpart in
results/calibration_parametric.csv (B2): one Holm family of 10 (five calibrators, ECE and
Brier; the per-dataset mean over the seven models, Wilcoxon over the 108). An ECE
difference counts as level when its whole bootstrap 95 % interval over datasets lies
within +-0.002. The family, the margin and the contrast were specified in
mlp_calibration_plan.md before the run; that file is not committed (R5 waived), so none
of it is pre-registered. Per-model rows, absolute levels, the re-check of two published
claims and PR AUC are descriptive. Writes results/calibration_own_oof.csv and .txt.

Usage: uv run python -m scripts.calibration_own_oof --gate   (G1: refit one outer fold's
                                                              final model, compare with stored)
       uv run python -m scripts.calibration_own_oof --time   (ten datasets, per-model projection)
       uv run python -m scripts.calibration_own_oof          (the 108 datasets, resumes)
       uv run python -m scripts.calibration_own_oof --report
"""
import argparse
import os
import time

import torch  # must precede catboost to win the OpenMP init race

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from scipy.stats import wilcoxon

from benchmark.calibration import (brier_score, expected_calibration_error, fit_beta, fit_isotonic,
                                   fit_platt, fit_temperature, fit_venn_abers)
from benchmark.checkpoints import CKPT_DIR, atomic_dump, ckpt_path
from benchmark.data import load_data_df
from benchmark.metrics import pr_auc_score
from benchmark.models.registry import build_final_model
from benchmark.plots import MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION
from benchmark.stats import holm
from config import N_INNER_FOLDS, N_OUTER_FOLDS, RANDOM_STATE
from scripts.calibration_parametric import EXTRA

OUT_DIR = os.path.join(CKPT_DIR, "inner-oof")
OUTPUT = "results/calibration_own_oof"
FITS = {"isotonic": fit_isotonic, "venn_abers": fit_venn_abers, "platt": fit_platt,
        "temperature": fit_temperature, "beta": fit_beta}
MARGIN = 0.002
N_BOOT = 2_000
HEADER = '''Specified in mlp_calibration_plan.md before the run; that file is not committed (R5 waived), so nothing here is pre-registered.
Negative differences: the own-score calibrator is better. The own-score calibrator matches the final model's configuration and
sees 9/16 of the rows; the cross-fold one pools three other folds' models, which carry other configurations, and sees 3/4 of the
rows. A difference therefore mixes training size, configuration match and selection on the same inner folds; it is not leakage.
G1 (refit of one outer fold per model against the stored predictions, default thread counts): 35 refits, max |diff| 6.7e-16,
ResNet exact; the inner fits ran with the search's thread counts. Two of the seven models are CatBoost variants.
'''
# (fits at once, threads per fit), as the search ran them; ResNet runs one fit at a time on MPS.
PARALLEL = {"random_forest": (4, 3), "catboost": (4, 3), "catboost_logloss": (4, 3),
            "lgbm": (16, 1), "xgboost": (16, 1), "svc": (16, 1), "resnet": (1, None)}
THREAD_PARAMS = ("n_jobs", "thread_count")


def build(model, params, n_classes, cat_cols, threads):
    est = build_final_model(model, params, n_classes, cat_cols)
    if threads is not None:
        est.set_params(**{k: threads for k in est.get_params() if k.split("__")[-1] in THREAD_PARAMS})
    return est


def fit_predict(model, params, n_classes, cat_cols, threads, X_fit, y_fit, X_pred):
    return build(model, params, n_classes, cat_cols, threads).fit(X_fit, y_fit).predict_proba(X_pred)


def outer_training_parts(dataset, stored):
    """Yield (fold, X_train, y_train) as run_nested_cv split them, checked against the stored labels."""
    X, y, cat_cols = load_data_df(dataset)
    outer = StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    parts = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(X, y)):
        assert np.array_equal(stored["labels"][fold], y[test_idx]), (dataset, fold)
        parts.append((fold, X.iloc[train_idx].reset_index(drop=True), y[train_idx],
                      X.iloc[test_idx].reset_index(drop=True)))
    return parts, int(np.unique(y).size), cat_cols


def inner_oof(model, dataset, stored):
    parts, n_classes, cat_cols = outer_training_parts(dataset, stored)
    inner = StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    jobs = []
    for fold, X_train, y_train, _ in parts:
        for fit_idx, held_idx in inner.split(X_train, y_train):
            assert np.unique(y_train[fit_idx]).size == n_classes, (model, dataset, fold)
            jobs.append((fold, held_idx, X_train.iloc[fit_idx], y_train[fit_idx], X_train.iloc[held_idx]))
    n_at_once, threads = PARALLEL[model]
    preds = Parallel(n_jobs=n_at_once)(
        delayed(fit_predict)(model, stored["best_params"][fold], n_classes, cat_cols, threads, Xf, yf, Xh)
        for fold, _, Xf, yf, Xh in jobs)
    oof = [np.zeros((len(y_train), n_classes)) for _, _, y_train, _ in parts]
    for (fold, held_idx, *_), p in zip(jobs, preds):
        oof[fold][held_idx] = p
    return {"oof": oof, "labels": [y_train for _, _, y_train, _ in parts]}


def gate(models, datasets):
    """G1: one outer fold's final model refit as run_nested_cv fitted it (default threads)."""
    for model in models:
        stored = joblib.load(ckpt_path(model))
        for dataset in datasets:
            parts, n_classes, cat_cols = outer_training_parts(dataset, stored[dataset])
            _, X_train, y_train, X_test = parts[0]
            p = fit_predict(model, stored[dataset]["best_params"][0], n_classes, cat_cols, None,
                            X_train, y_train, X_test)
            diff = float(np.abs(p - stored[dataset]["preds"][0]).max())
            print(f"G1 {model:18s} {dataset:40s} max|diff| {diff:.1e}", flush=True)
            assert model == "resnet" or diff < 1e-6, (model, dataset, diff)


def run(models, datasets):
    os.makedirs(OUT_DIR, exist_ok=True)
    for model in models:
        stored, path = joblib.load(ckpt_path(model)), os.path.join(OUT_DIR, f"{model}.joblib")
        done = joblib.load(path) if os.path.exists(path) else {}
        for dataset in datasets:
            if dataset in done:
                continue
            start = time.perf_counter()
            done[dataset] = inner_oof(model, dataset, stored[dataset]) | {"time": time.perf_counter() - start}
            atomic_dump(done, path)
            print(f"{model:18s} {dataset:40s} {done[dataset]['time']:7.1f}s "
                  f"(tuning {stored[dataset]['time']:.0f}s)", flush=True)


def timing_datasets(population):
    """The three with the longest summed tuning time over the models, and seven spread over the rest."""
    tuning = sum(pd.Series({d: e["time"] for d, e in joblib.load(ckpt_path(m)).items() if d in population})
                 for m in PARALLEL).sort_values(ascending=False)
    rest = tuning.index[3:]
    return list(tuning.index[:3]) + [rest[i] for i in np.linspace(0, len(rest) - 1, 7).round().astype(int)]


def projection(datasets, population):
    for model in PARALLEL:
        stored, done = joblib.load(ckpt_path(model)), joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
        own = sum(done[d]["time"] for d in datasets)
        tuned = sum(stored[d]["time"] for d in datasets)
        total = sum(stored[d]["time"] for d in population)
        print(f"{model:18s} ten datasets {own / 60:6.1f} min vs tuning {tuned / 3600:5.2f} h "
              f"(ratio {own / tuned:.3f}); projected on the 108: {own / tuned * total / 3600:5.2f} h", flush=True)


def label(model):
    return EXTRA if model == "catboost_logloss" else MODEL_LABELS[model]


def own_rows(model, population):
    stored, inner = joblib.load(ckpt_path(model)), joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
    rows = []
    for dataset in population:
        e, o = stored[dataset], inner[dataset]
        y, oof_y = np.concatenate(e["labels"]), np.concatenate(o["labels"])
        oof, preds = np.vstack(o["oof"]), np.vstack(e["preds"])
        # The inner scores cover three times the rows of the stored ones; binned ECE falls with the
        # row count, so it is compared on a random draw of as many rows as the stored predictions.
        draw = np.random.default_rng(0).choice(len(oof_y), len(y), replace=False)
        rows.append(dict(model=label(model), dataset=dataset, variant="raw",
                         oof_ece=expected_calibration_error(oof_y[draw], oof[draw]), oof_top=oof.max(axis=1).mean(),
                         ece=expected_calibration_error(y, preds), top=preds.max(axis=1).mean()))
        for name, fit in FITS.items():
            probs = [fit(p, l)(t) for p, l, t in zip(o["oof"], o["labels"], e["preds"])]
            prob = np.vstack(probs)
            rows.append(dict(model=label(model), dataset=dataset, variant=name,
                             ece=expected_calibration_error(y, prob), brier=brier_score(y, prob),
                             prauc=np.mean([pr_auc_score(l, p) for l, p in zip(e["labels"], probs)])))
    return rows


def report(own: pd.DataFrame) -> str:
    cross = pd.read_csv("results/calibration_parametric.csv")
    m = own[own.variant != "raw"].merge(cross, on=["model", "dataset", "variant"], suffixes=("_own", "_cross"))
    assert len(m) == len(own[own.variant != "raw"]), "missing cross-fold rows"
    for metric in ("ece", "brier", "prauc"):
        m[metric] = m[f"{metric}_own"] - m[f"{metric}_cross"]
    out = [HEADER + "Own-score minus cross-fold calibrator, per dataset the mean over the seven models "
           f"(Holm family of 10 on ECE and Brier; 95 % bootstrap interval, {N_BOOT} resamples; "
           "median and number of datasets where own-score is ahead beside the mean):"]
    per_ds = m.groupby(["variant", "dataset"])[["ece", "brier", "prauc"]].mean()
    rng, pvalues, lines = np.random.default_rng(0), {}, []
    for variant in FITS:
        for metric in ("ece", "brier"):
            d = per_ds.loc[variant, metric].to_numpy()
            pvalues[(variant, metric)] = wilcoxon(d).pvalue
            lo, hi = np.percentile(d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1), [2.5, 97.5])
            lines.append((variant, metric, d.mean(), np.median(d), int((d < 0).sum()), lo, hi))
    adjusted = holm(pvalues)
    for variant, metric, mean, median, ahead, lo, hi in lines:
        level = f"  level (interval within +-{MARGIN})" if metric == "ece" and -MARGIN <= lo and hi <= MARGIN else ""
        out.append(f"  {variant:12s} {metric:6s} {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]  median {median:+.4f}  "
                   f"own ahead on {ahead}/108  raw p {pvalues[(variant, metric)]:.2g}  "
                   f"Holm p {adjusted[(variant, metric)]:.2g}{level}")
    out.append("PR AUC (descriptive): " + ", ".join(
        f"{v} {per_ds.loc[v, 'prauc'].mean():+.4f}" for v in FITS))

    out.append("\nPer model, mean own-score minus cross-fold (descriptive):")
    out.append(m.pivot_table(index="model", columns="variant", values=["ece", "brier"])
               .reindex(columns=list(FITS), level=1).round(4).to_string())
    raw = own[own.variant == "raw"].groupby("model")[["oof_ece", "ece", "oof_top", "top"]].mean()
    out.append("\nInner out-of-fold scores (9/16 of the rows; ECE on a random draw of as many rows as the stored "
               "predictions have, 3/4) against the stored test predictions:\n"
               + raw.rename(columns={"oof_ece": "ECE inner", "ece": "ECE stored", "oof_top": "top score inner",
                                     "top": "top score stored"}).round(4).to_string())

    levels = {v: m[m.variant == v].groupby("model")[["ece_own", "ece_cross", "brier_own", "brier_cross"]].mean()
              for v in FITS}
    out.append("\nAbsolute levels, mean over the 108 datasets (descriptive): ECE and Brier of the stored predictions "
               "calibrated own-score, and cross-fold in brackets:")
    table = pd.DataFrame({
        f"{v} {metric}": [f"{levels[v].loc[mod, f'{metric}_own']:.4f} ({levels[v].loc[mod, f'{metric}_cross']:.4f})"
                          for mod in raw.index] for v in FITS for metric in ("ece", "brier")}, index=raw.index)
    out.append(table.to_string())

    # Two published claims, re-checked with own-score calibrators (descriptive, raw p).
    cross = pd.read_csv("results/calibration_parametric.csv")
    tabfm = cross[(cross.model == MODEL_LABELS["tabfm"]) & (cross.variant == "raw")].set_index("dataset").ece
    classical = [label(k) for k in PARALLEL if k != "catboost_logloss"]
    own_mean = m[m.model.isin(classical)].groupby(["model", "variant"]).ece_own.mean()
    best = own_mean.idxmin()
    cross_best = cross[cross.model.isin(classical) & cross.variant.isin(FITS)].groupby(["model", "variant"]).ece.mean().min()
    d = m[(m.model == best[0]) & (m.variant == best[1])].set_index("dataset").ece_own - tabfm
    out.append(f"\nClaim 3, ECE of the best own-score calibrated classical model against raw TabFM ({tabfm.mean():.4f}): "
               f"{best[0]} {best[1]} {own_mean.min():.4f}, below TabFM on {(d < 0).sum()} of {len(d)} datasets, "
               f"raw p {wilcoxon(d).pvalue:.2g}; cross-fold best {cross_best:.4f}.")
    cat = m[m.model == label("catboost")]
    ll_raw = cross[(cross.model == EXTRA) & (cross.variant == "raw")].set_index("dataset")
    for metric in ("ece", "brier"):
        for v in FITS:
            c = cat[cat.variant == v].set_index("dataset")[f"{metric}_own"]
            diff = c - ll_raw[metric].reindex(c.index)
            out.append(f"Claim 4, {metric}: own-score {v} CatBoost minus log-loss CatBoost raw {diff.mean():+.4f}, "
                       f"CatBoost ahead on {(diff < 0).sum()} of {len(diff)}, raw p {wilcoxon(diff).pvalue:.2g}")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    population = sorted(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
    if args.report:
        rows = Parallel(n_jobs=len(PARALLEL))(delayed(own_rows)(m, population) for m in PARALLEL)
        own = pd.DataFrame([r for rs in rows for r in rs])
        own.to_csv(f"{OUTPUT}.csv", index=False)
        text = report(own)
        with open(f"{OUTPUT}.txt", "w") as f:
            f.write(text + "\n")
        print(text)
    elif args.gate:
        by_size = pd.read_csv("results/datasets.csv").set_index("dataset").loc[population].n_rows.sort_values()
        gate(list(PARALLEL), [by_size.index[i] for i in (0, 27, 54, 81, 107)])
    elif args.time:
        ten = timing_datasets(set(population))
        print("Timing datasets:", ", ".join(ten), flush=True)
        run(list(PARALLEL), ten)
        projection(ten, population)
    else:
        run(list(PARALLEL), population)
