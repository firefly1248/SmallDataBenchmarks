"""E4: P1's protocol (Manokhin and Gronhaug, arXiv 2601.19944; code valeman/classifier_calibration, commit a52349f)
for CatBoost, XGBoost and LightGBM at their defaults, with the arm P1 lacks: the same model trained on the 64 %
part and not calibrated (raw64), next to P1's baseline trained on 80 % (raw80). raw64 against raw80 is the cost of
the 16 % of rows given to the calibration set; the calibrators against raw64 are the maps at equal rows.
Also the Platt variants without the ridge penalty and on the logit, to compare the form on P1's own data.
P1's "platt" is named lr_prob_c1 here (as in calibration_p1_platt.py); the repo's logit-scale Platt is not run.

Task loading, preprocessing, the 5-fold split (seed 123456789), the 80/20 calibration split and the four P1
calibrators are P1's, imported or copied from the clone at --p1-src. Metrics: sklearn brier_score_loss
(the single-class scale P1 reports; its pycaleva Brier is the same mean squared error) and log_loss.

Runs in its own venv with P1's pins (scripts/p1_raw64_requirements.txt, python 3.12), not in the repo venv.
Usage: python scripts/p1_raw64.py --p1-src <clone>/src --run [--tasks NAME ...] [--threads N]
       python scripts/p1_raw64.py --report [--archive ~/.sdb-runs/p1/archive/results.txt]
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 123456789
OUTPUT = "results/p1_raw64.csv"
MODELS = ("cb", "xgb", "lgbm")
FLOOR = 1e-12
# lr_prob_c1 is what P1 calls "platt": ridge C=1 on the probability, unlike the logit-scale Platt of the B8 scripts
CALIBRATED = ("lr_prob_c1", "isotonic", "beta", "venn_abers", "lr_prob_nopen", "lr_logit_nopen")
ARMS = ("raw80", "raw64") + CALIBRATED
BINS = ((0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 5000), (5000, 10**9))


def make_learner(name: str, cat_features: list[str], threads: int):
    """P1's learners.py instantiators."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {"cb": lambda: CatBoostClassifier(random_seed=SEED, thread_count=threads, verbose=False, cat_features=cat_features),
            "xgb": lambda: XGBClassifier(random_state=SEED, enable_categorical=True, n_jobs=threads),
            "lgbm": lambda: LGBMClassifier(random_state=SEED, n_jobs=threads, verbose=-1)}[name]()


def fit_learner(name: str, learner, x: pd.DataFrame, y: pd.Series) -> None:
    if name == "lgbm":
        learner.fit(x, y, categorical_feature=x.select_dtypes(include="category").columns.tolist())
    else:
        learner.fit(x, y)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), FLOOR, 1 - FLOOR)
    return np.log(p / (1 - p))


def calibrated_scores(p_cal: np.ndarray, y_cal: np.ndarray, p_test: np.ndarray, threads: int) -> tuple[dict[str, np.ndarray], dict]:
    """Positive-class scores of each calibrator on the test rows. The first four are P1's post_processing.py: fitted on
    the (n, 1) calibration scores, predicted on the (n, 1) test scores."""
    from betacal import BetaCalibration
    from venn_abers import VennAbersCalibrator
    cal, test = p_cal.reshape(-1, 1), p_test.reshape(-1, 1)
    out = {}
    out["lr_prob_c1"] = LogisticRegression(random_state=SEED, n_jobs=threads).fit(cal, y_cal).predict_proba(test)[:, 1]
    out["isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(cal, y_cal).predict(test)
    out["beta"] = BetaCalibration(parameters="abm").fit(cal, y_cal).predict(test)
    out["venn_abers"] = VennAbersCalibrator(random_state=SEED).predict_proba(
        p_cal=np.concatenate([1 - cal, cal], axis=1), y_cal=np.asarray(y_cal), p_test=np.concatenate([1 - test, test], axis=1))[:, 1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        out["lr_prob_nopen"] = LogisticRegression(penalty=None, max_iter=1000).fit(cal, y_cal).predict_proba(test)[:, 1]
        n_prob = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        out["lr_logit_nopen"] = LogisticRegression(penalty=None, max_iter=1000).fit(logit(p_cal).reshape(-1, 1), y_cal) \
            .predict_proba(logit(p_test).reshape(-1, 1))[:, 1]
        n_logit = sum(issubclass(w.category, ConvergenceWarning) for w in caught) - n_prob
    separable = bool(p_cal[y_cal == 1].min() > p_cal[y_cal == 0].max())
    return out, {"noconv_lr_prob_nopen": n_prob, "noconv_lr_logit_nopen": n_logit, "separable_cal": separable}


def run_cell(name: str, meta: dict, x_train, y_train, x_test, y_test, threads: int) -> dict:
    """One (task, fold, model): the 80 % baseline, then P1's calibration split (80 % of the training part) and its
    64 % model with the raw arm and every calibrator."""
    start = time.perf_counter()
    learner = make_learner(name, meta["cat_features"], threads)
    fit_learner(name, learner, x_train, y_train)
    p80 = learner.predict_proba(x_test)[:, 1]
    x_fit, x_cal, y_fit, y_cal = train_test_split(x_train, y_train, stratify=y_train, shuffle=True, train_size=0.8, random_state=SEED)
    learner = make_learner(name, meta["cat_features"], threads)
    fit_learner(name, learner, x_fit, y_fit)
    p64 = learner.predict_proba(x_test)[:, 1]
    p_cal = learner.predict_proba(x_cal)[:, 1]
    cal_scores, flags = calibrated_scores(p_cal, np.asarray(y_cal), p64, threads)
    scores = {"raw80": p80, "raw64": p64} | cal_scores
    y = np.asarray(y_test)
    row = dict(n_train=len(x_train), n_fit=len(x_fit), n_cal=len(x_cal), n_test=len(x_test), seconds=time.perf_counter() - start) | flags
    for arm, p in scores.items():
        row[f"brier_{arm}"] = brier_score_loss(y, p)
        row[f"logloss_{arm}"] = log_loss(y, p)
    return row


def run(p1_src: str, tasks, threads: int) -> None:
    sys.path.insert(0, p1_src)
    from modules.core.data import DatasetSuite
    suite = DatasetSuite("Tabarena-v0.1-binary", random_seed=SEED)
    done = pd.read_csv(OUTPUT) if os.path.exists(OUTPUT) else pd.DataFrame(columns=["task", "fold", "model"])
    seen = set(zip(done.task, done.fold, done.model))
    for i in range(suite.n_datasets):
        task = str(suite.dataset_suite.iloc[i]["name"])
        if tasks and task not in tasks:
            continue
        if all((task, f, m) in seen for f in range(5) for m in MODELS):
            continue
        try:
            run_task(suite, i, task, seen, threads)
        except Exception as e:  # a failing task stays missing and is retried on the next start
            print(f"FAILED {task}: {type(e).__name__}: {e}", flush=True)


def run_task(suite, i: int, task: str, seen: set, threads: int) -> None:
    ds = suite._load_openml_class_task(i)
    ds.convert_to_pandas()
    for step in ("detect_categorical", "convert_nan_to_unique_val", "encode_categoricals", "clean_numerical", "convert_nan_to_0"):
        ds.pre_process(step)
    target = ds.meta_data["target"]
    X, y = ds.df.drop(columns=[target]), ds.df[target]
    for fold, (tr, te) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y)):
        x_train, y_train = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
        x_test, y_test = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True)
        for name in MODELS:
            if (task, fold, name) in seen:
                continue
            row = dict(task=task, fold=fold, model=name) | run_cell(name, ds.meta_data, x_train, y_train, x_test, y_test, threads)
            pd.DataFrame([row]).to_csv(OUTPUT, mode="a", header=not os.path.exists(OUTPUT), index=False)
            print(f"{task:40s} fold {fold} {name:5s} {row['seconds']:7.1f}s", flush=True)


def rel(df: pd.DataFrame, metric: str, arm: str, base: str) -> pd.Series:
    """P1's statistic: 100 * (arm - base) / base per cell, cells with a baseline below 1e-12 dropped."""
    b = df[f"{metric}_{base}"]
    d = df[f"{metric}_{arm}"] - b
    return (100 * d.where(d.abs() >= 1e-12, 0.0) / b)[b.abs() > 1e-12]


def summary(df: pd.DataFrame, metric: str) -> list[str]:
    out = [f"  {'arm':14s} {'vs raw80 mean %':>16s} {'median %':>9s} {'improved':>9s}   {'vs raw64 mean %':>16s} {'median %':>9s} {'improved':>9s}"]
    for arm in ARMS[1:]:
        a, b = rel(df, metric, arm, "raw80"), rel(df, metric, arm, "raw64") if arm != "raw64" else None
        out.append(f"  {arm:14s} {a.mean():+16.2f} {a.median():+9.2f} {(a < 0).mean():9.1%}   "
                   + (f"{b.mean():+16.2f} {b.median():+9.2f} {(b < 0).mean():9.1%}" if b is not None else f"{'':>16s} {'':>9s} {'':>9s}"))
    return out


def decomposition(df: pd.DataFrame, title: str) -> list[str]:
    """Brier by calibration rows in absolute units: row cost (raw64 - raw80) and the P1 map's change (lr_prob_c1 - raw80),
    their difference being the map cost at equal rows (lr_prob_c1 - raw64). Single-class Brier."""
    out = ["", f"By calibration rows (16 % of the data), Brier, {title}, absolute change vs raw80 (single-class scale).",
           f"  {'cal rows':>12s} {'tasks':>5s} {'cells':>6s} {'raw64':>9s} {'median':>8s} {'lr_prob_c1':>11s} {'median':>8s} {'map cost':>9s}"
           f" {'unpen prob':>11s} {'unpen logit':>12s} {'tasks +row':>10s} {'tasks +map':>10s}"]
    for lo, hi in BINS:
        sub = df[(df.n_cal >= lo) & (df.n_cal < hi)]
        if len(sub) == 0:
            continue
        d = {arm: sub[f"brier_{arm}"] - sub["brier_raw80"] for arm in ("raw64", "lr_prob_c1", "lr_prob_nopen", "lr_logit_nopen")}
        out.append(f"  {f'{lo}-{hi}' if hi < 10**9 else f'{lo}+':>12s} {sub.task.nunique():5d} {len(sub):6d} {d['raw64'].mean():+9.5f} {d['raw64'].median():+8.5f}"
                   f" {d['lr_prob_c1'].mean():+11.5f} {d['lr_prob_c1'].median():+8.5f} {(d['lr_prob_c1'] - d['raw64']).mean():+9.5f}"
                   f" {d['lr_prob_nopen'].mean():+11.5f} {d['lr_logit_nopen'].mean():+12.5f}"
                   f" {int((d['raw64'].groupby(sub.task).mean() > 0).sum()):10d} {int(((d['lr_prob_c1'] - d['raw64']).groupby(sub.task).mean() > 0).sum()):10d}")
    return out


def reproduction(df: pd.DataFrame, archive: str) -> list[str]:
    """Absolute differences against P1's archived per-fold metrics (Linux, 30 cores, older scipy): the check that this
    run reproduces P1 on the tasks it covers. Use it on a few small tasks before the long run."""
    r = json.load(open(archive))
    names = {"raw80": "", "lr_prob_c1": ".platt", "isotonic": ".isotonic", "beta": ".beta", "venn_abers": ".venn_abers"}
    out = ["", "Reproduction of P1's archived metrics (|this run - archive| per cell):",
           f"  {'metric':8s} {'arm':12s} {'median':>9s} {'max':>9s} {'cells':>6s}  task of the max"]
    for metric, key in (("brier", "brier_score"), ("logloss", "log_loss")):
        for arm, suffix in names.items():
            d = [(abs(c[f"{metric}_{arm}"] - r[c["model"] + suffix][c["task"]][c["fold"]][key]), c["task"])
                 for c in df.to_dict("records") if c["task"] in r[c["model"] + suffix]]
            out.append(f"  {metric:8s} {arm:12s} {np.median([x for x, _ in d]):9.2e} {max(d)[0]:9.2e} {len(d):6d}  {max(d)[1]}" if d
                       else f"  {metric:8s} {arm:12s} no matching cells")
    return out


def report(archive: str | None) -> list[str]:
    df = pd.read_csv(OUTPUT)
    out = ["Scope: cb, xgb and lgbm at defaults only; P1's headline pools 21 learners. For these three P1's own Platt effect is small and mixed.",
           "Bins are different tasks, so a size effect cannot be separated from task identity; tasks +row / +map count tasks with a positive task-mean cost.",
           "A few tasks (APSFailure, hazelnut-spread-contaminant-detection, polish_companies_bankruptcy, taiwanese_bankruptcy_prediction) carry most of the mean %; read the medians.",
           f"E4: {df.task.nunique()} tasks, {len(df)} cells of task x fold x model. Statistic: 100 * (arm - base) / base per cell, then the mean and the median.",
           "raw80 is P1's uncalibrated baseline (80 % of the data), raw64 the same learner on the 64 % part. Brier is single-class (half the B8 scale).",
           "The vs raw80 and vs raw64 columns use different denominators and do not add up. XGBoost scores stay float32 as in P1, so its raw and isotonic",
           "log loss is clipped at 1.2e-7 and the other arms at 2.2e-16; do not compare raw and calibrated log loss for xgb as if the floor were equal.",
           f"Unpenalised fits that did not converge: prob {int(df.noconv_lr_prob_nopen.sum())}, logit {int(df.noconv_lr_logit_nopen.sum())}; separable calibration sets {int(df.separable_cal.sum())}; of {len(df)} cells.",
           f"Missing cells of {df.task.nunique()} x 5 x {len(MODELS)}: {df.task.nunique() * 5 * len(MODELS) - len(df)}; the run covers {df.task.nunique()} of 30 tasks."]
    for metric in ("brier", "logloss"):
        for model in (None,) + MODELS:
            sub = df if model is None else df[df.model == model]
            out += ["", f"{metric}, {'all models' if model is None else model}: {len(sub)} cells"] + summary(sub, metric)
    for model in (None,) + MODELS:
        out += decomposition(df if model is None else df[df.model == model], "all models" if model is None else model)
    if archive:
        out += reproduction(df, archive)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-src", default=None)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--archive", default=None, help="P1's archive results.txt, for the reproduction check")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.run:
        run(a.p1_src, a.tasks, a.threads)
    if a.report:
        lines = report(a.archive)
        open(OUTPUT.replace(".csv", ".txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
