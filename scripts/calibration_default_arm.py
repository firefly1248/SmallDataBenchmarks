"""B9 (calibration_default_arm_plan.md): P1-style Platt on stored B8 scores (R1) and a default-hyperparameter arm (R2).

R1 recomputes calibrators from the class scores of results/ckpt/strict-split, no model fits.
R2 fits seven default models on the B8 layout (A, C, test; blocks 1 and 2; one full fit per outer
fold) into results/ckpt/default-arm/<model>.joblib and evaluates every variant from the stored scores.

Usage: uv run python -m scripts.calibration_default_arm --r1
       uv run python -m scripts.calibration_default_arm --gate
       uv run python -m scripts.calibration_default_arm --time
       uv run python -m scripts.calibration_default_arm --run [--task binary|multiclass] [--models M ...] [--datasets D ...]
       uv run python -m scripts.calibration_default_arm --report [--fresh]
       uv run python -m scripts.calibration_default_arm --audit
"""
import torch  # must precede catboost to win the OpenMP init race

import argparse
import hashlib
import json
import os
import time
import warnings
from functools import cache, partial

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from benchmark.calibration import FLOOR, log_loss_floored
from benchmark.checkpoints import CKPT_DIR, atomic_dump, ckpt_path
from benchmark.data import load_data_df
from benchmark.models.build import build_forest, build_hgb, build_lgbm, build_xgboost
from benchmark.models.grid_search import build_grid_search
from benchmark.models.wrappers import CatBoostNativeWrapper
from config import N_INNER_FOLDS, N_OUTER_FOLDS, RANDOM_STATE
from scripts.calibration_own_oof import THREAD_PARAMS, build as build_tuned
from scripts.calibration_strict_split import (BOOSTERS, FITS, FULL, TWIN, Frame, contrast_test, evaluate,
                                              holm_family, line, own_brier, own_ece, population, split_indices,
                                              timing_datasets)
from scripts.calibration_strict_split import OUT_DIR as B8_DIR
from scripts.calibration_strict_split import N_JOBS

OUT_DIR = os.path.join(CKPT_DIR, "default-arm")
EVAL_DIR = os.path.join(OUT_DIR, "eval")
OUTPUT = "results/calibration_default_arm"
P1_OUTPUT = "results/calibration_p1_platt"
SPEC = "calibration_default_arm_plan.md"
FINDINGS = "calibration_default_arm_findings.md"
MODELS = ("nb", "knn", "hgb", "random_forest", "lgbm", "xgboost", "catboost")  # cheapest first
PARALLEL = {"catboost": (4, 3), "random_forest": (4, 3), "xgboost": (16, 1), "lgbm": (16, 1),
            "hgb": (16, None), "knn": (16, None), "nb": (16, None)}
B8_MODELS = ("catboost", "xgboost", "lgbm", "random_forest", "svc", "catboost_logloss", "xgboost_logloss", "lgbm_logloss")
TWINS = tuple(TWIN.values())
EPS = float(np.finfo(np.float64).eps)
LR_VARIANTS = ("lr_prob_c1", "lr_prob_nopen", "lr_logit_nopen", "isotonic_p1")
R1_NAMES = ("isotonic", "platt", "beta") + LR_VARIANTS
R2_NAMES = tuple(FITS) + LR_VARIANTS
EXTRA = ("log_loss_1e-12", "log_loss_eps")
METRICS = FULL + EXTRA
R1_METRICS = ("ece", "brier", "log_loss_1e-3", "log_loss") + EXTRA
BLOCKS = (1, 2)
COUNTS = ("nonconv", "separable")
COST_GATE_HOURS = 5.0


# ---------------------------------------------------------------- metrics and the P1-style calibrators

def log_loss_eps(y: np.ndarray, p: np.ndarray) -> float:
    """sklearn's default clip for float64 scores, as P1 used: sklearn's own ``log_loss`` has no ``eps`` argument
    and clips at the dtype's eps, which is 1.2e-7 for the float32 scores XGBoost emits."""
    return log_loss_floored(y, np.asarray(p, dtype=np.float64), floor=EPS)


def evaluate_p(labels, probs, metrics=FULL) -> dict:
    """B8's metrics plus the log loss at the 1e-12 floor and at eps, on float64 scores."""
    out = evaluate(labels, probs, [m for m in metrics if m not in EXTRA])
    y, p = np.concatenate(labels), np.vstack(probs).astype(np.float64)
    if "log_loss_1e-12" in metrics:
        out["log_loss_1e-12"] = log_loss_floored(y, p, floor=1e-12)
    if "log_loss_eps" in metrics:
        out["log_loss_eps"] = log_loss_eps(y, p)
    return out


class Fitted:
    """A fitted calibrator: callable on (n, 2) class scores, with the solver's status."""

    def __init__(self, fn, converged=True, separable=False):
        self.fn, self.converged, self.separable = fn, converged, separable

    def __call__(self, p):
        return self.fn(p)


def _pair(q: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - q, q])


def _logit(s: np.ndarray) -> np.ndarray:
    s = np.clip(s, FLOOR, 1 - FLOOR)
    return np.log(s / (1 - s))


def fit_lr(name: str, prob: np.ndarray, y: np.ndarray) -> Fitted:
    """P1's Platt (lr_prob_c1: sklearn defaults, C=1, L2, on the positive-class score as an (n,1) matrix) and the
    unpenalised variants on the score or its logit. Scores are cast to float64 first."""
    feat = _logit if name == "lr_logit_nopen" else (lambda s: s)
    penalty = "l2" if name == "lr_prob_c1" else None
    s = prob[:, 1].astype(np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lr = LogisticRegression(random_state=RANDOM_STATE, penalty=penalty, max_iter=100 if penalty else 1000)
        lr.fit(feat(s)[:, None], y)
    pos, neg = s[y == 1], s[y == 0]
    separable = bool(pos.min() > neg.max() or pos.max() < neg.min())
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return Fitted(lambda p: _pair(lr.predict_proba(feat(p[:, 1].astype(np.float64))[:, None])[:, 1]),
                  converged, separable)


def fit_isotonic_p1(prob: np.ndarray, y: np.ndarray) -> Fitted:
    """P1's isotonic: sklearn on the positive-class score, no normalisation, so exact 0 and 1 can occur."""
    iso = IsotonicRegression(out_of_bounds="clip").fit(prob[:, 1].astype(np.float64), y)
    return Fitted(lambda p: _pair(iso.predict(p[:, 1].astype(np.float64))))


def fit_variant(name: str, prob: np.ndarray, y: np.ndarray):
    if name == "isotonic_p1":
        return fit_isotonic_p1(prob, y)
    if name in LR_VARIANTS:
        return fit_lr(name, prob, y)
    return FITS[name](prob, y)


# ---------------------------------------------------------------- the P1 statistic

def p1_relative(base: np.ndarray, new: np.ndarray, drop_below: float = 1e-12) -> np.ndarray:
    """P1's relative change in percent, 100 * d / |base| with |d| < 1e-12 counted as 0; cells whose baseline is
    below ``drop_below`` are dropped (P1 drops only effectively zero baselines; 0.01 is this study's sensitivity)."""
    base, new = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    d = new - base
    d = np.where(np.abs(d) < 1e-12, 0.0, d)
    keep = np.abs(base) >= drop_below
    return 100 * d[keep] / np.abs(base[keep])


def p1_summary(rel: np.ndarray, n_all: int) -> str:
    if len(rel) == 0:
        return "no cells"
    return (f"mean {rel.mean():+7.1f} %  median {np.median(rel):+7.1f} %  improved {100 * (rel < 0).mean():4.0f} %  "
            f"cells {len(rel)} of {n_all}")


def p1_table(long, models, variants, metric, baseline, datasets, drop_below) -> list[str]:
    """P1's statistic per calibrator over the per-split cells of the given models and datasets."""
    per_cell = (long.split == "avg") if baseline == "raw_full" else (long.split != "avg")  # raw_full has no per-split rows
    sub = long[long.model.isin(models) & per_cell & (long["size"] == "full")
               & long.dataset.isin(datasets) & long.block.isin(BLOCKS)]
    wide = sub.pivot_table(index=["model", "dataset", "block", "split"], columns="variant", values=metric)
    out = []
    for v in variants:
        pair = wide[[baseline, v]].dropna()
        out.append(f"    {v:16s} {p1_summary(p1_relative(pair[baseline], pair[v], drop_below), len(pair))}")
    return out


# ---------------------------------------------------------------- default models

def _preprocessing(cat_cols):
    return list(build_grid_search("svc", None, cat_cols).estimator.steps[:-1])


def build_default(model: str, n_classes: int, cat_cols: list, threads):
    """Library defaults: no tuning, no class weights. CatBoost is built bare (the repo builder forces Bernoulli and
    a prior start); knn and nb take the preprocessing of the repo's svc."""
    if model == "catboost":
        return CatBoostNativeWrapper(cat_cols=cat_cols, prior_start=False, random_state=RANDOM_STATE, verbose=0,
                                     thread_count=threads)
    est = {"xgboost": lambda: build_xgboost({}, n_classes, cat_cols),
           "lgbm": lambda: build_lgbm({}, n_classes, cat_cols),
           "hgb": lambda: build_hgb({}, n_classes, cat_cols),
           "random_forest": lambda: build_forest({}, n_classes, cat_cols),
           "knn": lambda: Pipeline(_preprocessing(cat_cols) + [("knn", KNeighborsClassifier(5))]),
           "nb": lambda: Pipeline(_preprocessing(cat_cols) + [("nb", GaussianNB())])}[model]()
    if threads is not None:
        est.set_params(**{k: threads for k in est.get_params() if k.split("__")[-1] in THREAD_PARAMS})
    return est


def fit_job(make, X_fit, y_fit, X_preds) -> list[np.ndarray]:
    """Fit a fresh model on the given rows and score each frame in ``X_preds``."""
    p = make().fit(X_fit, y_fit).predict_proba(pd.concat(X_preds, ignore_index=True))
    cuts = np.cumsum([len(x) for x in X_preds])[:-1]
    return np.split(p, cuts)


def outer_parts(dataset: str):
    """(fold, X_train, y_train, X_test, y_test) of the outer split as run_nested_cv makes it."""
    X, y, cat_cols = load_data_df(dataset)
    outer = StratifiedKFold(N_OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    parts = [(fold, X.iloc[tr].reset_index(drop=True), y[tr], X.iloc[te].reset_index(drop=True), y[te])
             for fold, (tr, te) in enumerate(outer.split(X, y))]
    return parts, int(np.unique(y).size), cat_cols


@cache
def outer_labels(dataset: str) -> list:
    return [y for *_, y in outer_parts(dataset)[0]]


def fit_cell(make_for, parts, n_classes, block):
    """One (dataset, block): four splits x four outer folds; {q: entry} with per-fold lists, no A scores."""
    n_at_once = make_for[1]
    jobs = []
    for fold, X_train, y_train, X_test, _ in parts:
        for q, (a, c) in enumerate(split_indices(y_train, block)):
            assert np.unique(y_train[a]).size == n_classes == np.unique(y_train[c]).size, (fold, q)
            jobs.append((fold, q, c, y_train, X_train.iloc[a], y_train[a], X_train.iloc[c], X_test))
    start = time.perf_counter()
    preds = Parallel(n_jobs=n_at_once)(
        delayed(fit_job)(make_for[0], X_a, y_a, [X_c, X_test]) for _, _, _, _, X_a, y_a, X_c, X_test in jobs)
    wall = time.perf_counter() - start
    entries = {q: {"C_idx": [], "C_scores": [], "C_labels": [], "test_scores": [], "time": wall}
               for q in range(N_INNER_FOLDS)}
    for (fold, q, c, y_train, *_), (p_c, p_t) in zip(jobs, preds):
        e = entries[q]
        e["C_idx"].append(c), e["C_scores"].append(p_c), e["C_labels"].append(y_train[c]), e["test_scores"].append(p_t)
    return entries


def fit_full(make_for, parts):
    """The default model on all of T_f, once per outer fold: {"test_scores": [...], "time"}."""
    start = time.perf_counter()
    preds = Parallel(n_jobs=make_for[1])(delayed(fit_job)(make_for[0], X_train, y_train, [X_test])
                                         for _, X_train, y_train, X_test, _ in parts)
    return {"test_scores": [p[0] for p in preds], "time": time.perf_counter() - start}


def excluded() -> dict:
    path = os.path.join(OUT_DIR, "excluded.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def exclude(model, dataset, block, reason):
    out = excluded()
    out.setdefault(model, {})[f"{dataset}|{block}"] = reason
    json.dump(out, open(os.path.join(OUT_DIR, "excluded.json"), "w"), indent=1)


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def pin_spec():
    """Write the spec's sha256 before the first fit; refuse to go on if the file changed since."""
    path = os.path.join(OUT_DIR, "spec.sha256")
    if os.path.exists(path):
        assert open(path).read().strip() == sha256(SPEC), f"{SPEC} changed since the first fit"
    else:
        open(path, "w").write(sha256(SPEC) + "\n")


def run(models, datasets, blocks=BLOCKS):
    os.makedirs(OUT_DIR, exist_ok=True)
    pin_spec()
    pop = population().set_index("dataset")
    for model in models:
        threads_at_once = PARALLEL[model]
        path = os.path.join(OUT_DIR, f"{model}.joblib")
        done = joblib.load(path) if os.path.exists(path) else {}
        for dataset in datasets:
            todo_full = "full" not in done.get(dataset, {}) and f"{dataset}|0" not in excluded().get(model, {})
            todo = [b for b in blocks if pop.loc[dataset, f"covered_{b}"] and f"{dataset}|{b}" not in excluded().get(model, {})
                    and not all((b, q) in done.get(dataset, {}) for q in range(N_INNER_FOLDS))]
            if not todo_full and not todo:
                continue
            parts, n_classes, cat_cols = outer_parts(dataset)
            make_for = (partial(build_default, model, n_classes, cat_cols, threads_at_once[1]), threads_at_once[0])
            for block in ([0] if todo_full else []) + todo:
                for attempt in range(3):
                    try:
                        result = fit_full(make_for, parts) if block == 0 else fit_cell(make_for, parts, n_classes, block)
                        break
                    except Exception as err:  # noqa: BLE001 - a failing cell is retried twice, then excluded
                        reason = repr(err)  # the except clause unbinds err
                        print(f"{model} {dataset} block {block} attempt {attempt + 1} failed: {reason}", flush=True)
                else:
                    exclude(model, dataset, block, reason)
                    continue
                if block == 0:
                    done.setdefault(dataset, {})["full"] = result
                    wall = result["time"]
                else:
                    done.setdefault(dataset, {}).update({(block, q): e for q, e in result.items()})
                    wall = result[0]["time"]
                atomic_dump(done, path)
                print(f"{model:14s} {dataset:40s} {'full' if block == 0 else f'block {block}':8s} {wall:7.1f}s", flush=True)


# ---------------------------------------------------------------- rows from stored scores

def variants_of(entry, names):
    """Per outer fold, the raw test class scores and each variant's (fitted on C only), and the solver counts."""
    folds = range(len(entry["test_scores"]))
    out, counts = {"raw_A": list(entry["test_scores"])}, {}
    for name in names:
        maps = [fit_variant(name, entry["C_scores"][f], entry["C_labels"][f]) for f in folds]
        out[name] = [m(entry["test_scores"][f]) for f, m in zip(folds, maps)]
        if name in LR_VARIANTS[:3]:
            counts[name] = {"nonconv": sum(not m.converged for m in maps), "separable": sum(m.separable for m in maps)}
    return out, counts


def cell_rows(model, dataset, block, entries, labels, full_scores, n_classes, names, metrics):
    """All rows of one (model, dataset, block): per split, the four-split mean, and raw_full."""
    warnings.filterwarnings("ignore", message="The y_prob values do not sum to one")
    base = dict(model=model, dataset=dataset, n_classes=n_classes,
                task="binary" if n_classes == 2 else "multiclass", block=block)
    names = [n for n in names if n not in LR_VARIANTS or n_classes == 2]
    rows = []
    for q in range(N_INNER_FOLDS):
        variants, counts = variants_of(entries[(block, q)], names)
        for v, probs in variants.items():
            rows.append(base | dict(variant=v, size="full", draw=0, split=q) | evaluate_p(labels, probs, metrics)
                        | counts.get(v, {}))
    frame = pd.DataFrame(rows)
    cols = [c for c in frame.columns if c in metrics or c in COUNTS]
    mean = frame.groupby("variant")[cols].mean().reset_index()
    mean["split"] = "avg"
    rows += [base | dict(size="full", draw=0) | r for r in mean.to_dict("records")]
    rows.append(base | dict(variant="raw_full", size="full", draw=0, split="avg") | evaluate_p(labels, full_scores, metrics))
    return rows


def r1_model(model):
    """R1 rows of one B8 model: binary datasets with both primary blocks finished."""
    pop = population().set_index("dataset")
    ckpt, stored = joblib.load(os.path.join(B8_DIR, f"{model}.joblib")), joblib.load(ckpt_path(model))
    todo = [(d, b) for d, e in ckpt.items() for b in BLOCKS
            if pop.loc[d, "task"] == "binary" and all((b, q) in e for q in range(N_INNER_FOLDS))]
    results = Parallel(n_jobs=N_JOBS)(
        delayed(cell_rows)(model, d, b, {k: v for k, v in ckpt[d].items() if k[0] == b}, stored[d]["labels"],
                           stored[d]["preds"], 2, R1_NAMES, R1_METRICS) for d, b in todo)
    return [row for rows in results for row in rows]


def r1():
    start = time.perf_counter()
    rows = []
    for model in B8_MODELS:
        rows += r1_model(model)
        print(f"R1 {model:18s} {len(rows)} rows  {time.perf_counter() - start:6.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"{P1_OUTPUT}.csv", index=False)


def eval_model(model, fresh=False):
    """R2 rows of one default model for the datasets with both blocks and the full fit, cached under eval/."""
    os.makedirs(EVAL_DIR, exist_ok=True)
    cache_path = os.path.join(EVAL_DIR, f"{model}.joblib")
    cache = {} if fresh or not os.path.exists(cache_path) else joblib.load(cache_path)
    ckpt = joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
    todo = [(d, b) for d, e in ckpt.items() for b in BLOCKS if (d, b) not in cache and "full" in e
            and all((b, q) in e for q in range(N_INNER_FOLDS))]
    results = Parallel(n_jobs=N_JOBS)(delayed(_eval_cell)(model, d, b, ckpt[d], outer_labels(d)) for d, b in todo)
    cache.update(dict(zip(todo, results)))
    atomic_dump(cache, cache_path)
    return cache


def _eval_cell(model, dataset, block, entries, labels):
    return cell_rows(f"{model}_default", dataset, block, {k: v for k, v in entries.items() if k != "full"}, labels,
                     entries["full"]["test_scores"], int(max(map(np.max, labels))) + 1, R2_NAMES, METRICS)


def build_csv(fresh=False):
    rows = []
    for model in MODELS:
        if os.path.exists(os.path.join(OUT_DIR, f"{model}.joblib")):
            for cell in eval_model(model, fresh).values():
                rows += cell
    long = pd.DataFrame(rows)
    long.to_csv(f"{OUTPUT}.csv", index=False)
    return long


# ---------------------------------------------------------------- tests of the contrasts

def nolevel(t):
    """Log-loss contrasts carry no level verdict: the margin is defined for Brier only."""
    return t | {"level": False}


def _tests(fr, pairs, metric, population, level=True):
    """{name: contrast_test} over the datasets of the population; pairs are (name, models, a, b)."""
    out = {}
    for name, models, a, b in pairs:
        d = fr.diff(models, a, b, metric, population)
        t = contrast_test(d.to_numpy())
        out[name] = t if level else nolevel(t)
    return out


def _block(title, tests, holm=True):
    tests = holm_family(tests) if holm else tests
    return [title] + [line(k, t) for k, t in tests.items()]


def stratum(pop, primary, strata):
    return {label: [d for d in primary if lo <= pop.loc[d, "c_min"] < hi] for label, (lo, hi) in strata.items()}


def solver_counts(long, models, primary):
    sub = long[long.model.isin(models) & long.dataset.isin(primary) & (long.split != "avg")]
    out = []
    for v in LR_VARIANTS[:3]:
        s = sub[sub.variant == v]
        out.append(f"    {v:16s} fits {len(s) * 4:6d}  not converged {int(s.nonconv.sum()):5d}  separable C {int(s.separable.sum()):5d}")
    return out


def report_r1(long, pop):
    primary = list(pop[(pop.c_min >= 50) & (pop.task == "binary")].dataset)
    allbin = list(pop[pop.task == "binary"].dataset)
    fr = Frame(long, pop, BLOCKS)
    groups = {"tuned": BOOSTERS, "twins": TWINS}
    out = [f"R1: P1-style Platt on stored B8 scores (binary; primary c_min >= 50: {len(primary)} datasets, all binary: {len(allbin)})", ""]
    chain = {}
    for g, models in groups.items():
        for k, a, b in [("S2 lr_logit_nopen - platt", "lr_logit_nopen", "platt"),
                        ("S3 lr_prob_nopen - lr_logit_nopen", "lr_prob_nopen", "lr_logit_nopen"),
                        ("S4 lr_prob_c1 - lr_prob_nopen", "lr_prob_c1", "lr_prob_nopen"),
                        ("T  lr_prob_c1 - platt", "lr_prob_c1", "platt")]:
            chain[f"{g}: {k}"] = (f"{g}: {k}", models, a, b)
    tests = _tests(fr, list(chain.values()), "brier", primary)
    out += _block("Family F, brier, Holm over 8 (negative: first is better)", tests) + [""]
    out.append("Descriptive. Brier on the primary datasets, tuned and twins:")
    for g, models in groups.items():
        for name, a, b in [("lr_prob_c1 - raw_A", "lr_prob_c1", "raw_A"), ("raw_A - raw_full", "raw_A", "raw_full"),
                           ("lr_prob_c1 - raw_full", "lr_prob_c1", "raw_full"), ("platt - raw_A", "platt", "raw_A"),
                           ("lr_prob_c1 - raw_A (all 52)", "lr_prob_c1", "raw_A")]:
            pops = allbin if "all 52" in name else primary
            t = contrast_test(fr.diff(models, a, b, "brier", pops).to_numpy())
            out.append(line(f"{g}: {name}", t))
    out.append("")
    for metric in ("log_loss_1e-3", "log_loss_eps"):
        out += _block(f"Family F on {metric} (no level verdict, no Holm)",
                      _tests(fr, list(chain.values()), metric, primary, level=False), holm=False)
    out += ["", "S4 by |C| stratum (brier; c_min below 200 / 200 and above):"]
    for label, ds in stratum(pop, primary, {"c_min < 200": (0, 200), "c_min >= 200": (200, 10 ** 9)}).items():
        for g, models in groups.items():
            out.append(line(f"{g}: S4, {label} ({len(ds)})", contrast_test(fr.diff(
                models, "lr_prob_c1", "lr_prob_nopen", "brier", ds).to_numpy())))
    out += ["", "Solver status of the unpenalised and C=1 fits on the primary datasets (tuned boosters):"]
    out += solver_counts(long, BOOSTERS, primary)
    clean = [d for d in primary if long[long.dataset.isin([d]) & long.model.isin(BOOSTERS + TWINS)
                                        & long.variant.isin(LR_VARIANTS[:3]) & (long.split == "avg")]
             [list(COUNTS)].to_numpy().sum() == 0]
    out.append(f"  datasets with no separable or non-converged fit in any model: {len(clean)} of {len(primary)}")
    for g, models in groups.items():
        for k, a, b in [("S2", "lr_logit_nopen", "platt"), ("S3", "lr_prob_nopen", "lr_logit_nopen"),
                        ("S4", "lr_prob_c1", "lr_prob_nopen")]:
            out.append(line(f"{g}: {k}, clean datasets", contrast_test(fr.diff(models, a, b, "brier", clean).to_numpy())))
    out += ["", "Floors: (isotonic variant - raw_A) by log-loss floor, primary datasets; share of datasets where the sign differs between 1e-3 and eps:"]
    for g, models in {**groups, "random_forest": ("random_forest",), "svc": ("svc",)}.items():
        for v in ("isotonic", "isotonic_p1"):
            floors = {"log_loss_1e-3": "1e-3", "log_loss": "1e-6", "log_loss_1e-12": "1e-12", "log_loss_eps": "eps"}
            cells = {m: fr.diff(models, v, "raw_A", m, primary) for m in floors}
            flip = int((np.sign(cells["log_loss_1e-3"]) != np.sign(cells["log_loss_eps"])).sum())
            out.append(f"  {g:14s} {v:12s} " + "  ".join(f"{floors[m]:>5s} {c.mean():+.4f}" for m, c in cells.items())
                       + f"  sign differs on {flip} of {len(primary)}")
    out += ["", "Per model, brier, primary datasets (lr_prob_c1 - raw_A, platt - raw_A, share worse than raw_A for lr_prob_c1):"]
    for m in B8_MODELS:
        d, p = fr.diff((m,), "lr_prob_c1", "raw_A", "brier", primary), fr.diff((m,), "platt", "raw_A", "brier", primary)
        out.append(f"  {m:18s} lr_prob_c1 {d.mean():+.4f}  platt {p.mean():+.4f}  worse on {int((d > 0).sum())} of {len(d)}")
    out += ["", "P1's statistic (relative change against raw_A, per split cell; P1's rule, then baselines below 0.01 dropped):"]
    for metric in ("brier", "log_loss_eps"):
        for label, models in {**groups, "all eight": B8_MODELS}.items():
            for drop in (1e-12, 0.01):
                out.append(f"  {metric}, {label}, drop below {drop:g}")
                out += p1_table(long, models, ("platt", "beta", "isotonic", "lr_prob_c1", "isotonic_p1"), metric,
                                "raw_A", primary, drop)
    return out


def report_r2(long, pop):
    primary = list(pop[(pop.c_min >= 50) & (pop.task == "binary")].dataset)
    allbin = list(pop[pop.task == "binary"].dataset)
    fr = Frame(long, pop, BLOCKS)
    boosters = ("catboost_default", "xgboost_default", "lgbm_default")
    skewed = ("nb_default", "knn_default")
    out = [f"R2: default-hyperparameter arm (binary primary: {len(primary)} datasets)", ""]
    groups = {"catboost_default": ("catboost_default",), "xgboost+lgbm_default": ("xgboost_default", "lgbm_default")}
    d_tests = _tests(fr, [(f"{g}: {c} - raw_A", ms, c, "raw_A") for g, ms in groups.items()
                          for c in ("isotonic", "venn_abers", "platt", "beta")], "brier", primary)
    out += _block("Family D, brier, Holm over 8 (negative: the calibrator helps)", d_tests)
    for g in groups:
        platt, iso = d_tests[f"{g}: platt - raw_A"], d_tests[f"{g}: isotonic - raw_A"]
        like = ("twin-like" if platt["level"] and iso["mean"] > 0 else
                "tuned-like" if platt["mean"] < 0 and holm_family(d_tests)[f"{g}: platt - raw_A"]["holm"] < 0.05 else "neither")
        out.append(f"  rule: {g} is {like}")
    out.append("")
    g1 = fr.diff(skewed, "venn_abers", "beta", "log_loss_1e-3", primary)
    g2 = fr.diff(boosters, "venn_abers", "beta", "log_loss_1e-3", primary)
    both = g1.index.intersection(g2.index)
    g_tests = {"G1 (venn_abers - beta), nb+knn": nolevel(contrast_test(g1.to_numpy())),
               "G1 - G2": nolevel(contrast_test((g1[both] - g2[both]).to_numpy()))}
    out += _block("Family G, log_loss_1e-3, Holm over 2", g_tests) + ["", "Descriptive:"]
    out.append(line("G2 (venn_abers - beta), three default boosters", nolevel(contrast_test(g2.to_numpy()))))
    for metric in ("log_loss_1e-3", "log_loss_eps", "brier"):
        for label, models in {"nb": ("nb_default",), "knn": ("knn_default",), "boosters": boosters}.items():
            out.append(line(f"{metric}: venn_abers - beta, {label}", nolevel(contrast_test(
                fr.diff(models, "venn_abers", "beta", metric, primary).to_numpy()))))
    tuned = Frame(pd.read_csv("results/calibration_strict_split.csv"), pop, BLOCKS)
    out += ["", "Default against tuned and twins, (calibrator - raw_A) on brier, default minus tuned / twin, paired over datasets:"]
    for m in ("catboost", "xgboost", "lgbm"):
        for c in ("platt", "beta"):
            dflt = fr.diff((f"{m}_default",), c, "raw_A", "brier", primary)
            for label, other in (("tuned", m), ("twin", TWIN[m])):
                ref = tuned.diff((other,), c, "raw_A", "brier", primary)
                ix = dflt.index.intersection(ref.index)
                out.append(line(f"{m} {c}, default - {label}", contrast_test((dflt[ix] - ref[ix]).to_numpy())))
    out += ["", "raw_A - raw_full, brier (the price of the held-out rows), default boosters; B8 tuned boosters +0.0060 / +0.0086, twins +0.0040 / +0.0074:"]
    for task, ds in (("binary primary", primary), ("multiclass primary", list(pop[(pop.c_min >= 50) & (pop.task == "multiclass")].dataset))):
        d = fr.diff(boosters, "raw_A", "raw_full", "brier", ds)
        out.append(line(task, contrast_test(d.to_numpy())) if len(d) else f"  {task}: not run")
    out += ["", "catboost_default, H1/H5 split (brier, then log_loss_eps):"]
    for metric in ("brier", "log_loss_eps"):
        for name, a, b in [("lr_prob_c1 - raw_A", "lr_prob_c1", "raw_A"), ("raw_A - raw_full", "raw_A", "raw_full"),
                           ("lr_prob_c1 - raw_full", "lr_prob_c1", "raw_full"), ("platt - raw_A", "platt", "raw_A")]:
            out.append(line(f"{metric}: {name}", nolevel(contrast_test(fr.diff(("catboost_default",), a, b, metric, primary).to_numpy()))))
    out += ["", "lr_* and isotonic_p1 against platt, brier, every default model:"]
    for m in MODELS:
        ms = (f"{m}_default",)
        out.append(f"  {m:14s} " + "  ".join(f"{v} {fr.diff(ms, v, 'platt', 'brier', primary).mean():+.4f}" for v in LR_VARIANTS))
    out += ["", "Raw ece, brier_rel and (calibrator - raw_A) on brier per default model, primary binary:"]
    for m in MODELS:
        ms = (f"{m}_default",)
        raw = fr.per_dataset(ms, "raw_A", "ece", primary).mean()
        rel = fr.per_dataset(ms, "raw_A", "brier_rel", primary).mean()
        gains = "  ".join(f"{c} {fr.diff(ms, c, 'raw_A', 'brier', primary).mean():+.4f}" for c in R2_NAMES)
        out.append(f"  {m:14s} ece {raw:.4f}  brier_rel {rel:.4f}  {gains}")
    out += ["", "P1's statistic against raw_A and against raw_full (per split cell, binary primary):"]
    for metric in ("brier", "log_loss_eps"):
        for label, models in {"all seven": tuple(f"{m}_default" for m in MODELS),
                              "without nb and knn": boosters + ("hgb_default", "random_forest_default"),
                              "nb and knn": skewed}.items():
            for base in ("raw_A", "raw_full"):
                for drop in (1e-12, 0.01):
                    out.append(f"  {metric}, {label}, against {base}, drop below {drop:g}")
                    out += p1_table(long, models, ("platt", "beta", "isotonic", "venn_abers", "lr_prob_c1"), metric, base, primary, drop)
    out += ["", "Sensitivity, all 52 binary (Family D, brier):"]
    out += _block("", _tests(fr, [(f"{g}: {c} - raw_A", ms, c, "raw_A") for g, ms in groups.items()
                                  for c in ("isotonic", "venn_abers", "platt", "beta")], "brier", allbin))[1:]
    return out


def header(pop):
    return "\n".join([
        f"B9, specified in {SPEC} (sha256 {sha256(SPEC)}); not pre-registered, see the spec.",
        f"B8 inputs: scripts/calibration_strict_split.py sha256 {sha256('scripts/calibration_strict_split.py')}, "
        f"results/calibration_strict_split.csv sha256 {sha256('results/calibration_strict_split.csv')}.",
        f"Population: {len(pop)} datasets, primary c_min >= 50: {int((pop.c_min >= 50).sum())}; excluded cells: "
        f"{json.dumps(excluded())}.",
        "Differences are first minus second; negative means the first is better. 'level': the whole 95 % bootstrap interval within +-0.002 (Brier only).",
        "Wilcoxon over datasets, per-dataset mean over the models of the group, blocks 1 and 2.", ""])


def report(pop, fresh=False):
    assert open(os.path.join(OUT_DIR, "spec.sha256")).read().strip() == sha256(SPEC), f"{SPEC} changed since the first fit"
    pop = pop.set_index("dataset", drop=False)
    r1_long, r2_long = pd.read_csv(f"{P1_OUTPUT}.csv"), build_csv(fresh)
    text = header(pop) + "\n".join(report_r1(r1_long, pop) + ["", ""] + report_r2(r2_long, pop))
    open(f"{OUTPUT}.txt", "w").write(text + "\n")
    print(text)


# ---------------------------------------------------------------- gates

def newton_lr(x: np.ndarray, y: np.ndarray, c: float = 1.0) -> np.ndarray:
    """(slope, intercept) minimising 0.5 slope^2 + c * log loss, intercept unpenalised: the independent check of lbfgs."""
    X, w = np.column_stack([x, np.ones_like(x)]), np.zeros(2)
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ w))
        grad = np.array([w[0], 0.0]) + c * X.T @ (p - y)
        hess = np.diag([1.0, 0.0]) + c * (X.T * (p * (1 - p))) @ X
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.abs(step).max() < 1e-13:
            break
    return w


def gate0(n=20, seed=0):
    """G0: recomputed raw_A, platt, raw_full rows reproduce the B8 csv; lr_prob_c1 is P1's code path and the Newton solve."""
    b8 = pd.read_csv("results/calibration_strict_split.csv")
    b8 = b8[(b8.split == "avg") & (b8["size"] == "full") & b8.block.isin(BLOCKS) & (b8.task == "binary")]
    r1_rows = pd.read_csv(f"{P1_OUTPUT}.csv")
    r1_rows = r1_rows[(r1_rows.split == "avg") & r1_rows.variant.isin(("raw_A", "platt", "raw_full"))]
    keys = r1_rows.drop_duplicates(["model", "dataset", "block", "variant"]).sample(n, random_state=seed)
    worst = 0.0
    for _, k in keys.iterrows():
        mine = r1_rows[(r1_rows.model == k.model) & (r1_rows.dataset == k.dataset) & (r1_rows.block == k.block) & (r1_rows.variant == k.variant)]
        theirs = b8[(b8.model == k.model) & (b8.dataset == k.dataset) & (b8.block == k.block) & (b8.variant == k.variant)]
        for m in ("brier", "ece", "log_loss_1e-3"):
            worst = max(worst, abs(float(mine[m].iloc[0]) - float(theirs[m].iloc[0])))
    print(f"G0 raw_A/platt/raw_full vs B8 csv, {n} cells: max|diff| {worst:.1e}", flush=True)
    assert worst < 1e-9, worst
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.clip(0.5 + 0.35 * (2 * y - 1) * rng.beta(2, 3, 400) + rng.normal(0, 0.1, 400), 1e-4, 1 - 1e-4)
    prob = np.column_stack([1 - s, s])
    mine = fit_lr("lr_prob_c1", prob, y)(prob)[:, 1]
    theirs = LogisticRegression(random_state=RANDOM_STATE).fit(s.reshape(-1, 1), y).predict_proba(s.reshape(-1, 1))[:, 1]
    w = newton_lr(s, y.astype(float))
    newton = 1 / (1 + np.exp(-(w[0] * s + w[1])))
    print(f"G0 lr_prob_c1 vs P1's code path {np.abs(mine - theirs).max():.1e}, vs Newton {np.abs(mine - newton).max():.1e}", flush=True)
    assert np.abs(mine - theirs).max() < 1e-12 and np.abs(mine - newton).max() < 1e-4


def gate_cells(pop):
    """One binary, one multiclass, one dataset with categorical columns (the smallest of each)."""
    sizes = pd.read_csv("results/datasets.csv").set_index("dataset")
    pop = pop.set_index("dataset")
    ok = pop[pop.covered_1 & pop.covered_2].index
    by = sizes.loc[ok].sort_values("n_rows")
    pick = [by[pop.loc[by.index, "task"] == "binary"].index[0], by[pop.loc[by.index, "task"] == "multiclass"].index[0]]
    return pick + [next(d for d in by.index if d not in pick and load_data_df(d)[2])]


def gate1(datasets):
    """G1: every default builder fits twice on three datasets, deterministically; print CatBoost's parameters."""
    for dataset in datasets:
        parts, n_classes, cat_cols = outer_parts(dataset)
        _, X_train, y_train, X_test, _ = parts[0]
        for model in MODELS:
            make = partial(build_default, model, n_classes, cat_cols, PARALLEL[model][1])
            a, b = (fit_job(make, X_train, y_train, [X_test])[0] for _ in range(2))
            diff = float(np.abs(a - b).max())
            print(f"G1 {model:14s} {dataset:40s} max|diff| {diff:.1e}", flush=True)
            assert diff < 1e-12, (model, dataset, diff)
            if model == "catboost":
                print("   catboost params:", json.dumps(make().fit(X_train, y_train)._model.get_all_params(), default=str), flush=True)


def gate2(datasets):
    """G2: this module's fit path with stored tuned parameters reproduces B8's raw_A scores and the stored full-fit preds."""
    for model in ("random_forest", "xgboost", "catboost"):
        stored, b8 = joblib.load(ckpt_path(model)), joblib.load(os.path.join(B8_DIR, f"{model}.joblib"))
        for dataset in datasets:
            parts, n_classes, cat_cols = outer_parts(dataset)
            threads = {"random_forest": 3, "xgboost": 1, "catboost": 3}[model]
            fold, X_train, y_train, X_test, y_test = parts[0]
            assert np.array_equal(stored[dataset]["labels"][0], y_test), (model, dataset)
            make = partial(build_tuned, model, stored[dataset]["best_params"][0], n_classes, cat_cols, threads)
            full = fit_job(make, X_train, y_train, [X_test])[0]
            a, c = split_indices(y_train, 1)[0]
            p_c, p_t = fit_job(make, X_train.iloc[a], y_train[a], [X_train.iloc[c], X_test])
            worst = max(float(np.abs(p_t - b8[dataset][(1, 0)]["test_scores"][0]).max()),
                        float(np.abs(p_c - b8[dataset][(1, 0)]["C_scores"][0]).max()))
            full_diff = float(np.abs(full - stored[dataset]["preds"][0]).max())
            print(f"G2 {model:14s} {dataset:40s} A-model max|diff| {worst:.1e}  full fit vs stored preds {full_diff:.1e}", flush=True)
            assert worst < 1e-6 and full_diff < 1e-6, (model, dataset, worst, full_diff)


def gate(pop):
    gate0()
    datasets = gate_cells(pop)
    print("gate datasets:", ", ".join(datasets), flush=True)
    gate1(datasets)
    gate2(datasets)


def projection(datasets):
    """Per-model projection of both blocks and the full fits over the 108, scaled by B8's stored catboost block time."""
    pop = population()
    b8 = joblib.load(os.path.join(B8_DIR, "catboost.joblib"))
    scale = (sum(e[(1, 0)]["time"] for d, e in b8.items() if d in set(pop.dataset) and (1, 0) in e)
             / sum(b8[d][(1, 0)]["time"] for d in datasets))
    total = 0.0
    for model in MODELS:
        done = joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
        cell = sum(done[d][(1, 0)]["time"] for d in datasets)
        full = sum(done[d]["full"]["time"] for d in datasets)
        hours = (2 * cell + full) * scale / 3600
        total += hours
        print(f"{model:14s} ten datasets: block {cell / 60:6.1f} min, full fits {full / 60:5.1f} min; projected on the 108: {hours:5.2f} h", flush=True)
    print(f"projected fits, all models: {total:.2f} h (gate {COST_GATE_HOURS} h)", flush=True)


def audit(n=20, seed=0):
    """G4: raw_A, raw_full and lr_prob_c1 of random R2 cells recomputed with independent numpy code."""
    long = pd.read_csv(f"{OUTPUT}.csv")
    long = long[(long.split == "avg") & (long.task == "binary")]
    keys = long[long.variant == "lr_prob_c1"].sample(n, random_state=seed)
    worst, worst_lr = 0.0, 0.0
    for _, k in keys.iterrows():
        model = k.model[: -len("_default")]
        e = joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))[k.dataset]
        y = np.concatenate(outer_labels(k.dataset))
        mine = long[(long.model == k.model) & (long.dataset == k.dataset) & (long.block == k.block)]
        scores = np.vstack(e["full"]["test_scores"]).astype(np.float64)  # the pipeline scores in float64
        row = mine[mine.variant == "raw_full"].iloc[0]
        worst = max(worst, abs(row.brier - own_brier(y, scores)), abs(row.ece - own_ece(y, scores)))
        briers = []
        for q in range(N_INNER_FOLDS):
            ent = e[(k.block, q)]
            p = []
            for f in range(N_OUTER_FOLDS):
                w = newton_lr(ent["C_scores"][f][:, 1].astype(float), ent["C_labels"][f].astype(float))
                p.append(_pair(1 / (1 + np.exp(-(w[0] * ent["test_scores"][f][:, 1].astype(float) + w[1])))))
            briers.append(own_brier(y, np.vstack(p)))
        worst_lr = max(worst_lr, abs(mine[mine.variant == "lr_prob_c1"].brier.iloc[0] - np.mean(briers)))
    print(f"G4 {n} cells: raw_full brier/ece max|diff| {worst:.1e}; lr_prob_c1 brier vs Newton {worst_lr:.1e} (lbfgs tol)", flush=True)
    assert worst < 1e-9 and worst_lr < 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--r1", action="store_true")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--task", choices=("binary", "multiclass", "all"), default="all")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()
    pop = population()
    if args.r1:
        r1()
    elif args.gate:
        gate(pop)
    elif args.time:
        ten = timing_datasets(pop)
        print("Timing datasets:", ", ".join(ten), flush=True)
        run(args.models or list(MODELS), ten, [1])
        projection(ten)
    elif args.run:
        names = args.datasets or list(pop.dataset[(pop.task == args.task) | (args.task == "all")])
        run(args.models or list(MODELS), names)
    elif args.report:
        report(pop, args.fresh)
    elif args.audit:
        audit()


if __name__ == "__main__":
    main()
