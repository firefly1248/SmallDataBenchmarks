"""Bias of the calibration estimators with a known truth (calibration_strict_split_plan.md, S2).

Truth g(s): a beta calibration of the labels on all stored raw class scores of a binary dataset
(model ``catboost``). Per dataset, calibration set size n_c and draw: four folds, each with n_c
calibration rows and a test fold of the dataset's real fold size, resampled from the empirical
scores with labels ~ Bernoulli(g(score)); isotonic, Platt, temperature and beta are fitted on each
fold's calibration rows and applied to its test fold; the four test folds are pooled.

True error of a fitted map: on a fixed sample of 100,000 scores from the same empirical
distribution, with expected labels g(s) in place of draws, the gap |mean g - mean mapped score|
per distinct mapped value (isotonic) or per 200 equal-mass bins (continuous maps and ``raw``),
weighted by bin size; for the positive-class score and for the top-label confidence. The four
folds' maps are averaged weighted by test size. Brier: the true Brier of the mapped score minus
that of g. Estimators: top-label ECE, positive-class ECE (``classwise_ece`` of the two columns
[1 - p, p]; on binary data both columns carry the same gap), smooth ECE, Brier minus its oracle.

Writes results/calibration_noise_floor.txt.

Usage: uv run python -m scripts.calibration_noise_floor [--report]
"""
import torch  # noqa: F401 - first, as in every script here

import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmark.calibration import (brier_score, classwise_ece, expected_calibration_error, fit_beta, fit_isotonic,
                                   fit_platt, fit_temperature, smooth_ece)
from benchmark.checkpoints import ckpt_path
from scripts.calibration_strict_split import population

OUTPUT = "results/calibration_noise_floor"
SIZES = (50, 100, 200, 400)
N_DRAWS = 200
N_DATASETS = 20
N_FRESH = 100_000
TRUE_BINS = 200
SEED = 20261209
FITS = {"isotonic": fit_isotonic, "platt": fit_platt, "temperature": fit_temperature, "beta": fit_beta}
N_JOBS = 8


def two_columns(p: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - p, p])


def binned_gap(mapped: np.ndarray, truth: np.ndarray, distinct: bool) -> float:
    """Weighted mean of |mean truth - mean mapped| per distinct mapped value, or per equal-mass bin."""
    if distinct:
        _, group = np.unique(np.round(mapped, 12), return_inverse=True)
        groups = [np.flatnonzero(group == k) for k in range(group.max() + 1)]
    else:
        groups = np.array_split(np.argsort(mapped, kind="stable"), TRUE_BINS)
    return float(sum(len(g) * abs(truth[g].mean() - mapped[g].mean()) for g in groups) / len(mapped))


def true_errors(apply, fresh: np.ndarray, g_fresh: np.ndarray, distinct: bool) -> dict:
    """Positive-class and top-label error of a map, and its Brier minus the oracle's, on the fresh sample."""
    mapped = apply(two_columns(fresh))[:, 1] if apply is not None else fresh
    conf = np.maximum(mapped, 1 - mapped)
    top_truth = np.where(mapped >= 0.5, g_fresh, 1 - g_fresh)
    return {"true_pos": binned_gap(mapped, g_fresh, distinct), "true_top": binned_gap(conf, top_truth, distinct),
            "true_brier": float(2 * np.mean(g_fresh * (1 - mapped) ** 2 + (1 - g_fresh) * mapped ** 2
                                            - g_fresh * (1 - g_fresh)))}


def estimators(y: np.ndarray, p: np.ndarray, g_obs: np.ndarray) -> dict:
    prob = two_columns(p)
    return {"top_ece": expected_calibration_error(y, prob), "pos_ece": pos_ece(y, p),
            "smooth": smooth_ece(y, prob), "brier": brier_score(y, prob)
            - float(2 * np.mean(g_obs * (1 - g_obs)))}


def pos_ece(y: np.ndarray, p: np.ndarray) -> float:
    """Positive-class ECE: ``classwise_ece`` of [1 - p, p], whose two columns carry the same gap."""
    return classwise_ece(y, two_columns(p))


def simulate(dataset: str, entry: dict, seed: int, n_draws: int = N_DRAWS) -> list[dict]:
    rng = np.random.default_rng(seed)
    scores = np.concatenate([p[:, 1] for p in entry["preds"]])
    labels = np.concatenate(entry["labels"])
    sizes = [len(l) for l in entry["labels"]]
    truth = fit_beta(two_columns(scores), labels)
    g = lambda s: truth(two_columns(s))[:, 1]  # noqa: E731
    fresh = rng.choice(scores, N_FRESH)
    g_fresh = g(fresh)
    rows = []
    for n_c in SIZES:
        for draw in range(n_draws):
            per = {name: {"y": [], "p": [], "g": [], "true": []} for name in ("raw",) + tuple(FITS)}
            for test_size in sizes:
                cal = rng.choice(len(scores), n_c)
                cal_y = (rng.random(n_c) < g(scores[cal])).astype(int)
                test_s = rng.choice(scores, test_size)
                test_g = g(test_s)
                test_y = (rng.random(test_size) < test_g).astype(int)
                maps = {"raw": None} | {name: fit(two_columns(scores[cal]), cal_y) for name, fit in FITS.items()}
                for name, m in maps.items():
                    out = test_s if m is None else m(two_columns(test_s))[:, 1]
                    per[name]["y"].append(test_y), per[name]["p"].append(out), per[name]["g"].append(test_g)
                    per[name]["true"].append((test_size, true_errors(m, fresh, g_fresh, name == "isotonic")))
            for name, d in per.items():
                est = estimators(np.concatenate(d["y"]), np.concatenate(d["p"]), np.concatenate(d["g"]))
                total = sum(w for w, _ in d["true"])
                true = {k: sum(w * t[k] for w, t in d["true"]) / total for k in d["true"][0][1]}
                rows.append(dict(dataset=dataset, n_c=n_c, draw=draw, variant=name, **est, **true))
    return rows


def report(long: pd.DataFrame) -> str:
    out = [__doc__.split("Writes")[0].strip(), ""]
    pairs = {"top_ece": "true_top", "pos_ece": "true_pos", "smooth": "true_top", "brier": "true_brier"}
    wide = long.pivot_table(index=["dataset", "n_c", "draw"], columns="variant")
    for est, truth in pairs.items():
        out.append(f"\n{est}: estimator minus truth, mean and SD over datasets x draws, by n_c")
        for n_c in SIZES:
            w = wide.xs(n_c, level="n_c")
            cells = []
            for v in ("raw",) + tuple(FITS):
                bias = w[(est, v)] - w[(truth, v)]
                cells.append(f"{v} {bias.mean():+.4f} (sd {bias.std():.4f})")
            out.append(f"  n_c {n_c:3d}  " + "  ".join(cells))
    out.append("\nContrasts, estimator minus truth of (calibrator minus raw) and (platt minus isotonic):")
    for est, truth in pairs.items():
        for n_c in SIZES:
            w = wide.xs(n_c, level="n_c")
            cells = []
            for a, b in [(v, "raw") for v in FITS] + [("platt", "isotonic")]:
                bias = (w[(est, a)] - w[(est, b)]) - (w[(truth, a)] - w[(truth, b)])
                cells.append(f"{a}-{b} {bias.mean():+.4f} (sd {bias.std():.4f})")
            out.append(f"  {est:8s} n_c {n_c:3d}  " + "  ".join(cells))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--draws", type=int, default=N_DRAWS)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    path = f"{OUTPUT}.csv"
    if not args.report:
        pop = population()
        binary = sorted(pop.dataset[(pop.task == "binary") & (pop.c_min >= 50)])
        chosen = list(np.random.default_rng(SEED).choice(binary, N_DATASETS, replace=False))
        stored = joblib.load(ckpt_path("catboost"))
        rows = Parallel(n_jobs=N_JOBS)(delayed(simulate)(d, stored[d], SEED + i, args.draws)
                                       for i, d in enumerate(chosen))
        pd.DataFrame([r for rs in rows for r in rs]).to_csv(path, index=False)
    text = report(pd.read_csv(path))
    open(f"{OUTPUT}.txt", "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
