"""Calibration set size (mlp_calibration_plan.md, B5).

Each outer fold's calibrator is fitted on a stratified draw of n_cal rows from the other
three folds' predictions (proportional allocation, at least one row per class, the rest by
largest remainder; five draws, seeds 0 to 4) instead of all of them. "all" is one draw of
every row and must reproduce results/calibration_parametric.csv (B2).

Endpoints: calibrated minus raw pooled-fold ECE and Brier, averaged over the draws. Tables
and tests use the datasets with enough rows for every size; "all" is also shown on the 108.
Specified before the run in mlp_calibration_plan.md (not committed, R5 waived, so not
pre-registered): Platt against isotonic on the ECE difference, Holm over 5 sizes x 2 tasks.
The Brier contrast, temperature against isotonic and the crossing sizes are descriptive.

Writes results/calibration_set_size.csv and .txt.

Usage: uv run python -m scripts.calibration_set_size [--datasets D ...] [--report]
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from benchmark.calibration import (brier_score, expected_calibration_error, fit_beta, fit_isotonic,
                                   fit_platt, fit_temperature, fit_venn_abers)
from benchmark.checkpoints import ckpt_path
from benchmark.plots import MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION
from benchmark.stats import holm
from scripts.calibration_parametric import EXTRA

OUTPUT = "results/calibration_set_size"
MODELS = ("random_forest", "catboost", "catboost_logloss", "lgbm", "xgboost", "svc", "resnet", "tabpfn35")
FITS = {"isotonic": fit_isotonic, "venn_abers": fit_venn_abers, "platt": fit_platt,
        "temperature": fit_temperature, "beta": fit_beta}
SIZES = (50, 100, 200, 400)
DRAWS = range(5)
N_JOBS = 8
HEADER = '''Specified in mlp_calibration_plan.md before the run; that file is not committed (R5 waived), so nothing here is pre-registered.
Holm families are per experiment: this one has 10 tests; B2's has 12 and B4's 10. Platt is one-vs-rest Platt on smoothed targets.
Only datasets with enough rows for every size enter the tables and tests; they are the ones where raw ECE is lower (see below),
so calibration matters least there. The calibrators are cross-fitted on three folds, which B4 shows costs about 0.005 ECE.'''


def allocation(counts: np.ndarray, n: int) -> np.ndarray:
    """One row per class, the other n - K split by largest remainder in proportion to the rows
    each class has left, so no class is asked for more rows than it has."""
    quota = (n - len(counts)) * (counts - 1) / (counts.sum() - len(counts))
    alloc = np.floor(quota).astype(int)
    alloc[np.argsort(alloc - quota)[:n - len(counts) - alloc.sum()]] += 1
    alloc += 1
    assert alloc.sum() == n and (alloc <= counts).all(), (counts, n)
    return alloc


def draw(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    alloc = allocation(np.bincount(y), n)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == k), a, replace=False)
                                   for k, a in enumerate(alloc)]))


def rows_for(model, dataset, entry):
    label = EXTRA if model == "catboost_logloss" else MODEL_LABELS[model]
    preds, labels = entry["preds"], entry["labels"]
    y, raw = np.concatenate(labels), np.vstack(preds)
    base = dict(model=label, dataset=dataset, n_classes=raw.shape[1],
                raw_ece=expected_calibration_error(y, raw), raw_brier=brier_score(y, raw))
    pools = [(np.vstack(preds[:f] + preds[f + 1:]), np.concatenate(labels[:f] + labels[f + 1:]))
             for f in range(len(preds))]
    plans = [("all", 0, None)] + [(n, s, n) for n in SIZES if min(len(l) for _, l in pools) >= n for s in DRAWS]
    rows = []
    for size, seed, n in plans:
        picks = [slice(None) if n is None else draw(l, n, seed) for _, l in pools]
        for name, fit in FITS.items():
            prob = np.vstack([fit(p[i], l[i])(t) for (p, l), i, t in zip(pools, picks, preds)])
            rows.append(base | dict(size=str(size), draw=seed, variant=name,
                                    ece=expected_calibration_error(y, prob), brier=brier_score(y, prob)))
    return rows


def report(long: pd.DataFrame) -> str:
    b2 = pd.read_csv("results/calibration_parametric.csv")
    every = long[long["size"] == "all"].merge(b2, on=["model", "dataset", "variant"], suffixes=("", "_b2"))
    diff = {m: (every[m] - every[f"{m}_b2"]).abs().max() for m in ("ece", "brier")}
    assert len(every) == (long["size"] == "all").sum() and max(diff.values()) < 1e-12, diff
    out = [HEADER, f"'all' against results/calibration_parametric.csv: {len(every)} rows, max |diff| "
           + ", ".join(f"{m} {v:.1e}" for m, v in diff.items())]

    long = long.assign(d_ece=long.ece - long.raw_ece, d_brier=long.brier - long.raw_brier,
                       task=np.where(long.n_classes == 2, "binary", "multiclass"))
    # Mean over draws, then over models: one value per dataset, size and calibrator.
    per = (long.groupby(["size", "variant", "dataset", "model", "task"])[["d_ece", "d_brier", "ece", "raw_ece"]]
           .mean().groupby(["size", "variant", "dataset", "task"]).mean())
    sizes = [str(s) for s in SIZES] + ["all"]
    n_sizes = long.groupby("dataset")["size"].nunique()
    full = n_sizes[n_sizes == len(sizes)].index
    tasks = long.drop_duplicates("dataset").set_index("dataset").task
    out.append("Datasets per size: " + ", ".join(
        f"{s} {long[long['size'] == s].dataset.nunique()}" for s in sizes)
        + f"; with every size {len(full)} ({(tasks[full] == 'binary').sum()} binary, "
          f"{(tasks[full] == 'multiclass').sum()} multiclass)")

    for endpoint in ("d_ece", "d_brier"):
        out.append(f"\nMedian over the {len(full)} datasets of the model-averaged calibrated minus raw "
                   f"{endpoint[2:].upper()}:")
        t = per.loc[per.index.get_level_values("dataset").isin(full), endpoint]
        t = t.groupby(["task", "variant", "size"]).median().unstack("size")[sizes]
        out.append(t.round(4).to_string())
        out.append(f"'all' on the 108: " + ", ".join(
            f"{task} {v} {g.median():+.4f}" for (task, v), g in
            per.loc["all", endpoint].groupby(["task", "variant"])))

    summed = per.loc[per.index.get_level_values("dataset").isin(full)].groupby(["variant", "size"])
    ratio = (summed.ece.sum() / summed.raw_ece.sum()).unstack("size")[sizes]
    out.append(f"\nSummed calibrated ECE over summed raw ECE (descriptive):\n{ratio.round(3).to_string()}")

    population = long.drop_duplicates(["dataset", "model"]).groupby("dataset").raw_ece.mean()
    out.append(f"\nMean raw ECE: {population[full].mean():.3f} on the {len(full)} datasets with every size, "
               f"{population.drop(full).mean():.3f} on the {len(population) - len(full)} without.")
    out.append("Smallest size at which the median calibrated-minus-raw ECE is below zero (none: the calibrator hurts at every size):")
    for task in ("binary", "multiclass"):
        for v in FITS:
            med = per.loc[per.index.get_level_values("dataset").isin(full), "d_ece"].xs(v, level="variant") \
                .xs(task, level="task").groupby("size").median().reindex(sizes)
            below = [s_ for s_ in sizes if med[s_] < 0]
            out.append(f"  {task:10s} {v:12s} " + (below[0] if below else "none"))

    def contrast(a, b, endpoint, adjust):
        pvalues, rows = {}, []
        for task in ("binary", "multiclass"):
            for s_ in sizes:
                d = per.loc[(s_, a), endpoint] - per.loc[(s_, b), endpoint]
                d = d[d.index.get_level_values("dataset").isin(full) & (d.index.get_level_values("task") == task)]
                pvalues[(task, s_)] = wilcoxon(d).pvalue
                rows.append((task, s_, d.mean(), d.median(), (d < 0).sum(), len(d)))
        adjusted = holm(pvalues) if adjust else None
        return [f"  {task:10s} {s_:>4s}  mean {mean:+.4f}  median {med:+.4f}  {a} ahead on {ahead} of {n}  "
                f"raw p {pvalues[(task, s_)]:.2g}" + (f"  Holm p {adjusted[(task, s_)]:.2g}" if adjust else "")
                for task, s_, mean, med, ahead, n in rows]

    out.append("\nPlatt minus isotonic, ECE difference (negative: Platt ahead), Holm family of 10:")
    out += contrast("platt", "isotonic", "d_ece", True)
    out.append("Descriptive, raw p: Platt minus isotonic, Brier difference (negative: Platt ahead):")
    out += contrast("platt", "isotonic", "d_brier", False)
    out.append("Descriptive, raw p: temperature minus isotonic, ECE difference (negative: temperature ahead):")
    out += contrast("temperature", "isotonic", "d_ece", False)
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        population = args.datasets or sorted(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
        start = time.perf_counter()
        jobs = [(m, d, e[d]) for m in MODELS for e in [joblib.load(ckpt_path(m))] for d in population]
        rows = Parallel(n_jobs=N_JOBS)(delayed(rows_for)(m, d, e) for m, d, e in jobs)
        long = pd.DataFrame([r for rs in rows for r in rs])
        print(f"{len(jobs)} model-dataset pairs in {time.perf_counter() - start:.0f}s", flush=True)
        if args.datasets:
            raise SystemExit(0)
        long.to_csv(f"{OUTPUT}.csv", index=False)
    text = report(pd.read_csv(f"{OUTPUT}.csv", dtype={"size": str}))
    with open(f"{OUTPUT}.txt", "w") as f:
        f.write(text + "\n")
    print(text)
