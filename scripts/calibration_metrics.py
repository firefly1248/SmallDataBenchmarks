"""Metric sensitivity of the calibration claims (mlp_calibration_plan.md, B6).

The six variants of scripts/calibration_parametric.py (raw and five cross-fitted
calibrators) for its sources on the 108 calibration datasets, scored with top-label
ECE, Brier, classwise ECE, log loss floored at 1e-6 and at 1e-3 (the floor sets how much
isotonic's zero class scores cost) and top-label smooth ECE. Top-label ECE and
Brier must equal results/calibration_parametric.csv: the same probabilities.

Then four published claims are re-checked under each metric:

1. Isotonic cuts CatBoost's ECE (0.0685 to 0.0480).
2. Venn-ABERS beats isotonic on Brier on binary data and loses on multiclass data.
3. The best repaired classical model (isotonic or Venn-ABERS) stays behind raw TabFM.
4. CatBoost tuned on log loss beats every post-hoc repair of the PR AUC-tuned CatBoost.

Descriptive: means over datasets, no tests; a gap within 0.002 is level, as in B4.

Writes results/calibration_metrics.csv and results/calibration_metrics.txt.

Usage: uv run python -m scripts.calibration_metrics [--report]
       (--report reads the csv instead of recomputing it)
"""
import argparse
import warnings
from functools import partial

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from benchmark.calibration import (brier_score, classwise_ece, expected_calibration_error,
                                   log_loss_floored, smooth_ece)
from benchmark.plots import AUTOML_LABELS, FOUNDATION_MODELS, MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION
from scripts.calibration_parametric import EXTRA, N_JOBS, calibrated_variants, sources

OUTPUT = "results/calibration_metrics"
METRICS = {"ece": expected_calibration_error, "brier": brier_score,
           "classwise_ece": classwise_ece, "log_loss": log_loss_floored,
           "log_loss_1e-3": partial(log_loss_floored, floor=1e-3), "smooth_ece": smooth_ece}
LEVEL = 0.002  # as in B4: a gap within it is level
HEADER = '''Specified in mlp_calibration_plan.md before the run; that file is not committed (R5 waived). The 1e-3 floor pass was added after
the first pass and is exploratory. Calibrators are cross-fitted on three folds (B2's); calibrators fitted on a model's own
scores (B4) shrink the gaps behind claims 3 and 4, which B4's report re-checks. Verdicts: "holds" when the claimed side is ahead by
more than 0.002 in the metric's own units, "reversed" when behind by more, "level" within; means over the 108 datasets, no tests.
Claims under each metric:'''
REPAIRS = ("isotonic", "venn_abers")
CALIBRATORS = ("isotonic", "venn_abers", "platt", "temperature", "beta")


def rows_for(label, path, population):
    warnings.filterwarnings("ignore", message="The y_prob values do not sum to one")
    rows = []
    for dataset, entry in joblib.load(path).items():
        if dataset not in population:
            continue
        folds = list(zip(entry["preds"], entry["labels"]))
        y = np.concatenate(entry["labels"])
        for variant, probs in calibrated_variants(folds)[0].items():
            prob = np.vstack(probs)
            rows.append(dict(model=label, dataset=dataset, variant=variant, n_classes=prob.shape[1])
                        | {m: f(y, prob) for m, f in METRICS.items()})
    return rows


def report(long: pd.DataFrame) -> str:
    b2 = pd.read_csv("results/calibration_parametric.csv")
    merged = long.merge(b2, on=["model", "dataset", "variant"], suffixes=("", "_b2"))
    diff = {m: (merged[m] - merged[f"{m}_b2"]).abs().max() for m in ("ece", "brier")}
    assert len(merged) == len(long) == len(b2) and max(diff.values()) < 1e-12, diff
    out = [f"Against results/calibration_parametric.csv: {len(merged)} rows, max |diff| "
           + ", ".join(f"{m} {v:.1e}" for m, v in diff.items())]

    mean = long.groupby(["model", "variant"])[list(METRICS)].mean()
    binary = long[long.n_classes == 2].groupby(["model", "variant"])[list(METRICS)].mean()
    multi = long[long.n_classes > 2].groupby(["model", "variant"])[list(METRICS)].mean()
    catboost, tabfm = MODEL_LABELS["catboost"], MODEL_LABELS["tabfm"]
    family = [m for m in long.model.unique() if m != EXTRA]
    classical = [m for m in family if m not in FOUNDATION_MODELS and m not in AUTOML_LABELS.values()]

    def verdict(gain: float) -> str:
        """The published direction holds when the claimed side is ahead by more than LEVEL."""
        return "holds" if gain > LEVEL else "reversed" if gain < -LEVEL else "level"

    rows = []
    for metric in METRICS:
        raw, iso = mean.loc[(catboost, "raw"), metric], mean.loc[(catboost, "isotonic"), metric]
        rows.append(("1 isotonic cuts CatBoost", metric, f"raw {raw:.4f} -> isotonic {iso:.4f} "
                     f"({iso - raw:+.4f})", verdict(raw - iso)))

        va_b = binary.xs("venn_abers", level="variant")[metric].loc[family].mean()
        iso_b = binary.xs("isotonic", level="variant")[metric].loc[family].mean()
        va_m = multi.xs("venn_abers", level="variant")[metric].loc[family].mean()
        iso_m = multi.xs("isotonic", level="variant")[metric].loc[family].mean()
        rows.append(("2 Venn-ABERS vs isotonic", metric,
                     f"binary {va_b:.4f} vs {iso_b:.4f} ({va_b - iso_b:+.4f}), "
                     f"multiclass {va_m:.4f} vs {iso_m:.4f} ({va_m - iso_m:+.4f})",
                     f"binary {verdict(iso_b - va_b)}, multiclass {verdict(va_m - iso_m)}"))

        tabfm_raw = mean.loc[(tabfm, "raw"), metric]
        repaired = mean.loc[(classical, list(REPAIRS)), metric]
        best = repaired.idxmin()
        any_cal = mean.loc[(classical, list(CALIBRATORS)), metric]
        rows.append(("3 best repaired classical stays behind raw TabFM", metric,
                     f"TabFM {tabfm_raw:.4f}, isotonic or Venn-ABERS: {best[0]} {best[1]} {repaired.min():.4f} "
                     f"({repaired.min() - tabfm_raw:+.4f}); any of five: {' '.join(any_cal.idxmin())} "
                     f"{any_cal.min():.4f} ({any_cal.min() - tabfm_raw:+.4f})",
                     f"two repairs {verdict(repaired.min() - tabfm_raw)}, any of five {verdict(any_cal.min() - tabfm_raw)}"))

        repairs = mean.loc[[(catboost, c) for c in CALIBRATORS], metric]
        ll_raw = mean.loc[(EXTRA, "raw"), metric]
        rows.append(("4 log-loss CatBoost beats every repair", metric,
                     f"log-loss raw {ll_raw:.4f}, best repair {repairs.idxmin()[1]} {repairs.min():.4f} "
                     f"({ll_raw - repairs.min():+.4f})", verdict(repairs.min() - ll_raw)))

    claims = pd.DataFrame(rows, columns=["claim", "metric", "numbers", "verdict"])
    out.append(HEADER.replace("Claims under", f"Claim 2 over the {len(family)} models of the family.\nClaims under"))
    for claim, g in claims.groupby("claim", sort=True):
        out.append(f"\n{claim}")
        out += [f"  {r.metric:14s} {r.verdict:44s} {r.numbers}" for _, r in g.iterrows()]

    for metric in METRICS:
        table = mean[metric].unstack("variant")[["raw", *CALIBRATORS]]
        order = list(table.drop(EXTRA).sort_values("raw").index) + [EXTRA]
        out.append(f"\nMean {metric} per model:\n{table.loc[order].round(4).to_string()}")
    return "\n".join(out)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--report", action="store_true")
    if not args.parse_args().report:
        population = set(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
        rows = Parallel(n_jobs=N_JOBS)(delayed(rows_for)(label, path, population) for label, path in sources)
        pd.DataFrame([r for rs in rows for r in rs]).to_csv(f"{OUTPUT}.csv", index=False)
    text = report(pd.read_csv(f"{OUTPUT}.csv"))
    with open(f"{OUTPUT}.txt", "w") as f:
        f.write(text + "\n")
    print(text)
