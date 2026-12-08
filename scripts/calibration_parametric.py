"""Parametric calibrators against isotonic and Venn-ABERS, and the tie-break control
(mlp_calibration_plan.md, B2 and B3).

Writes ``results/calibration_parametric.csv``: the long format of
``results/calibration_repairs.csv`` with variants raw, isotonic, venn_abers, platt,
temperature and beta, plus ``prauc_tiebreak`` (PR AUC when ties in a calibrated class
score are broken by the raw class score), ``t_low`` and ``t_high`` (outer folds whose fitted
temperature ended on the lower or upper bound of log T in [-3, 3]) and ``flat_fits`` and
``fits`` (Platt and beta: class fits with a slope at its lower bound 0, and all class fits).
Then ``results/calibration_parametric.txt``. Specified in mlp_calibration_plan.md before the
run; that file is not committed (R5 waived), so nothing here is pre-registered.

Population: ``results/calibration_datasets.csv``, read, not rebuilt. Sources: the 20
models of the calibration family plus ``catboost_logloss`` as an extra source, which is
left out of every family test and of the Findings table.

Holm family of 12, named here: each of platt, temperature and beta against isotonic, on
ECE and on Brier, binary and multiclass apart; a two-sided Wilcoxon over datasets of the
model-averaged difference. Comparisons with Venn-ABERS are descriptive (raw p).

Usage: uv run python -m scripts.calibration_parametric [--report]
       (--report reads the csv instead of recomputing it)
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from benchmark.calibration import (_cross_fitted, beta_calibrate, brier_score,
                                   expected_calibration_error, fit_beta, fit_platt,
                                   fit_temperature, isotonic_calibrate, slopes_on_bound,
                                   venn_abers_calibrate)
from benchmark.checkpoints import ckpt_path
from benchmark.metrics import pr_auc_score
from benchmark.plots import AUTOML_LABELS, FOUNDATION_MODELS, MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION, CALIBRATION_REPAIRS, automl_path
from benchmark.stats import holm

OUTPUT = "results/calibration_parametric"
EXTRA = "CatBoost log loss (Optuna)"
NEW = ("platt", "temperature", "beta")
CALIBRATED = ("isotonic", "venn_abers") + NEW
N_JOBS = 8
TABFM_RAW_ECE = 0.0367

sources = [(label, ckpt_path(k)) for k, label in MODEL_LABELS.items()]
sources += [(label, automl_path(fw, checkpoint=True)) for fw, label in AUTOML_LABELS.items()]
sources += [(EXTRA, ckpt_path("catboost_logloss"))]


def tiebreak_ranks(calibrated: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Per column, the dense rank of (calibrated rounded to 12 decimals, raw).

    The rounding merges Venn-ABERS plateaus, whose points differ by 1 ULP because each
    test point refits the isotonic fit.
    """
    calibrated = np.round(calibrated, 12)
    ranks = np.empty(calibrated.shape)
    for k in range(calibrated.shape[1]):
        order = np.lexsort((raw[:, k], calibrated[:, k]))
        a, b = calibrated[order, k], raw[order, k]
        ranks[order, k] = np.cumsum(np.r_[True, (np.diff(a) != 0) | (np.diff(b) != 0)])
    return ranks


def calibrated_variants(folds) -> tuple[dict[str, list[np.ndarray]], dict]:
    """Raw and the five cross-fitted calibrators, per outer fold; and the fitted log T of
    each outer fold and, for Platt and beta, the (flat, total) class fits of each."""
    log_t, slopes = [], {"platt": [], "beta": []}

    def fit_t(prob, labels):
        apply = fit_temperature(prob, labels)
        log_t.append(apply.log_temperature)
        return apply

    def tracked(name, fit):
        def fit_and_count(prob, labels):
            apply = fit(prob, labels)
            slopes[name].append(slopes_on_bound(apply))
            return apply
        return fit_and_count

    variants = {"raw": [p for p, _ in folds], "isotonic": isotonic_calibrate(folds),
                "venn_abers": venn_abers_calibrate(folds),
                "platt": _cross_fitted(folds, tracked("platt", fit_platt)),
                "temperature": _cross_fitted(folds, fit_t),
                "beta": _cross_fitted(folds, tracked("beta", fit_beta))}
    return variants, {"log_t": log_t, "slopes": slopes}


def rows_for(label, path, population):
    # AutoML stores float32 probabilities whose rows sum to one only within 6e-7.
    warnings.filterwarnings("ignore", message="The y_prob values do not sum to one")
    rows = []
    for dataset, entry in joblib.load(path).items():
        if dataset not in population:
            continue
        folds = list(zip(entry["preds"], entry["labels"]))
        y = np.concatenate(entry["labels"])
        variants, diag = calibrated_variants(folds)
        log_t = np.array(diag["log_t"])
        for variant, probs in variants.items():
            prob = np.vstack(probs)
            # PR AUC is the mean over folds, as everywhere else; Brier and ECE pool the folds.
            rows.append(dict(
                model=label, dataset=dataset, variant=variant, n_classes=prob.shape[1],
                prauc=np.mean([pr_auc_score(yf, pf) for pf, (_, yf) in zip(probs, folds)]),
                brier=brier_score(y, prob), ece=expected_calibration_error(y, prob),
                prauc_tiebreak=np.nan if variant == "raw" else np.mean(
                    [pr_auc_score(yf, tiebreak_ranks(pf, raw))
                     for pf, (raw, yf) in zip(probs, folds)]),
                t_low=int(np.sum(log_t < -3 + 1e-3)) if variant == "temperature" else np.nan,
                t_high=int(np.sum(log_t > 3 - 1e-3)) if variant == "temperature" else np.nan,
                flat_fits=sum(f for f, _ in diag["slopes"][variant]) if variant in diag["slopes"] else np.nan,
                fits=sum(n for _, n in diag["slopes"][variant]) if variant in diag["slopes"] else np.nan))
    return rows


def check_against_published(long: pd.DataFrame) -> list[str]:
    published = pd.read_csv(CALIBRATION_REPAIRS)
    merged = long.merge(published, on=["model", "dataset", "variant"], suffixes=("", "_pub"))
    lines = ["Against results/calibration_repairs.csv (max absolute difference):"]
    for variant in ("raw", "isotonic", "venn_abers"):
        m = merged[merged.variant == variant]
        diff = {metric: (m[metric] - m[f"{metric}_pub"]).abs().max() for metric in ("prauc", "brier", "ece")}
        lines.append(f"  {variant:10s} rows {len(m)}  " + "  ".join(f"{k} {v:.2e}" for k, v in diff.items()))
        limit = 1e-9 if variant == "raw" else 1e-3
        assert max(diff.values()) < limit, f"{variant} differs from the published table by more than {limit}"
    return lines


HEADER = '''Specified in mlp_calibration_plan.md before the run; that file is not committed (R5 waived), so nothing here is pre-registered.
Holm family of 12, per experiment (B4's has 10, B5's 10). Calibrators are cross-fitted on three folds. Means beside medians where they differ.
Platt and beta read the positive column on binary data; isotonic, Venn-ABERS and temperature read both columns, so float32 rows that
do not sum to one can break ties differently from the positive column (see the tie-break control).
'''


def report(long: pd.DataFrame) -> str:
    out = [HEADER] + check_against_published(long)
    family = long[long.model != EXTRA]
    classical = family[~family.model.isin(FOUNDATION_MODELS) & ~family.model.isin(AUTOML_LABELS.values())]
    out.append(f"\nFamily: {family.model.nunique()} models, {family.dataset.nunique()} datasets "
               f"({family[family.n_classes == 2].dataset.nunique()} binary)")

    for metric in ("ece", "prauc", "brier"):
        table = long.pivot_table(index="model", columns="variant", values=metric)[["raw", *CALIBRATED]]
        out.append(f"\nMean {metric} per model over the datasets (the extra source last):")
        order = list(table.drop(EXTRA).sort_values("raw").index) + [EXTRA]
        out.append(table.loc[order].round(4).to_string())

    out.append(f"\nBest repaired classical model's ECE against raw TabFM ({TABFM_RAW_ECE}):")
    tabfm = family[(family.model == MODEL_LABELS["tabfm"]) & (family.variant == "raw")].ece.mean()
    out.append(f"  raw TabFM recomputed: {tabfm:.4f}")
    for variant in CALIBRATED:
        best = classical[classical.variant == variant].groupby("model").ece.mean()
        out.append(f"  {variant:11s} {best.idxmin():35s} {best.min():.4f}")

    w = family.pivot_table(index=["model", "dataset", "n_classes"], columns="variant",
                           values=["prauc", "brier", "ece", "prauc_tiebreak"]).reset_index()
    binary = w.n_classes == 2
    out.append("\nPR AUC change from raw, mean over (model, dataset):")
    for variant in CALIBRATED:
        d = w[("prauc", variant)] - w[("prauc", "raw")]
        out.append(f"  {variant:11s} binary {d[binary].mean():+.4f}  multiclass {d[~binary].mean():+.4f}")
    out.append("Binary PR AUC of Platt, temperature and beta against raw (pairs with |change| > 1e-9, max |change|); "
               "temperature reads both columns, Platt and beta one:")
    for variant in NEW:
        d = (w[("prauc", variant)] - w[("prauc", "raw")])[binary].abs()
        out.append(f"  {variant:11s} {(d > 1e-9).sum()} of {binary.sum()} pairs, on "
                   f"{w[binary][d > 1e-9].dataset.nunique()} datasets, max {d.max():.2e}")

    out.append("\nHolm family of 12: calibrator minus isotonic, mean over datasets of the "
               "model-averaged difference (negative = calibrator better):")
    tests, pvalues = [], {}
    for variant in NEW:
        for metric in ("ece", "brier"):
            for task, mask in (("binary", binary), ("multiclass", ~binary)):
                per_ds = (w[mask][(metric, variant)] - w[mask][(metric, "isotonic")]).groupby(w[mask].dataset).mean()
                key = (variant, metric, task)
                pvalues[key] = wilcoxon(per_ds).pvalue
                tests.append((key, per_ds.mean(), per_ds.median(), (per_ds < 0).sum(), len(per_ds)))
    adjusted = holm(pvalues)
    for key, mean, median, ahead, n in tests:
        out.append(f"  {' '.join(key):28s} {mean:+.4f}  median {median:+.4f}  calibrator ahead on {ahead}/{n}  "
                   f"raw p {pvalues[key]:.2g}  Holm p {adjusted[key]:.2g}")
    out.append("Descriptive, against Venn-ABERS (raw p):")
    for variant in NEW:
        for metric in ("ece", "brier"):
            for task, mask in (("binary", binary), ("multiclass", ~binary)):
                per_ds = (w[mask][(metric, variant)] - w[mask][(metric, "venn_abers")]).groupby(w[mask].dataset).mean()
                out.append(f"  {variant} {metric} {task:10s} {per_ds.mean():+.4f}  p {wilcoxon(per_ds).pvalue:.2g}")

    t = long[(long.variant == "temperature") & (long.model != EXTRA)]
    out.append(f"\nTemperature search on a bound, family models: {int(t.t_low.sum())} lower and {int(t.t_high.sum())} upper "
               f"of {4 * len(t)} outer folds, on {t[(t.t_low + t.t_high) > 0].dataset.nunique()} datasets; by model:")
    by_model = t.groupby("model")[["t_low", "t_high"]].sum()
    out.append(by_model[by_model.sum(axis=1) > 0].astype(int).to_string())
    flat = long[long.variant.isin(("platt", "beta")) & (long.model != EXTRA)]
    out.append("Platt and beta class fits with a slope at its lower bound 0 (the map is flat in that class score): "
               + ", ".join(f"{v} {int(g.flat_fits.sum())} of {int(g.fits.sum())}" for v, g in flat.groupby("variant")))

    out.append("\nTie-break control (B3). Binary, max |tie-break minus raw| and pairs above 1e-6:")
    for variant in CALIBRATED:
        d = (w[("prauc_tiebreak", variant)] - w[("prauc", "raw")])[binary].abs()
        above = w[binary][d > 1e-6]
        out.append(f"  {variant:11s} max {d.max():.2e}  above 1e-6: {len(above)}"
                   + (f" ({', '.join(above.model + ' / ' + above.dataset)})" if len(above) else ""))
    out.append("The binary differences come from float32 rows with a saturated positive column and a column 0 that still "
               "separates them: the maps that read both columns order those ties by column 0.")
    out.append("Multiclass, share of the PR AUC loss that the tie-break recovers, "
               "sum(tie-break - calibrated) / sum(raw - calibrated) over datasets with a loss "
               "(isotonic and Venn-ABERS only: the losses of the others are about 1e-4, so their shares are ratios of noise):")
    shares = {}
    m = w[~binary]
    for variant in ("isotonic", "venn_abers"):
        d = pd.DataFrame({"model": m.model,
                          "loss": m[("prauc", "raw")] - m[("prauc", variant)],
                          "gain": m[("prauc_tiebreak", variant)] - m[("prauc", variant)]})
        lost = d[d.loss > 0].groupby("model")
        shares[(variant, "share")] = lost.gain.sum() / lost.loss.sum()
        shares[(variant, "no loss")] = (d.loss <= 0).groupby(d.model).sum()
    out.append(pd.DataFrame(shares).round(3).to_string())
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
