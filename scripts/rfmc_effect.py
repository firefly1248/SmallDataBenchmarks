"""random-forest-mc against Random Forest and ExtraTrees (rfmc_plan.md, Analysis).

PR AUC over the 131 non-duplicate datasets: Holm family of two, ``rfmc`` against
``random_forest`` and against ``extra_trees``, with a paired bootstrap CI. Calibration on
the 108: Brier against ``random_forest`` is the one primary test; ECE and the confidence
gap are secondary, raw p. The isotonic and Venn-ABERS repairs of ``rfmc`` are computed here
and written to this script's own csv, so the published repair table is untouched.
Everything after that is descriptive.

Writes results/rfmc_effect.csv (per-dataset rows) and results/rfmc_effect.txt.

Usage: uv run python -m scripts.rfmc_effect
"""
import joblib
import numpy as np
import pandas as pd

from benchmark.calibration import (brier_score, expected_calibration_error,
                                   isotonic_calibrate, venn_abers_calibrate)
from benchmark.checkpoints import ckpt_path
from benchmark.results import CALIBRATION_POPULATION, CALIBRATION_REPAIRS, compare

OUTPUT = "results/rfmc_effect"
KEYS = ("rfmc", "random_forest", "extra_trees")
N_BOOT = 10_000
# The power guard froze the run for 482 s (~/.sdb-runs/power_guard.log, 16:35-16:43),
# inside one dataset's stored time.
GUARD_PAUSE_H = 482 / 3600
# The smallest class in an inner training fold has 10 rows or fewer: no tree selection.
NO_SELECTION = ["kr-vs-k", "plant-species-leaves-margin", "plant-species-leaves-shape",
                "robot-failure-lp1", "movement-libras-10"]

ckpt = {k: joblib.load(ckpt_path(k)) for k in KEYS}
datasets = sorted(joblib.load(ckpt_path("mlp")))  # the 131 non-duplicate datasets
ckpt = {k: {d: e[d] for d in datasets} for k, e in ckpt.items()}
calibration = sorted(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
meta = pd.read_csv("results/datasets.csv").set_index("dataset").loc[datasets]
assert set(NO_SELECTION) <= set(datasets)
out = []

table, diffs = compare({"rfmc vs Random Forest": (ckpt["rfmc"], ckpt["random_forest"]),
                        "rfmc vs ExtraTrees": (ckpt["rfmc"], ckpt["extra_trees"])}, set(calibration))
rng = np.random.default_rng(0)
out.append("PR AUC over the 131, Holm family of two (paired bootstrap 95 % CI of the mean difference):")
for _, r in table.iterrows():
    d = diffs[r.comparison].to_numpy()
    lo, hi = np.percentile(d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1), [2.5, 97.5])
    out.append(f"  {r.comparison:24s} {r.prauc_variant:.4f} vs {r.prauc_base:.4f}  diff {d.mean():+.4f} "
               f"[{lo:+.4f}, {hi:+.4f}]  ahead {r.ahead} behind {r.behind}  "
               f"raw p {r.p_raw:.2g}  Holm p {r.p_holm:.2g}")
hours = {k: sum(e[d]["time"] for d in datasets) / 3600 for k, e in ckpt.items()}
hours["rfmc"] -= GUARD_PAUSE_H
out.append("Hours over the 131 (rfmc less the guard pause; Random Forest ran in August): "
           + ", ".join(f"{k} {v:.2f}" for k, v in hours.items()))

r = table.set_index("comparison").loc["rfmc vs Random Forest"]
out.append(f"\nCalibration on the 108, rfmc against Random Forest:\n"
           f"  Brier (primary) {r.brier_variant:.4f} vs {r.brier_base:.4f}  p {r.brier_p:.2g}\n"
           f"  ECE {r.ece_variant:.4f} vs {r.ece_base:.4f}  raw p {r.ece_p:.2g}\n"
           f"  |gap| {r.gap_variant:.4f} vs {r.gap_base:.4f}  raw p {r.gap_p:.2g}")


def undo_priors(preds, labels):
    """Divide each outer fold's probabilities by the class shares of its training rows (the
    other three folds) and renormalise: the forest's balanced-class output."""
    out = []
    for i, p in enumerate(preds):
        train = np.concatenate(labels[:i] + labels[i + 1:])
        share = np.bincount(train, minlength=p.shape[1]) / len(train)
        q = p / share
        out.append(q / q.sum(axis=1, keepdims=True))
    return out


rows = []
for d in datasets:
    e = ckpt["rfmc"][d]
    y = np.concatenate(e["labels"])
    row = dict(dataset=d, prauc_rfmc=np.mean(e["scores"]),
               prauc_rf=np.mean(ckpt["random_forest"][d]["scores"]),
               prauc_et=np.mean(ckpt["extra_trees"][d]["scores"]))
    if d in calibration:
        folds = list(zip(e["preds"], e["labels"]))
        for variant, probs in (("raw", e["preds"]), ("isotonic", isotonic_calibrate(folds)),
                               ("venn_abers", venn_abers_calibrate(folds)),
                               ("balanced", undo_priors(e["preds"], e["labels"]))):
            p = np.vstack(probs)
            row |= {f"brier_{variant}": brier_score(y, p), f"ece_{variant}": expected_calibration_error(y, p)}
        rf = ckpt["random_forest"][d]
        yr, pr = np.concatenate(rf["labels"]), np.vstack(rf["preds"])
        row |= {"brier_rf": brier_score(yr, pr), "ece_rf": expected_calibration_error(yr, pr)}
    rows.append(row)
per = pd.DataFrame(rows).set_index("dataset")
per.round(6).to_csv(f"{OUTPUT}.csv")

published = pd.read_csv(CALIBRATION_REPAIRS)
rf_pub = published[published.model == "Random Forest (Optuna)"].groupby("variant")[["brier", "ece"]].mean()
c = per.loc[calibration]
out.append("\nMean over the 108 (descriptive)        Brier    ECE")
for name, b, e in (("rfmc raw", c.brier_raw.mean(), c.ece_raw.mean()),
                   ("rfmc isotonic", c.brier_isotonic.mean(), c.ece_isotonic.mean()),
                   ("rfmc Venn-ABERS", c.brier_venn_abers.mean(), c.ece_venn_abers.mean()),
                   ("rfmc, prior correction undone", c.brier_balanced.mean(), c.ece_balanced.mean()),
                   ("Random Forest raw", rf_pub.brier["raw"], rf_pub.ece["raw"]),
                   ("Random Forest isotonic", rf_pub.brier["isotonic"], rf_pub.ece["isotonic"]),
                   ("Random Forest Venn-ABERS", rf_pub.brier["venn_abers"], rf_pub.ece["venn_abers"])):
    out.append(f"  {name:36s} {b:.4f}  {e:.4f}")
assert np.isclose(c.brier_rf.mean(), rf_pub.brier["raw"]) and np.isclose(c.ece_rf.mean(), rf_pub.ece["raw"])

params = pd.DataFrame([bp for d in datasets for bp in ckpt["rfmc"][d]["best_params"]])
out.append(f"\nPicked parameters over {len(params)} outer folds:")
for k in ("n_train_frac", "leaf_alpha", "n_trees", "max_depth"):
    out.append(f"  {k:18s} quartiles " + " / ".join(f"{q:.3g}" for q in params[k].quantile([.25, .5, .75])))
for k in ("soft_voting", "weighted_trees", "split_supervision", "max_feature"):
    out.append(f"  {k:18s} " + ", ".join(f"{v}: {n}" for v, n in params[k].value_counts().items()))

# Imbalance as the minority share over the balanced share 1/K: 1 is balanced (the rounded
# share puts some balanced datasets a little above 1).
balance = meta.minority_share * meta.n_classes
buckets = pd.cut(balance, [0, 0.2, 0.5, 1.01], labels=["strong (< 0.2)", "moderate (0.2-0.5)", "mild (>= 0.5)"])
large = meta.n_rows >= meta.n_rows.median()
out.append(f"\nBy imbalance (minority share x classes) and size (median {int(meta.n_rows.median())} rows):"
           "\n  bucket                    rows   n   rfmc - RF   rfmc - ET   ECE rfmc   ECE RF   (ECE on the 108)")
for b in buckets.cat.categories:
    for size, mask in (("all", buckets == b), ("small", (buckets == b) & ~large), ("large", (buckets == b) & large)):
        ds = mask[mask].index
        cal = ds.intersection(calibration)
        out.append(f"  {b if size == 'all' else '':24s} {size:5s} {len(ds):3d}   "
                   f"{(per.prauc_rfmc - per.prauc_rf)[ds].mean():+.4f}     "
                   f"{(per.prauc_rfmc - per.prauc_et)[ds].mean():+.4f}     "
                   f"{per.ece_raw[cal].mean():.4f}     {per.ece_rf[cal].mean():.4f}   ({len(cal)})")

# Smallest class in an inner training fold: about 9/16 of the smallest class.
n_min = pd.Series({d: np.bincount(np.concatenate(ckpt["rfmc"][d]["labels"])).min() for d in datasets})
thin = n_min[n_min * 9 / 16 <= 20].index
out.append("\nThin minority classes, mean PR AUC (rfmc / RF / ET) and Brier on the calibration datasets among them:")
for name, ds in (("no selection (5)", pd.Index(NO_SELECTION)), (f"<= 20 rows in the inner fold ({len(thin)})", thin),
                 ("the rest", pd.Index(datasets).difference(thin))):
    cal = ds.intersection(calibration)
    out.append(f"  {name:36s} {per.prauc_rfmc[ds].mean():.4f} / {per.prauc_rf[ds].mean():.4f} / "
               f"{per.prauc_et[ds].mean():.4f}   Brier rfmc {per.brier_raw[cal].mean():.4f} RF "
               f"{per.brier_rf[cal].mean():.4f} on {len(cal)}")

text = "\n".join(out)
with open(f"{OUTPUT}.txt", "w") as f:
    f.write(text + "\n")
print(text)
