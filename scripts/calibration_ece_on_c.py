"""Two light checks on the stored B8 scores (no fits), exploratory and not pre-registered.

--c: the A-model's raw ECE and Brier reliability on the calibration set C against what a calibrator does on test.
--params: the hyperparameters selected under PR AUC and under log loss (the twins) against the raw ECE shift.

Usage: .venv/bin/python -m scripts.calibration_ece_on_c --c | --params | --report
"""
import torch  # must precede catboost to win the OpenMP init race

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon

from benchmark.calibration import expected_calibration_error
from benchmark.checkpoints import ckpt_path
from benchmark.stats import holm
from scripts.calibration_strict_split import BOOSTERS, MARGIN, OUT_DIR, TWIN, murphy, population

OUTPUT = "results/calibration_ece_on_c"
BLOCKS = (1, 2)
ARMS = {"tuned PR AUC": BOOSTERS, "twins": tuple(TWIN[m] for m in BOOSTERS)}
CORRELATED = ("platt", "lr_prob_c1")
VARIANTS = ("platt", "lr_logit_nopen", "lr_prob_nopen", "lr_prob_c1")
SEED1 = ("lgbm_seed1", "lgbm_logloss_seed1")  # replicate of the lgbm pair with another sampler seed
FEATURES = {  # name -> (stored key, transform); CatBoost min_data_in_leaf is inert under SymmetricTree and left out
    "catboost": {"lr": ("learning_rate", np.log10), "n": ("n_estimators", np.log10), "depth": ("depth", None),
                 "l2": ("l2_leaf_reg", np.log10)},
    "xgboost": {"lr": ("learning_rate", np.log10), "n": ("n_estimators", np.log10), "depth": ("max_depth", None),
                "l2": ("reg_lambda", np.log10), "leaf": ("min_child_weight", np.log10)},
    "lgbm": {"lr": ("learning_rate", np.log10), "n": ("n_estimators", np.log10), "depth": ("num_leaves", np.log2),
             "l2": ("reg_lambda", np.log10), "leaf": ("min_child_samples", np.log10)},
}
LEGEND = ("lr, n, l2, leaf: means of log10 of the selected value (leaf = min_child_weight for xgboost, "
          "min_child_samples for lgbm); depth: raw for catboost and xgboost, log2(num_leaves) for lgbm; "
          "balanced: share of the 4 outer folds with class_weight=balanced (lgbm only).")


def primary() -> pd.DataFrame:
    pop = population()
    return pop[(pop.task == "binary") & (pop.c_min >= 50)].set_index("dataset")


def c_side(model: str, datasets) -> list[dict]:
    """ECE and Brier reliability of the scores on C: the C rows of the four splits pooled per block (each row of the
    outer-train part once per outer fold), mean of blocks 1 and 2."""
    done = joblib.load(os.path.join(OUT_DIR, f"{model}.joblib"))
    rows = []
    for d in datasets:
        per_block = []
        for b in BLOCKS:
            es = [done[d][(b, q)] for q in range(4)]
            y = np.concatenate([l for e in es for l in e["C_labels"]])
            p = np.vstack([s for e in es for s in e["C_scores"]])
            per_block.append((expected_calibration_error(y, p), murphy(y, p)[0]))
        rows.append(dict(model=model, dataset=d, ece_c=np.mean([r[0] for r in per_block]),
                         rel_c=np.mean([r[1] for r in per_block])))
    return rows


def param_side(model: str, datasets) -> list[dict]:
    """Dataset means over outer folds of the selected hyperparameters."""
    stored = joblib.load(ckpt_path(model))
    booster = model.replace("_seed1", "").removesuffix("_logloss")
    rows = []
    for d in datasets:
        ps = stored[d]["best_params"]
        row = dict(model=model, dataset=d)
        for name, (key, f) in FEATURES[booster].items():
            row[name] = np.mean([(f(p[key]) if f else p[key]) for p in ps])
        if booster == "lgbm":
            row["balanced"] = np.mean([p["class_weight"] == "balanced" for p in ps])
        rows.append(row)
    return rows


def test_side(datasets) -> pd.DataFrame:
    """Test metrics per (model, dataset): mean over blocks 1 and 2 of the split average."""
    df = pd.read_csv("results/calibration_p1_platt.csv", low_memory=False)
    df = df[(df.split.astype(str) == "avg") & (df["size"] == "full") & df.block.isin(BLOCKS) & df.dataset.isin(datasets)]
    w = df.groupby(["model", "dataset", "variant"])[["ece", "brier"]].mean().unstack("variant")
    out = pd.DataFrame({"raw_ece": w[("ece", "raw_A")]})
    for v in VARIANTS:
        out[f"d_{v}"] = w[("brier", v)] - w[("brier", "raw_A")]
    return out.reset_index()


def build(kind: str) -> None:
    prim = primary()
    ds = list(prim.index)
    models = [m for arm in ARMS.values() for m in arm]
    if kind == "params":
        models += list(SEED1)
    out = pd.DataFrame([r for m in models for r in (c_side(m, ds) if kind == "c" else param_side(m, ds))])
    if kind == "c":
        out = out.merge(test_side(ds), on=["model", "dataset"])
        assert len(out) == len(models) * len(ds)
        out["c_min"] = out.dataset.map(prim.c_min)
    out.to_csv(f"{OUTPUT}_{kind}.csv", index=False)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def partial_spearman(x, y, z) -> float:
    """Rank correlation of x and y after the linear effect of the ranks of z is removed from both."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def quartile_table(df: pd.DataFrame, y: str, indent: str = "    ") -> list[str]:
    """Quartiles of ECE_C within df; worse and better are counts of y > 0 and y < 0, worse2 and better2 beyond the margin."""
    q = pd.qcut(df.ece_c, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    lines = [f"{indent}{'':3s}{'n':>3s} {'median ECE_C':>13s} {'median y':>9s} {'mean y':>9s} {'worse':>7s} {'worse2':>7s} {'better2':>8s}"]
    for name, g in df.groupby(q, observed=True):
        n = len(g)
        lines.append(f"{indent}{name:3s}{n:3d} {g.ece_c.median():13.4f} {g[y].median():+9.4f} {g[y].mean():+9.4f} "
                     f"{(g[y] > 0).sum():>3d}/{n:<3d} {(g[y] > MARGIN).sum():>3d}/{n:<3d} {(g[y] < -MARGIN).sum():>4d}/{n:<3d}")
    return lines


def report_c(prim: pd.DataFrame) -> list[str]:
    c = pd.read_csv(f"{OUTPUT}_c.csv")
    out = ["", "== Check 1: raw miscalibration on C against the calibrators' effect on test =="]
    for arm, models in ARMS.items():
        cols = ["ece_c", "rel_c", "raw_ece", "c_min"] + [f"d_{v}" for v in VARIANTS]
        g = c[c.model.isin(models)].groupby("dataset")[cols].mean()
        out.append(f"\n{arm}: dataset means over three boosters ({len(g)} datasets)")
        out.append(f"  Spearman(ECE_C, raw ECE on test) {spearmanr(g.ece_c, g.raw_ece)[0]:.2f};"
                   f" Spearman(ECE_C, c_min) {spearmanr(g.ece_c, g.c_min)[0]:+.2f}")
        for v in CORRELATED:
            out.append(f"  {v}: Spearman(c_min, y) {spearmanr(g.c_min, g[f'd_{v}'])[0]:+.2f}")
            for label, sub in (("all", g), ("c_min < 200", g[g.c_min < 200]), ("c_min >= 200", g[g.c_min >= 200])):
                r, p = spearmanr(sub.ece_c, sub[f"d_{v}"])
                rr, pr = spearmanr(sub.rel_c, sub[f"d_{v}"])
                part = f"; partial given c_min {partial_spearman(sub.ece_c, sub[f'd_{v}'], sub.c_min):+.2f}"
                out.append(f"    {label:13s} n={len(sub):2d}  Spearman(ECE_C, y) {r:+.2f} (p {fmt_p(p)}){part if label == 'all' else ''}"
                           f"  Spearman(rel_C, y) {rr:+.2f} (p {fmt_p(pr)})"
                           + (f"; partial {partial_spearman(sub.rel_c, sub[f'd_{v}'], sub.c_min):+.2f}" if label == "all" else ""))
        for v in CORRELATED:
            for label, sub in (("all datasets", g), ("c_min >= 200", g[g.c_min >= 200])):
                out.append(f"  {v}, quartiles of ECE_C over {sub.shape[0]} dataset means, {label}:")
                out += quartile_table(sub, f"d_{v}")
        cells = c[c.model.isin(models) & (c.c_min >= 200)]
        for v in CORRELATED:
            out.append(f"  {v}, quartiles of ECE_C over {len(cells)} model-dataset cells, c_min >= 200:")
            out += quartile_table(cells, f"d_{v}")
    out.append("\nCells worse than raw_A (y > 0), model-dataset cells of the six boosters:")
    out.append(f"  {'arm':14s} {'rows':>13s}" + "".join(f"{v:>16s}" for v in VARIANTS))
    for arm, models in ARMS.items():
        for label, sub in (("all", c[c.model.isin(models)]), ("c_min >= 200", c[c.model.isin(models) & (c.c_min >= 200)])):
            shares = [f"{(sub['d_' + v] > 0).sum()}/{len(sub)}" for v in VARIANTS]
            out.append(f"  {arm:14s} {label:>13s}" + "".join(f"{s:>16s}" for s in shares))
    return out


def wilcoxon_row(diff: pd.Series) -> tuple[int, float]:
    nonzero = int((diff != 0).sum())
    return nonzero, (wilcoxon(diff).pvalue if nonzero else np.nan)


def report_params() -> list[str]:
    p = pd.read_csv(f"{OUTPUT}_params.csv")
    t = pd.read_csv(f"{OUTPUT}_c.csv")[["model", "dataset", "raw_ece"]]
    rows, shifts = [], {}
    for b in BOOSTERS:
        a, w = p[p.model == b].set_index("dataset"), p[p.model == TWIN[b]].set_index("dataset")
        d_ece = t[t.model == TWIN[b]].set_index("dataset").raw_ece - t[t.model == b].set_index("dataset").raw_ece
        shifts[b] = d_ece
        for f in [c for c in a.columns if c != "model" and a[c].notna().all()]:
            diff = (w[f] - a[f]).reindex(d_ece.index)
            nonzero, wp = wilcoxon_row(diff)
            r, rp = spearmanr(diff, d_ece)
            row = dict(booster=b, feature=f, tuned=a[f].mean(), twin=w[f].mean(), diff=diff.mean(), nonzero=nonzero,
                       wilcoxon=wp, rho=r, rho_p=rp)
            if b == "lgbm":
                s0, s1 = p[p.model == SEED1[0]].set_index("dataset"), p[p.model == SEED1[1]].set_index("dataset")
                d1 = (s1[f] - s0[f]).reindex(d_ece.index)
                row |= dict(diff1=d1.mean(), wilcoxon1=wilcoxon_row(d1)[1])
            rows.append(row)
    df = pd.DataFrame(rows)
    keys = list(zip(df.booster, df.feature))
    df["wilcoxon_holm"] = [holm(dict(zip(keys, df.wilcoxon.fillna(1.0))))[k] for k in keys]
    df["rho_holm"] = [holm(dict(zip(keys, df.rho_p)))[k] for k in keys]
    out = ["", "== Check 2: hyperparameters selected under PR AUC and under log loss (twin minus PR AUC-tuned) ==",
           LEGEND,
           f"Holm over all {len(df)} features of the three boosters, separately for the Wilcoxon and the Spearman family. "
           "nonzero = datasets with a nonzero difference (the Wilcoxon n). Spearman is between the difference and the "
           "raw ECE shift. The seed-1 columns repeat the lgbm difference with the other sampler seed."]
    for b in BOOSTERS:
        d = shifts[b]
        out.append(f"\n{b}: raw ECE shift {d.mean():+.4f} (median {d.median():+.4f}); lower in the twin on {(d < 0).sum()} of {len(d)}")
        out.append(f"  {'feature':9s} {'tuned':>8s} {'twin':>8s} {'diff':>8s} {'nonzero':>8s} {'Wilcoxon p':>11s} {'Holm':>7s}"
                   f" {'Spearman':>9s} {'p':>7s} {'Holm':>7s}" + (f" {'seed-1 diff':>12s} {'seed-1 p':>9s}" if b == "lgbm" else ""))
        for _, r in df[df.booster == b].iterrows():
            out.append(f"  {r.feature:9s} {r.tuned:8.3f} {r.twin:8.3f} {r['diff']:+8.3f} {r.nonzero:8d} {fmt_p(r.wilcoxon):>11s}"
                       f" {fmt_p(r.wilcoxon_holm):>7s} {r.rho:+9.2f} {fmt_p(r.rho_p):>7s} {fmt_p(r.rho_holm):>7s}"
                       + (f" {r.diff1:+12.3f} {fmt_p(r.wilcoxon1):>9s}" if b == "lgbm" else ""))
    return out


def notes(n_datasets: int, n_small: int) -> list[str]:
    return [
        f"Exploratory, stored scores only, no fits. {n_datasets} binary datasets with c_min >= 50 ({n_small} with c_min < 200).",
        "y = calibrator Brier minus raw_A Brier on test, mean of blocks 1 and 2; Brier sums both classes. Negative y is a gain.",
        "worse / better count y > 0 / y < 0; worse2 / better2 count |y| beyond the study margin of 0.002.",
        "platt is the repo's Platt fit (smoothed targets, slope bounded to [0, 30]), not a plain logistic fit; lr_logit_nopen is the plain one.",
        "lr_prob_c1 is P1-style: ridge C=1 logistic fit on the probability itself; lr_prob_nopen drops the penalty.",
        "ECE_C is one 15-bin ECE of the scores pooled over C of the four splits and the outer folds (a mixture of 16 A-models;",
        "every row of the dataset three times); test ECE is the mean over four splits of an ECE on the test rows. Levels are not",
        "comparable between them, ranks are. C is disjoint from test inside one outer fold only; at dataset level the two sides",
        "see the same labels, so Spearman(ECE_C, raw ECE on test) is a consistency check, not out-of-sample evidence. For the",
        "twins ECE_C is mostly the estimator's noise floor and falls with c_min; read the partial correlations given c_min.",
        "Spearman(rel_C, y) for platt is close to an identity (a good calibrator removes the reliability term).",
        "Rows are not independent: three boosters share the datasets, the two arms share them, quartile bins hold 4 to 5 datasets.",
        "Tuned and twin checkpoints come from different dates (xgboost and lgbm Aug 7, catboost Oct 5, twins Oct 10); the registry",
        "says only the tuning metric differs, nothing here checks library or run differences.",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", action="store_true")
    ap.add_argument("--params", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.c:
        build("c")
    if a.params:
        build("params")
    if a.report:
        prim = primary()
        lines = notes(len(prim), int((prim.c_min < 200).sum())) + report_c(prim) + report_params()
        open(f"{OUTPUT}.txt", "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
