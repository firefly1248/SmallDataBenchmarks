"""Roadmap numbers: extraction from saved results (A1, A4, A4u, A5, small) and the metric-sensitivity check (B).

Usage: .venv/bin/python -m scripts.roadmap_numbers a1 | tee results/roadmap_a1.txt
       .venv/bin/python -m scripts.roadmap_numbers a4 | tee results/roadmap_a4.txt
       .venv/bin/python -m scripts.roadmap_numbers a4u | tee results/roadmap_a4u.txt
       .venv/bin/python -m scripts.roadmap_numbers a5 | tee results/roadmap_a5.txt
       .venv/bin/python -m scripts.roadmap_numbers small | tee results/roadmap_small.txt
       .venv/bin/python -m scripts.roadmap_numbers b  | tee results/metric_sensitivity_summary.txt

b reads results/metric_sensitivity_rule.txt, prints its sha256 first, and refuses to run without it.
"""
import hashlib
import itertools
import os
import subprocess
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from benchmark.calibration import brier_score, expected_calibration_error
from benchmark.metrics import pr_auc_baseline, pr_auc_score
from benchmark.plots import AUTOML_LABELS, MODEL_LABELS
from benchmark.results import CALIBRATION_POPULATION, automl_path, complete_cases, scores as published
from benchmark.stats import average_ranks, holm, wilcoxon_holm
from config import DUPLICATE_DATASETS
from scripts.calibration_metrics import log_loss_floored
from scripts.search_flatness import roc_auc

RULE = "results/metric_sensitivity_rule.txt"
TOL_STORED, TOL_PUBLISHED, MAX_MISMATCH = 1e-9, 1e-6, 0.02
ALPHA = 0.05


def describe(df: pd.DataFrame, label: str):
    print(f"{label}: {len(df)} datasets")
    for col in ("n_rows", "n_features", "n_classes", "minority_share"):
        q = df[col]
        print(f"  {col:15s} min {q.min():g} / median {q.median():g} / max {q.max():g}")


def a1():
    d = pd.read_csv("results/datasets.csv")
    print(f"datasets.csv: {len(d)} rows; uci_duplicate True on {int(d.uci_duplicate.sum())}; "
          f"DUPLICATE_DATASETS has {len(DUPLICATE_DATASETS)}")
    print(f"n_rows_original differs from n_rows on {int((d.n_rows_original != d.n_rows).sum())} datasets "
          f"(n_rows is capped at 10 000); largest n_rows_original {d.n_rows_original.max()}")
    describe(d, "population 1, as given")
    d2 = d[~d.dataset.isin(DUPLICATE_DATASETS)]
    describe(d2, "population 2, duplicates dropped")
    frame = published(automl=True)
    figure = sorted(complete_cases(frame).index)
    trivial = sorted(set(d2.dataset) - set(frame.dataset))
    print(f"after the trivial filter (min over the roster of mean PR AUC below 0.99): {frame.dataset.nunique()} datasets; "
          f"{len(trivial)} trivial: {trivial}")
    print(f"summary: {len(d)} rows in datasets.csv, {len(d2)} without duplicates, {frame.dataset.nunique()} published "
          f"(the number that replaces 146), {len(figure)} complete cases for the figure")
    describe(d[d.dataset.isin(figure)], "population 3, the figure population (complete cases of scores(automl=True))")
    print("n_rows_original on population 3: min / median / max "
          f"{d[d.dataset.isin(figure)].n_rows_original.min()} / {d[d.dataset.isin(figure)].n_rows_original.median():g} / "
          f"{d[d.dataset.isin(figure)].n_rows_original.max()}")


# ---------------------------------------------------------------- A4

TOP_TIER = ["TabFM (zero-shot)", "TabPFN-3 (GridSearch)", "TabPFN-3.5 (GridSearch)", "TabPFN-3.5-fast (GridSearch)",
            "TabICL (GridSearch)"]
BASES = ["CatBoost (Optuna)", "CatBoost log loss (Optuna)"]


def a4():
    raw = pd.read_csv("results/calibration_metrics.csv").query("variant == 'raw'")
    wide = {m: raw.pivot(index="dataset", columns="model", values=m) for m in ("brier", "ece")}
    print("raw variant, per model: datasets, mean Brier, mean top-label ECE (column ece)")
    for model in TOP_TIER + BASES:
        print(f"  {model:30s} n={wide['brier'][model].notna().sum():3d}  Brier {wide['brier'][model].mean():.4f}  "
              f"ECE {wide['ece'][model].mean():.4f}")
    noise = pd.read_csv("results/calibration_noise_floor.csv")
    # raw does not use the calibration rows: the four n_c blocks are replicates of one another
    n = noise[(noise.variant == "raw") & (noise.n_c == noise.n_c.min())]
    err = n.top_ece - n.true_top
    within = err.groupby(n.dataset).std().mean()
    print(f"\nnoise floor, top-label ECE of the raw scores of CatBoost, {n.dataset.nunique()} binary datasets x {n.draw.nunique()} draws: "
          f"estimator minus truth mean {err.mean():+.4f}, sd {err.std():.4f} over datasets x draws, "
          f"within a dataset across draws sd {within:.4f}")
    print("  the sd of the raw top_ece itself is the spread of the true ECE between datasets, not estimator noise")
    for base in BASES:
        print(f"\nbase {base}; family of five top-tier comparisons, Holm; paired Wilcoxon over datasets")
        rows = {}
        for model in TOP_TIER:
            both = wide["brier"][[model, base]].dropna().index
            diff = wide["brier"].loc[both, model] - wide["brier"].loc[both, base]
            ece = wide["ece"].loc[both, model] - wide["ece"].loc[both, base]
            rows[model] = dict(n=len(both), brier_diff=diff.mean(), ahead=int((diff < 0).sum()),
                               behind=int((diff > 0).sum()), p_raw=wilcoxon(diff[diff != 0]).pvalue,
                               ece_diff=ece.mean(), ece_se=ece.std() / np.sqrt(len(both)), ece_p=wilcoxon(ece[ece != 0]).pvalue)
        adj = holm({(m,): r["p_raw"] for m, r in rows.items()})
        for m, r in rows.items():
            est_se = np.sqrt(2) * within / np.sqrt(r["n"])
            verdict = ""
            if abs(r["ece_diff"]) < 0.005:
                verdict = ("  vs estimator noise: " + ("distinguishable" if abs(r["ece_diff"]) > 2 * est_se else "not distinguishable")
                           + f" (2 x estimator SE of a mean difference {2 * est_se:.4f})")
            print(f"  {m:30s} n={r['n']:3d}  Brier diff {r['brier_diff']:+.4f} (ahead {r['ahead']}, behind {r['behind']}, "
                  f"p_raw {r['p_raw']:.3g}, Holm {adj[(m,)]:.3g})  ECE diff {r['ece_diff']:+.4f} (SE over datasets {r['ece_se']:.4f}, "
                  f"descriptive Wilcoxon p {r['ece_p']:.3g}){verdict}")
    print("\nThe estimator SE assumes independent estimator errors of the two models; the noise floor covers 20 binary "
          "datasets and CatBoost scores only, the comparison above 108 datasets of all class counts.")


# ---------------------------------------------------------------- A5

def a5():
    s = pd.read_csv("results/split_seeds.csv")
    models = sorted(s.model.unique())
    print(f"split_seeds.csv: {s.split_seed.nunique()} seeds, {len(models)} models, {s.dataset.nunique()} datasets, "
          f"models {models}")
    wide = {seed: g.pivot(index="dataset", columns="model", values="prauc") for seed, g in s.groupby("split_seed")}
    common = sorted(set.intersection(*(set(w.dropna().index) for w in wide.values())))
    print(f"datasets scored by every model under every seed: {len(common)}")
    ranks = {seed: average_ranks(w.loc[common]) for seed, w in wide.items()}
    for seed, r in ranks.items():
        print(f"  seed {seed}: " + " > ".join(f"{m} {v:.2f}" for m, v in r.items()))
    for a, b in itertools.combinations(ranks, 2):
        pa, pb = ranks[a].rank(method="first"), ranks[b].reindex(ranks[a].index).rank(method="first")
        moved = int((pa != pb).sum())
        shift = int((pa - pb).abs().max())
        rho = spearmanr(ranks[a], ranks[b].reindex(ranks[a].index)).statistic
        print(f"  seeds {a} vs {b}: models in another position {moved} of {len(models)}, max shift {shift}, Spearman {rho:.3f}")
    print("  first place by seed: " + ", ".join(f"{seed} {r.index[0]}" for seed, r in ranks.items()))


# ---------------------------------------------------------------- A4u

TABPFN = {"tabpfn3": "TabPFN-3 (GridSearch)", "tabpfn35": "TabPFN-3.5 (GridSearch)",
          "tabpfn35fast": "TabPFN-3.5-fast (GridSearch)"}
CAL = {"ece": expected_calibration_error, "brier": brier_score, "log_loss": log_loss_floored}


def a4u():
    """A4 with TabPFN's balance_probabilities undone on binary folds.

    TabPFN applies the balancing last, p / pi_train renormalised (pi_train from the fit labels), so q = p * pi / sum(p * pi)
    inverts it exactly. The four test folds cover the dataset, so pi_train is all labels minus the fold's own.
    On binary data the balancing does not change the order of the scores, so PR AUC and the grid choice of
    n_estimators are unchanged; multiclass rows stay as stored (there the grid chose on PR AUC).
    """
    warnings.filterwarnings("ignore", message="The y_prob values do not sum to one")
    population = set(pd.read_csv(CALIBRATION_POPULATION).dataset)
    raw = pd.read_csv("results/calibration_metrics.csv").query("variant == 'raw'").set_index(["model", "dataset"])
    rows, balanced, folds, ap_shift = [], 0, 0, 0.0
    for key, label in TABPFN.items():
        for dataset, e in joblib.load(f"results/ckpt/{key}.joblib").items():
            if dataset not in population or e["preds"][0].shape[1] != 2:
                continue
            total = np.bincount(np.concatenate(e["labels"]), minlength=2)
            new = []
            for p, y, params in zip(e["preds"], e["labels"], e["best_params"]):
                folds += 1
                if params["balance_probabilities"]:
                    balanced += 1
                    pi = total - np.bincount(y, minlength=2)
                    p = p * pi / (p * pi).sum(axis=1, keepdims=True)
                new.append(p)
            y = np.concatenate(e["labels"])
            old = np.vstack(e["preds"])
            stored = raw.loc[(label, dataset)]
            assert all(abs(f(y, old) - stored[m]) < 1e-9 for m, f in CAL.items())
            ap = max(abs(pr_auc_score(l, a) - pr_auc_score(l, b)) for l, a, b in zip(e["labels"], e["preds"], new))
            ap_shift = max(ap_shift, ap)
            rows.append(dict(model=label, dataset=dataset) | {m: f(y, np.vstack(new)) for m, f in CAL.items()})
    new = pd.DataFrame(rows).set_index(["model", "dataset"])
    print(f"binary folds with balance_probabilities=True: {balanced} of {folds}; stored raw metrics reproduce to 1e-9; "
          f"largest PR AUC change of a fold {ap_shift:.1e}")
    pooled = raw[list(CAL)].copy()
    pooled.loc[new.index, list(CAL)] = new
    base = "CatBoost log loss (Optuna)"
    for scope, frame in (("binary, balancing undone", new), ("pooled: binary undone, multiclass as stored", pooled)):
        print(f"\n{scope}; vs {base}; paired Wilcoxon over datasets, family of models per metric, Holm")
        models = [m for m in TOP_TIER if m in frame.index.get_level_values("model")]
        for metric in CAL:
            res = {}
            for m in models:
                d = frame.loc[m, metric] - raw.loc[base, metric].reindex(frame.loc[m].index)
                res[(m,)] = (d.mean(), int((d < 0).sum()), len(d), wilcoxon(d).pvalue)
            adj = holm({k: v[3] for k, v in res.items()})
            for (m,), (diff, ahead, n, _) in res.items():
                print(f"  {metric:8s} {m:30s} diff {diff:+.4f}  ahead {ahead:3d} of {n:3d}  Holm {adj[(m,)]:.2g}")
    new.reset_index().to_csv("results/tabpfn_unbalanced_calibration.csv", index=False)
    print("\nper-dataset binary metrics with balancing undone: results/tabpfn_unbalanced_calibration.csv")


# ---------------------------------------------------------------- small

SIZE_BINS = [0, 200, 500, 1000, np.inf]


def small():
    rows = pd.read_csv("results/datasets.csv").set_index("dataset").n_rows
    s = pd.read_csv("results/search_inner_all.csv").query("sampler == 'tpe' and trials == 50")
    g = pd.DataFrame({"search_minus_outer": s.search - s.outer, "fresh_minus_outer": s.fresh - s.outer}).groupby(s.dataset).mean()
    size = pd.cut(rows.reindex(g.index), SIZE_BINS)
    print(f"LightGBM, TPE 50 trials, {g.shape[0]} datasets, seeds {sorted(s.seed.unique().tolist())}: "
          "inner-loop (search) and fresh-split score minus outer score, mean over folds and seeds, by n_rows")
    print(g.groupby(size, observed=True).agg(["count", "mean", "median"]).round(4).to_string())

    m = pd.read_csv("results/metric_sensitivity.csv")
    full = m.groupby("dataset").model.nunique()
    p = m[m.dataset.isin(full[full == full.max()].index)].pivot(index="dataset", columns="model", values="pr_auc")
    n = rows.reindex(p.index)
    tabicl, catboost, autogluon = "TabICL (GridSearch)", "CatBoost (Optuna)", "AutoGluon (sec=300)"
    print(f"\nmetric_sensitivity.csv, {len(p)} datasets scored by all {full.max()} models")
    gap = p[tabicl] - p[catboost]
    for lo, hi in [(0, 500), (500, 2000), (2000, np.inf)]:
        x = gap[(n > lo) & (n <= hi)]
        print(f"  TabICL - CatBoost, {lo} < n_rows <= {hi}: {len(x)} datasets, mean {x.mean():+.4f}, "
              f"median {x.median():+.4f}, ahead {(x > 0).sum()}")
    x = gap[n <= 500]
    boot = np.random.default_rng(0).choice(x.to_numpy(), (10_000, len(x))).mean(axis=1)
    print(f"  n_rows <= 500: 95 % bootstrap interval over datasets (10,000 draws, seed 0) "
          f"{np.percentile(boot, 2.5):+.4f} to {np.percentile(boot, 97.5):+.4f}")
    small_p = p[n <= 500]
    ag = small_p[autogluon] - small_p[catboost]
    print(f"  n_rows <= 500: AutoGluon - CatBoost mean {ag.mean():+.4f}, ahead {(ag > 0).sum()}, behind {(ag < 0).sum()}; "
          f"TabICL ahead of AutoGluon on {(small_p[tabicl] > small_p[autogluon]).sum()} of {len(small_p)}")


# ---------------------------------------------------------------- B

def roster():
    """[(label, {dataset: entry})] for the 21 models: ckpt per MODEL_LABELS key, the four AutoML checkpoints."""
    out = [(label, joblib.load(f"results/ckpt/{key}.joblib")) for key, label in MODEL_LABELS.items()]
    out += [(label, joblib.load(automl_path(fw, checkpoint=True))) for fw, label in AUTOML_LABELS.items()]
    return out


def sign_table(frame: pd.DataFrame) -> dict:
    """{(a, b): (+1 | -1 | 0)}: significant (Holm below ALPHA) better, worse or not."""
    p = wilcoxon_holm(frame)["holm"]
    out = {}
    for a, b in itertools.combinations(frame.columns, 2):
        out[a, b] = 0 if p[(a, b)] >= ALPHA else int(np.sign((frame[a] - frame[b]).mean()))
    return out


def b():
    if not os.path.exists(RULE):
        sys.exit(f"{RULE} is missing: the rule is written before the first ROC AUC")
    print(f"rule {RULE} sha256 {hashlib.sha256(open(RULE, 'rb').read()).hexdigest()}")
    pub = published(automl=True)
    population = set(pub.dataset)
    names = set(pd.read_csv("results/datasets.csv").dataset)
    print(f"published population (duplicates and trivial dropped): {len(population)} datasets; "
          f"all in datasets.csv: {population <= names}")
    pub_fold = {(r.model, r.dataset): np.array([getattr(r, f"prauc_split_{i}") for i in range(1, 5)])
                for r in pub.itertuples()}
    models = roster()
    print("roster, datasets with predictions per model:")
    for label, entries in models:
        have = sum(e.get("preds") is not None for e in entries.values())
        print(f"  {label:32s} {have} of {len(entries)} entries, {len(population & set(entries))} in the population")

    # one run of the published checker, filtered by the roster keys; AutoML by pr_auc_baseline below
    check = subprocess.run([sys.executable, "-m", "scripts.check_prevalence_baseline"], capture_output=True, text=True).stdout
    keys = set(MODEL_LABELS)
    print("\ncheck_prevalence_baseline, roster rows only:")
    print("\n".join(l for l in check.splitlines() if l.split() and l.split()[0] in keys) or "  none")

    rows, quarantined, missing, floor_roc, floor_pr = [], [], [], [], []
    for label, entries in models:
        for dataset in sorted(population & set(entries)):
            e = entries[dataset]
            if e.get("preds") is None or any(len(p) == 0 for p in e["preds"]):
                missing.append((label, dataset))
                continue
            pr = np.array([pr_auc_score(y, p) for y, p in zip(e["labels"], e["preds"])])
            if np.abs(pr - np.array(e["scores"])).max() > TOL_STORED:
                quarantined.append((label, dataset, "stored entry scores"))
                continue
            if np.abs(pr - pub_fold[label, dataset]).max() > TOL_PUBLISHED:
                quarantined.append((label, dataset, "published aggregate"))
                continue
            roc = np.array([roc_auc(y, p) for y, p in zip(e["labels"], e["preds"])])
            labels_all = np.concatenate(e["labels"])
            base = pr_auc_baseline(labels_all, e["preds"][0].shape[1])
            if pr.mean() - base < 0.01:
                floor_pr.append((label, dataset, pr.mean(), base))
            if roc.mean() < 0.52:
                floor_roc.append((label, dataset, roc.mean()))
            rows.append(dict(model=label, dataset=dataset, pr_auc=pr.mean(), roc_auc=roc.mean(),
                             **{f"pr_fold{i}": v for i, v in enumerate(pr)}, **{f"roc_fold{i}": v for i, v in enumerate(roc)}))
    ran = len(rows) + len(quarantined)
    print(f"\npairs in the population: {ran + len(missing)}; missing, the model has no predictions for the dataset: {len(missing)}; "
          f"with predictions {ran}, of them quarantined for a mismatch {len(quarantined)} ({len(quarantined) / ran:.2%})")
    for m in missing:
        print("  missing", *m)
    for q in quarantined:
        print("  quarantined", *q)
    if len(quarantined) / ran > MAX_MISMATCH:
        sys.exit("more than 2 percent of the pairs mismatch: Part B is not run")
    print(f"PR AUC pairs within 0.01 of the class-prevalence floor: {len(floor_pr)}")
    for r in floor_pr:
        print("  floor", r[0], r[1], f"{r[2]:.4f} vs {r[3]:.4f}")
    print(f"ROC AUC pairs with a mean below 0.52: {len(floor_roc)}")
    for r in floor_roc:
        print("  roc below 0.52", r[0], r[1], f"{r[2]:.4f}")

    long = pd.DataFrame(rows)
    long.to_csv("results/metric_sensitivity.csv", index=False)
    gone = {d for _, d, _ in quarantined}
    # scores rounded to 1e-12: equal rankings land on 1.0 and 0.9999999999999999 and would count as wins
    frames = {m: long.pivot(index="dataset", columns="model", values=col).round(12)
              for m, col in (("PR AUC", "pr_auc"), ("ROC AUC", "roc_auc"))}
    complete = frames["PR AUC"].dropna().index.difference(sorted(gone))
    print(f"\npopulation: {len(complete)} datasets with all {len(models)} models, from {len(population)} published "
          f"(removed because a model has no predictions or by quarantine: {len(population) - len(complete)}, "
          f"the verdict applies to these {len(complete)}, not to all {len(population)}); 4 outer folds each")
    frames = {m: f.loc[complete] for m, f in frames.items()}

    ranks = {m: average_ranks(f) for m, f in frames.items()}
    for m, r in ranks.items():
        print(f"{m}: first {r.index[0]}, top three {list(r.index[:3])}; mean score first {frames[m].mean().idxmax()}")
        print("   order: " + " > ".join(f"{k} {v:.2f}" for k, v in r.items()))
    pa, pb = (ranks[m].rank(method="first") for m in ranks)
    pb = pb.reindex(pa.index)
    permuted, shift = int((pa != pb).sum()), int((pa - pb).abs().max())
    rho = spearmanr(ranks["PR AUC"], ranks["ROC AUC"].reindex(ranks["PR AUC"].index)).statistic
    print(f"description: models in another position {permuted} of {len(models)}, max shift {shift}, Spearman {rho:.3f}")

    signs = {m: sign_table(f) for m, f in frames.items()}
    flips = [(a, b) for (a, b), s in signs["PR AUC"].items() if s * signs["ROC AUC"][a, b] == -1]
    changed = sum((s != 0) != (signs["ROC AUC"][k] != 0) for k, s in signs["PR AUC"].items())
    print(f"significant pairs (Holm {ALPHA}): PR AUC {sum(s != 0 for s in signs['PR AUC'].values())}, "
          f"ROC AUC {sum(s != 0 for s in signs['ROC AUC'].values())} of {len(signs['PR AUC'])}; "
          f"status differs on {changed}; sign flips {len(flips)}")
    for a, b in flips:
        print(f"  flip: {a} vs {b}: PR AUC {signs['PR AUC'][a, b]:+d}, ROC AUC {signs['ROC AUC'][a, b]:+d}")
    for (a, b), s in signs["PR AUC"].items():
        if (s != 0) != (signs["ROC AUC"][a, b] != 0):
            print(f"  significant under one metric only: {a} vs {b}: PR AUC {s:+d}, ROC AUC {signs['ROC AUC'][a, b]:+d}")
    foundation = [m for m in TOP_TIER if m in frames["PR AUC"].columns]
    for m, sg in signs.items():
        better = sum(sg.get((f, a), -sg.get((a, f), 0)) == 1 for f in foundation for a in AUTOML_LABELS.values())
        print(f"{m}: foundation models significantly better than an AutoML framework in {better} of "
              f"{len(foundation) * len(AUTOML_LABELS)} pairs")
    print("AutoML positions (rank, PR AUC / ROC AUC): " + "; ".join(
        f"{lab} {list(ranks['PR AUC'].index).index(lab) + 1}/{list(ranks['ROC AUC'].index).index(lab) + 1}"
        for lab in AUTOML_LABELS.values()))

    first_changes = ranks["PR AUC"].index[0] != ranks["ROC AUC"].index[0]
    top3_changes = set(ranks["PR AUC"].index[:3]) != set(ranks["ROC AUC"].index[:3])
    top3 = {m: set(r.index[:3]) for m, r in ranks.items()}
    pairs = {(ranks[m].index[0], ranks[m].index[1]) for m in ranks}
    pairs |= {(x, y) for x in top3["PR AUC"] - top3["ROC AUC"] for y in top3["ROC AUC"] - top3["PR AUC"]}
    print("\npairs at the first-place and top-three boundaries, Wilcoxon over datasets, Holm over the 210 pairs of the metric:")
    for a, b in sorted(pairs):
        for m, f in frames.items():
            t = wilcoxon_holm(f).loc[(a, b)]
            print(f"  {m}: {a} vs {b}: average ranks {ranks[m][a]:.2f} vs {ranks[m][b]:.2f}, mean score difference "
                  f"{(f[a] - f[b]).mean():+.4f}, p_raw {t['raw']:.3g}, Holm {t['holm']:.3g}")
    print(f"\ncriterion: first place changes {first_changes}; top three changes {top3_changes}; "
          f"sign flips {len(flips) > 0}")
    print("VERDICT: the decision " + ("CHANGES" if first_changes or top3_changes or flips else "does not change")
          + " under the pre-registered rule")


if __name__ == "__main__":
    {"a1": a1, "a4": a4, "a4u": a4u, "a5": a5, "small": small, "b": b}[sys.argv[1]]()
