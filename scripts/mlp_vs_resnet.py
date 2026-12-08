"""The MLP against ResNet, as mlp_plan.md registers it.

Primary: mlp against resnet_cpu (same CPU execution mode), paired over the 131 datasets
mlp scores, with the 128-dataset figure set as a sensitivity row: mean difference, 95 %
paired bootstrap CI, Wilcoxon p, wins. "Separable" needs a CI that excludes 0 and p < 0.05.
Noise floor: the per-dataset spread of resnet_cpu minus the stored resnet.
Secondary, one Holm family of two: mlp against the stored resnet, resnet_cpu against it.
Calibration p-values from compare() are raw and descriptive. Diagnostics carry no p-values.

resnet_cpu was frozen twice by SIGSTOP (~/.sdb-runs/manual_pause.log); the pauses are taken
out of the two datasets they interrupted.

Usage: uv run python -m scripts.mlp_vs_resnet
"""
import torch  # noqa: F401  (OpenMP initialization order, see TabICL_notes.md)
import joblib
import numpy as np
import pandas as pd
import rtdl
from scipy.stats import wilcoxon

from benchmark.checkpoints import ckpt_path
from benchmark.results import CALIBRATION_POPULATION, compare, scores

OUTPUT = "results/mlp_vs_resnet"
PAUSES = {"walking-activity": 1796630182 - 1796623560, "waveform-v1": 1796633876 - 1796633031}
N_BOOT = 10_000

calibration = set(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
meta = pd.read_csv("results/datasets.csv").set_index("dataset")
mlp, resnet_cpu, resnet, rf = (joblib.load(ckpt_path(k)) for k in
                               ("mlp", "resnet_cpu", "resnet", "random_forest"))
resnet_cpu = {d: e | {"time": e["time"] - PAUSES.get(d, 0)} for d, e in resnet_cpu.items()}
datasets = sorted(mlp)
figure_set = sorted(set(scores(automl=False)["dataset"]) & set(datasets))


def mean_prauc(entries, ds):
    return pd.Series({d: np.mean(entries[d]["scores"]) for d in ds})


def paired(a, b, ds, label):
    diff = mean_prauc(a, ds) - mean_prauc(b, ds)
    rng = np.random.default_rng(0)
    boot = diff.to_numpy()[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(diff[diff != 0]).pvalue
    return {"comparison": label, "datasets": len(ds), "mean_a": mean_prauc(a, ds).mean(),
            "mean_b": mean_prauc(b, ds).mean(), "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi,
            "p": p, "a_ahead": int((diff > 0).sum()), "b_ahead": int((diff < 0).sum()),
            "separable": bool((lo > 0 or hi < 0) and p < 0.05)}, diff


rows = []
for label, ds in (("131", datasets), ("128 figure set", figure_set),
                  ("16 categorical", [d for d in datasets if meta.loc[d, "n_categorical"] > 0]),
                  ("<= 535 rows", [d for d in datasets if meta.loc[d, "n_rows"] <= 535])):
    row, _ = paired(mlp, resnet_cpu, ds, f"mlp vs resnet_cpu, {label}")
    rows.append(row)
primary = pd.DataFrame(rows)

_, floor = paired(resnet_cpu, resnet, datasets, "resnet_cpu vs resnet")
secondary, _ = compare({"mlp vs resnet": (mlp, resnet), "resnet_cpu vs resnet": (resnet_cpu, resnet)},
                       calibration)


def picks(entries, depth_key):
    out = []
    for d in datasets:
        d_in, k = meta.loc[d, "n_features"], meta.loc[d, "n_classes"]
        d_out = 1 if k == 2 else k
        for bp in entries[d]["best_params"]:
            if depth_key == "n_layers":
                net = rtdl.MLP.make_baseline(d_in, [bp["d_layer"]] * bp["n_layers"],
                                             float(bp["dropout"]), d_out)
            else:
                net = rtdl.ResNet.make_baseline(
                    d_in=d_in, n_blocks=bp["n_blocks"], d_main=bp["d_main"], d_hidden=bp["d_hidden"],
                    dropout_first=bp["dropout_first"], dropout_second=bp["dropout_second"], d_out=d_out)
            out.append({"depth": bp[depth_key], "lr": bp["lr"],
                        "params": sum(p.numel() for p in net.parameters())})
    return pd.DataFrame(out)


diag = {}
for name, entries, key in (("mlp", mlp, "n_layers"), ("resnet_cpu", resnet_cpu, "n_blocks"),
                           ("resnet", resnet, "n_blocks")):
    p = picks(entries, key)
    diag[name] = {"lr >= 6.3e-4": (p.lr >= 6.3e-4).mean(), "lr > 7e-4": (p.lr > 7e-4).mean(),
                  "lr <= 1.6e-5": (p.lr <= 1.6e-5).mean(), "depth 7-8": (p.depth >= 7).mean(),
                  "median params": p.params.median(),
                  **{f"depth {i}": int((p.depth == i).sum()) for i in range(1, 9)}}
diag = pd.DataFrame(diag)

hours = pd.Series({name: sum(e[d]["time"] for d in datasets) / 3600 for name, e in
                   (("mlp", mlp), ("resnet_cpu", resnet_cpu), ("resnet", resnet), ("random_forest", rf))})
median_min = pd.Series({name: np.median([e[d]["time"] for d in datasets]) / 60 for name, e in
                        (("mlp", mlp), ("resnet_cpu", resnet_cpu), ("resnet", resnet), ("random_forest", rf))})

primary.round(6).to_csv(f"{OUTPUT}.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
with open(f"{OUTPUT}.txt", "w") as f:
    print("Primary: mlp (a) against resnet_cpu (b); bootstrap CI over datasets, Wilcoxon raw p", file=f)
    print(primary.round(4).to_string(index=False), file=f)
    print(f"\nNoise floor, resnet_cpu minus resnet over {len(floor)} datasets: mean {floor.mean():+.4f}, "
          f"sd {floor.std():.4f}, median |diff| {floor.abs().median():.4f}, "
          f"90th pct |diff| {floor.abs().quantile(0.9):.4f}", file=f)
    print("\nSecondary (Holm over these two; ece/brier/gap p raw, descriptive):", file=f)
    print(secondary.round(4).T.to_string(), file=f)
    print("\nPicks over 4 outer folds x 131 datasets (descriptive):", file=f)
    print(diag.round(3).to_string(), file=f)
    print("\nHours over the 131 (resnet_cpu without the two pauses):", file=f)
    print(pd.DataFrame({"total h": hours, "median min/dataset": median_min}).round(2).to_string(), file=f)
print(open(f"{OUTPUT}.txt").read())
