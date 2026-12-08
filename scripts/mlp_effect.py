"""The MLP against ResNet, Random Forest, CatBoost and Logistic Regression
(mlp_calibration_plan.md, A5).

Holm family of four, named here: MLP against the stored ResNet, Random Forest, CatBoost
and Logistic Regression, over the 131 non-duplicate datasets the MLP scores. It is separate
from the DL post's seven tests on the 108 and from the family of two in
scripts/mlp_vs_resnet.py. The 108-dataset repeat, the calibration p-values and every
breakdown are descriptive.

Writes results/mlp_effect.csv (one row per comparison and population) and
results/mlp_effect.txt.

Usage: uv run python -m scripts.mlp_effect
"""
import joblib
import numpy as np
import pandas as pd

from benchmark.calibration import expected_calibration_error, isotonic_calibrate, venn_abers_calibrate
from benchmark.checkpoints import ckpt_path
from benchmark.results import CALIBRATION_POPULATION, CALIBRATION_REPAIRS, compare

OUTPUT = "results/mlp_effect"
KEYS = ("mlp", "resnet", "resnet_cpu", "random_forest", "catboost", "logreg", "tabnet")
# Two manual SIGSTOP pauses of the resnet_cpu run (~/.sdb-runs/manual_pause.log), as in
# scripts/mlp_vs_resnet.py: ResNet in the MLP's execution mode, for a like-for-like time.
PAUSES = {"walking-activity": 1796630182 - 1796623560, "waveform-v1": 1796633876 - 1796633031}
BASES = {"ResNet": "resnet", "Random Forest": "random_forest", "CatBoost": "catboost",
         "Logistic Regression": "logreg"}

ckpt = {k: joblib.load(ckpt_path(k)) for k in KEYS}
ckpt["resnet_cpu"] = {d: e | {"time": e["time"] - PAUSES.get(d, 0)} for d, e in ckpt["resnet_cpu"].items()}
datasets = sorted(ckpt["mlp"])
calibration = sorted(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
meta = pd.read_csv("results/datasets.csv").set_index("dataset").loc[datasets]


def on(ds):
    return {k: {d: e[d] for d in ds if d in e} for k, e in ckpt.items()}


c131, c108 = on(datasets), on(calibration)
out = []

# Q1 anchors: the published ResNet against Random Forest numbers come back first.
for ds, c, expect in ((datasets, c131, (0.8193, 0.8320, 58, 70, 0.0523)),
                      (calibration, c108, (0.8211, 0.8325, 44, 62, 0.026))):
    a, _ = compare({"resnet vs rf": (c["resnet"], c["random_forest"])}, set(calibration))
    got = (round(a.prauc_variant[0], 4), round(a.prauc_base[0], 4), a.ahead[0], a.behind[0],
           round(a.p_raw[0], 4 if len(ds) == 131 else 3))
    assert got == expect, f"anchor on {len(ds)} datasets: {got} != {expect}"
    out.append(f"Anchor on {len(ds)}: ResNet {got[0]} vs Random Forest {got[1]}, {got[2]} ahead, "
               f"{got[3]} behind, raw p {got[4]} (as published)")

pairs = lambda c: {f"MLP vs {name}": (c["mlp"], c[key]) for name, key in BASES.items()}
family, diffs = compare(pairs(c131), set(calibration))
repeat, _ = compare(pairs(c108), set(calibration))
family["population"], repeat["population"] = "131 (Holm family of four)", "108 (descriptive)"
repeat["p_holm"] = np.nan
table = pd.concat([family, repeat])
table.round(6).to_csv(f"{OUTPUT}.csv", index=False)

cols = ["comparison", "datasets", "prauc_variant", "prauc_base", "ahead", "behind", "p_raw", "p_holm"]
out.append("\nPR AUC, MLP (variant) against each base; 131: Holm over the four, 108: raw p only")
for name, t in (("131", family), ("108", repeat)):
    out.append(f"-- {name}\n{t[cols].round(4).to_string(index=False)}")

means = pd.DataFrame({k: {name: np.mean([np.mean(c[k][d]["scores"]) for d in ds])
                          for name, ds, c in (("131", datasets, c131), ("108", calibration, c108))}
                      for k in KEYS})
out.append(f"\nMean PR AUC:\n{means.round(4).to_string()}")

hours = pd.DataFrame({k: {"total h": sum(c131[k][d]["time"] for d in datasets) / 3600,
                          "median min": np.median([c131[k][d]["time"] for d in datasets]) / 60}
                      for k in KEYS}).T
hours["x Random Forest"] = hours["total h"] / hours.loc["random_forest", "total h"]
hours["x ResNet"] = hours["total h"] / hours.loc["resnet", "total h"]
out.append(f"\nHours over the 131 (stored wall-clock time):\n{hours.round(2).to_string()}")

r = family.set_index("comparison").loc["MLP vs ResNet"]
out.append(f"\nCalibration on the 108, MLP against ResNet (raw p, descriptive): "
           f"ECE {r.ece_variant:.4f} vs {r.ece_base:.4f} (p {r.ece_p:.2g}), "
           f"Brier {r.brier_variant:.4f} vs {r.brier_base:.4f} (p {r.brier_p:.2g}), "
           f"|gap| {r.gap_variant:.4f} vs {r.gap_base:.4f} (p {r.gap_p:.2g})")
ece = {"raw": [], "isotonic": [], "venn_abers": []}
for d in calibration:
    e = c108["mlp"][d]
    folds = list(zip(e["preds"], e["labels"]))
    y = np.concatenate(e["labels"])
    for variant, probs in (("raw", e["preds"]), ("isotonic", isotonic_calibrate(folds)),
                           ("venn_abers", venn_abers_calibrate(folds))):
        ece[variant].append(expected_calibration_error(y, np.vstack(probs)))
published = pd.read_csv(CALIBRATION_REPAIRS)
resnet = published[published.model == "ResNet (Optuna)"].groupby("variant").ece.mean()
out.append("MLP ECE raw / isotonic / Venn-ABERS: " + " / ".join(f"{np.mean(v):.4f}" for v in ece.values())
           + "; ResNet (published table): " + " / ".join(f"{resnet[v]:.4f}" for v in ece))

out.append("\nDescriptive breakdowns over the 131 (mean PR AUC difference, datasets):")
groups = {"binary": meta.n_classes == 2, "3+ classes": meta.n_classes > 2}
terciles = pd.qcut(meta.n_rows, 3, labels=["rows low", "rows mid", "rows high"])
groups |= {f"{t} ({int(meta.n_rows[terciles == t].min())}-{int(meta.n_rows[terciles == t].max())})":
           terciles == t for t in terciles.cat.categories}
for name, mask in groups.items():
    ds = mask[mask].index
    out.append(f"  {name:28s} n={len(ds):3d}  MLP - RF {diffs['MLP vs Random Forest'][ds].mean():+.4f}"
               f"  MLP - ResNet {diffs['MLP vs ResNet'][ds].mean():+.4f}")

depth = pd.DataFrame({
    "mlp n_layers": pd.Series([bp["n_layers"] for d in datasets for bp in c131["mlp"][d]["best_params"]]).value_counts(),
    "resnet n_blocks": pd.Series([bp["n_blocks"] for d in datasets for bp in c131["resnet"][d]["best_params"]]).value_counts(),
}).sort_index().fillna(0).astype(int)
out.append(f"\nTuned depth, counts over 4 outer folds x 131:\n{depth.to_string()}")
for k in ("mlp", "resnet"):
    lr = np.array([bp["lr"] for d in datasets for bp in c131[k][d]["best_params"]])
    out.append(f"Share of tuned lr above 7e-4, {k}: {(lr > 7e-4).mean():.3f}")

rf = diffs["MLP vs Random Forest"]
out.append(f"\nMLP ahead of Random Forest by more than 0.02 ({(rf > 0.02).sum()}): "
           + ", ".join(f"{d} {v:+.3f}" for d, v in rf[rf > 0.02].sort_values(ascending=False).items()))
out.append(f"Random Forest ahead by more than 0.02 ({(rf < -0.02).sum()}): "
           + ", ".join(f"{d} {v:+.3f}" for d, v in rf[rf < -0.02].sort_values().items()))

text = "\n".join(out)
with open(f"{OUTPUT}.txt", "w") as f:
    f.write(text + "\n")
print(text)
