"""mlp_lr1e-2 against mlp: does the lr bound of 1e-3 hold the MLP back?

The 76 datasets where mlp picked lr >= 6.3e-4 in at least one outer fold. One test
(Wilcoxon over datasets, paired bootstrap CI of the mean difference); calibration on
the calibration datasets among the 76 is descriptive.

Writes results/mlp_lr_effect.txt.

Usage: uv run python -m scripts.mlp_lr_effect
"""
import joblib
import numpy as np
import pandas as pd

from benchmark.checkpoints import ckpt_path
from benchmark.results import CALIBRATION_POPULATION, compare

OUTPUT = "results/mlp_lr_effect"
N_BOOT = 10_000
# The power guard froze the run for 663 s (~/.sdb-runs/power_guard.log, 2026-12-07 21:19-21:30).
GUARD_PAUSE_H = 663 / 3600

lr2 = joblib.load(ckpt_path("mlp_lr1e-2"))
mlp = {d: e for d, e in joblib.load(ckpt_path("mlp")).items() if d in lr2}
calibration = set(pd.read_csv(CALIBRATION_POPULATION)["dataset"])
out = []

table, diffs = compare({"mlp_lr1e-2 vs mlp": (lr2, mlp)}, calibration)
r, d = table.iloc[0], diffs["mlp_lr1e-2 vs mlp"].to_numpy()
rng = np.random.default_rng(0)
lo, hi = np.percentile(d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1), [2.5, 97.5])
out.append(f"PR AUC over the {r.datasets}: {r.prauc_variant:.4f} vs {r.prauc_base:.4f}  diff {d.mean():+.4f} "
           f"[{lo:+.4f}, {hi:+.4f}]  median {np.median(d):+.4f}  ahead {r.ahead} behind {r.behind}  p {r.p_raw:.2g}")
out.append(f"Hours: mlp_lr1e-2 {r.hours_variant - GUARD_PAUSE_H:.2f} (less the guard pause), mlp {r.hours_base:.2f}")
out.append(f"Calibration on the {len(calibration & set(lr2))} calibration datasets among them (descriptive): "
           f"ECE {r.ece_variant:.4f} vs {r.ece_base:.4f}, Brier {r.brier_variant:.4f} vs {r.brier_base:.4f}")

# Picked lr per outer fold; above 1e-3 is out of mlp's reach.
picked = pd.DataFrame([{"dataset": ds, "lr2": a["lr"], "mlp": b["lr"]}
                       for ds in lr2 for a, b in zip(lr2[ds]["best_params"], mlp[ds]["best_params"])])
above = picked.groupby("dataset").lr2.apply(lambda s: (s > 1e-3).sum())
out.append(f"\nPicked lr over {len(picked)} outer folds, quartiles: mlp_lr1e-2 "
           + " / ".join(f"{q:.2g}" for q in picked.lr2.quantile([.25, .5, .75]))
           + ", mlp " + " / ".join(f"{q:.2g}" for q in picked.mlp.quantile([.25, .5, .75])))
out.append(f"Folds where mlp_lr1e-2 picked lr > 1e-3: {(picked.lr2 > 1e-3).sum()} of {len(picked)}")
diff = diffs["mlp_lr1e-2 vs mlp"]
out.append("By the number of folds with lr > 1e-3 (mean PR AUC difference):")
for k, g in diff.groupby(above.loc[diff.index]):
    out.append(f"  {k} of 4: {len(g):3d} datasets  {g.mean():+.4f}  ahead {(g > 0).sum()} behind {(g < 0).sum()}")
out.append("Largest differences: " + ", ".join(f"{ds} {v:+.4f}" for ds, v in
                                               diff.reindex(diff.abs().sort_values(ascending=False).index)[:6].items()))

text = "\n".join(out)
with open(f"{OUTPUT}.txt", "w") as f:
    f.write(text + "\n")
print(text)
