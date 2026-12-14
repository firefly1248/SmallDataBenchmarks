from pathlib import Path; exec(open(Path(__file__).with_name('load.py')).read())
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
c=pd.read_csv("results/calibration_metrics.csv"); c=c[c.variant=="raw"]
b=meta.loc[cc]; binary=[d for d in cc if b.loc[d,"n_classes"]==2]; multi=[d for d in cc if b.loc[d,"n_classes"]>2]
print("binary",len(binary),"multiclass",len(multi))
def get(model,metric,ds): return c[c.model==model].set_index("dataset")[metric].reindex(ds)
for name,ds in [("binary",binary),("multiclass",multi)]:
    for m in ["TabICL (GridSearch)","TabFM (zero-shot)"]:
        for metric in ["ece","brier"]:
            d=get(m,metric,ds)-get("CatBoost log loss (Optuna)",metric,ds)
            print(f"{name:10s} {m:22s} {metric:5s} diff {d.mean():+.4f} ahead(lower) {(d<0).sum()}/{len(d)} raw p {wilcoxon(d).pvalue:.2g}")
# softmax temperature / balance choice: from best_params
bp=pd.read_csv("results/best_params.csv"); print(bp.columns.tolist()[:12])
