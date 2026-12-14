from pathlib import Path; exec(open(Path(__file__).with_name('load.py')).read())
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
core=frame[frame.dataset.isin(cc)].copy()
core["sd"]=core[["prauc_split_1","prauc_split_2","prauc_split_3","prauc_split_4"]].std(axis=1,ddof=1)
sdm=core.groupby("dataset").sd.median()   # median over models
n=meta.loc[cc,"n_rows"]
bins=[(50,200),(200,500),(500,2000),(2000,10001)]
lab=["50-200","200-500","500-2000","over 2000"]
s=pd.read_csv("results/search_inner_all.csv"); t=s[(s.sampler=="tpe")&(s.trials==50)]
ds=t.groupby("dataset")[["search","outer","fresh"]].mean(); ds["ex"]=ds.search-ds.outer; ds["exf"]=ds.fresh-ds.outer
ds["n"]=meta.loc[ds.index,"n_rows"]
d=pd.read_csv("results/calibration_default_arm.csv")
x=d[(d.model=="catboost_default")&(d.variant=="raw_full")&(d.block==1)].set_index("dataset")
c=pd.read_csv("results/calibration_metrics.csv")
tun=c[(c.model=="CatBoost (Optuna)")&(c.variant=="raw")].set_index("dataset")
ll=c[(c.model=="CatBoost log loss (Optuna)")&(c.variant=="raw")].set_index("dataset")
rows=[]
for (lo,hi),l in zip(bins,lab):
    ds_in=[k for k in cc if lo<=n[k]<=hi and (lo==50 or n[k]>lo)]
    sub=pd.DataFrame({"tab":piv108["TabICL (GridSearch)"],"cb":piv108["CatBoost (Optuna)"]}).loc[ds_in]
    g=sub.tab-sub.cb
    pr_def=x.prauc.reindex(ds_in); dd=sub.cb-pr_def
    b_t=tun.brier.reindex(ds_in); b_l=ll.brier.reindex(ds_in)
    e=ds[(ds.n>=lo)&(ds.n<=hi)&((ds.n>lo)|(lo==50))]
    rows.append(dict(bin=l,n108=len(ds_in),n131=len(e),excess=e.ex.mean(),excess_med=e.ex.median(),fresh=e.exf.mean(),
        sd_med=sdm.loc[ds_in].median(),sd_mean=sdm.loc[ds_in].mean(),
        gain_mean=g.mean(),gain_med=g.median(),ahead=(g>0).sum(),
        tune_vs_def_mean=dd.mean(),tune_vs_def_med=dd.median(),
        br_t=b_t.mean(),br_ll=b_l.mean()))
R=pd.DataFrame(rows).set_index("bin"); pd.set_option("display.width",250); print(R.round(4).T)
R.to_csv(HERE / "size_table.csv")
