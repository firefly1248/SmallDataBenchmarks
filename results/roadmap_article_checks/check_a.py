from pathlib import Path; exec(open(Path(__file__).with_name('load.py')).read())
import numpy as np, pandas as pd
rng=np.random.default_rng(0)
def boot(x,n=10000):
    x=np.asarray(x); m=[rng.choice(x,len(x)).mean() for _ in range(n)]
    return np.percentile(m,[2.5,97.5])
# ---- A. N1 glioma16 / <=500 subgroup
fs=pd.read_csv("results/feature_selection_arms.csv").set_index("dataset")
print("fs datasets",len(fs))
g=fs.loc["glioma16"]
for a in ["none","model","model_leaky"]:
    print(a, g[a], [round(g[f"fold{k}_{a}"],4) for k in range(4)])
fs["rows"]=meta.loc[fs.index,"n_rows"]
sm=fs[fs.rows<=500]; print("<=500 n",len(sm))
for name,sub in [("all<=500",sm),("excl glioma16",sm.drop("glioma16"))]:
    d=(sub["model"]-sub["none"]); print(name,len(sub),"model-none mean %.4f"%d.mean(), "boot",boot(d).round(4),"n+/-",(d>1e-9).sum(),(d<-1e-9).sum())
    d=(sub["filter"]-sub["none"]); print("  filter-none mean %.4f"%d.mean(), "boot",boot(d).round(4),(d>1e-9).sum(),(d<-1e-9).sum())
    d=(sub["model_leaky"]-sub["model"]); print("  leaky-model %.4f"%d.mean(),boot(d).round(4))
# ---- B. R-5 hook: 16 datasets <=200 rows in the 108
small=[d for d in cc if meta.loc[d,"n_rows"]<=200]; print("<=200 in 108:",len(small))
s=pd.read_csv("results/search_inner_all.csv"); t=s[(s.sampler=="tpe")&(s.trials==50)]
print(t.groupby("seed").dataset.nunique())
ds=t.groupby("dataset")[["search","outer","fresh"]].mean()
tab=piv108["TabICL (GridSearch)"]
cb=piv108["CatBoost (Optuna)"]
x=pd.DataFrame({"tabicl":tab,"cb":cb,"lgb_outer":ds.outer.reindex(cc),"lgb_search":ds.search.reindex(cc),"lgb_fresh":ds.fresh.reindex(cc)}).loc[small]
print(x.round(4)); print("missing",x.isna().sum().sum())
print("TabICL > lgb outer:",(x.tabicl>x.lgb_outer).sum(),"/",len(x))
print("TabICL > lgb search:",(x.tabicl>x.lgb_search).sum(),"/",len(x))
print("TabICL > lgb fresh:",(x.tabicl>x.lgb_fresh).sum(),"/",len(x))
print("mean tabicl-lgb_outer %.4f, tabicl-lgb_search %.4f, search-outer %.4f"%((x.tabicl-x.lgb_outer).mean(),(x.tabicl-x.lgb_search).mean(),(x.lgb_search-x.lgb_outer).mean()))
print("tabicl-cb mean %.4f"%((x.tabicl-x.cb).mean()))
# all 108 for reference
y=pd.DataFrame({"tabicl":tab,"lgb_outer":ds.outer.reindex(cc),"lgb_search":ds.search.reindex(cc)}).dropna()
print("108:",len(y),(y.tabicl>y.lgb_outer).sum(),(y.tabicl>y.lgb_search).sum())
