from pathlib import Path; exec(open(Path(__file__).with_name('load.py')).read())
import numpy as np, pandas as pd
rng=np.random.default_rng(1)
def boot(x,n=10000):
    x=np.asarray(x); m=[rng.choice(x,len(x)).mean() for _ in range(n)]
    return np.percentile(m,[2.5,97.5]).round(4)
# ---- C. split-seed study
sp=pd.read_csv("results/split_seeds.csv")
pv=sp.pivot_table(index=["dataset","split_seed"],columns="model",values="prauc")
pv["diff"]=pv.tabicl-pv.catboost
g=pv["diff"].unstack("split_seed")
g["n_rows"]=meta.loc[g.index,"n_rows"]
g["sd"]=g[[0,1,2]].std(axis=1,ddof=1); g["rng"]=g[[0,1,2]].max(axis=1)-g[[0,1,2]].min(axis=1)
g["flip"]=(np.sign(g[[0,1,2]]).nunique(axis=1)>1)
for name,sub in [("all30",g),("<=500",g[g.n_rows<=500]),(">500",g[g.n_rows>500])]:
    print(name,len(sub),"median SD %.4f"%sub.sd.median(),"mean SD %.4f"%sub.sd.mean(),"median range %.4f"%sub.rng.median(),"90th range %.4f"%sub.rng.quantile(.9),"max range %.4f"%sub.rng.max(),"flips",sub.flip.sum())
# how many datasets have mean |diff| < 0.02 and flip?
g["mean"]=g[[0,1,2]].mean(axis=1)
print("share of datasets where |single-seed diff - 3-seed mean|>0.02:", ((g[[0,1,2]].sub(g["mean"],axis=0)).abs()>0.02).values.mean().round(3))
print("<=500 same:", ((g[g.n_rows<=500][[0,1,2]].sub(g[g.n_rows<=500]["mean"],axis=0)).abs()>0.02).values.mean().round(3))
cbs=pv.catboost.unstack("split_seed"); cbs["sd"]=cbs[[0,1,2]].std(axis=1,ddof=1); cbs["n_rows"]=meta.loc[cbs.index,"n_rows"]
print("catboost SD <=500 median %.4f; all %.4f"%(cbs[cbs.n_rows<=500].sd.median(),cbs.sd.median()))
# per-seed mean gap <=500
print((g[g.n_rows<=500][[0,1,2]].mean()).round(4).tolist())
# ---- D. post-release
pr=pd.read_csv("results/post_release.csv"); print(pr.model.unique(), pr.dataset.nunique())
pp=pr.pivot(index="dataset",columns="model",values="prauc")
print(pp.columns.tolist())
cbcol=[c for c in pp.columns if 'cat' in c][0]
for m in pp.columns:
    if m==cbcol: continue
    d=(pp[m]-pp[cbcol]).dropna()
    print(m,len(d),"mean %.4f"%d.mean(),boot(d),"med %.4f"%d.median(),(d>0).sum(),(d<0).sum())
# main pool gaps vs CatBoost on 108: model mean gap
names={"tabicl":"TabICL (GridSearch)","tabpfn3":"TabPFN-3 (GridSearch)","tabfm":"TabFM (zero-shot)","tabpfn35":"TabPFN-3.5 (GridSearch)"}
for k,v in names.items():
    if k in pp.columns:
        dm=(piv108[v]-piv108["CatBoost (Optuna)"]).mean(); dp=(pp[k]-pp[cbcol]).mean()
        print(k,"main gap %.4f post gap %.4f ratio %.2f"%(dm,dp,dp/dm))
