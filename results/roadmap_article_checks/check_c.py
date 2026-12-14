from pathlib import Path; exec(open(Path(__file__).with_name('load.py')).read())
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
rng=np.random.default_rng(2)
def boot(x,n=10000):
    x=np.asarray(x); m=[rng.choice(x,len(x)).mean() for _ in range(n)]
    return np.percentile(m,[2.5,97.5]).round(4)
d=pd.read_csv("results/calibration_default_arm.csv")
x=d[(d.model=="catboost_default")&(d.variant=="raw_full")&(d.block==1)].set_index("dataset")
c=pd.read_csv("results/calibration_metrics.csv")
t=c[(c.model=="CatBoost (Optuna)")&(c.variant=="raw")].set_index("dataset")
l=c[(c.model=="CatBoost log loss (Optuna)")&(c.variant=="raw")].set_index("dataset")
df=pd.DataFrame({"n":meta.loc[cc,"n_rows"],
 "pr_def":x.prauc.reindex(cc),"pr_tuned":piv108["CatBoost (Optuna)"],
 "br_def":x.brier.reindex(cc),"br_tuned":t.brier.reindex(cc),"br_ll":l.brier.reindex(cc),
 "ece_def":x.ece.reindex(cc),"ece_tuned":t.ece.reindex(cc),"ece_ll":l.ece.reindex(cc),
 "pr_tab":piv108["TabICL (GridSearch)"]})
print(df.isna().sum().to_dict())
def rep(sub,name):
    dd=sub.pr_tuned-sub.pr_def
    print(f"{name} n={len(sub)} tuned-default PRAUC mean {dd.mean():+.4f} {boot(dd)} median {dd.median():+.4f} ahead {(dd>0).sum()} behind {(dd<0).sum()} p {wilcoxon(dd).pvalue:.3f}")
    print(f"   Brier tuned {sub.br_tuned.mean():.3f} default {sub.br_def.mean():.3f} logloss-tuned {sub.br_ll.mean():.3f}; ECE tuned {sub.ece_tuned.mean():.4f} default {sub.ece_def.mean():.4f} ll {sub.ece_ll.mean():.4f}")
    e=sub.pr_tab-sub.pr_def; e2=sub.pr_tab-sub.pr_tuned
    print(f"   TabICL-default mean {e.mean():+.4f} median {e.median():+.4f} ahead {(e>0).sum()}/{len(sub)} ; TabICL-tuned mean {e2.mean():+.4f} median {e2.median():+.4f}")
rep(df,"all108")
rep(df[df.n<=500],"<=500")
rep(df[df.n<=200],"<=200")
rep(df[(df.n>200)&(df.n<=500)],"200-500")
rep(df[(df.n>500)&(df.n<=2000)],"500-2000")
rep(df[df.n>2000],">2000")
# brier/ECE: default vs log-loss tuned, <=500
s=df[df.n<=500]
print("<=500 Brier default-lltuned", (s.br_def-s.br_ll).mean().round(4), "ahead (ll better)",((s.br_def-s.br_ll)>0).sum(), "ECE", (s.ece_def-s.ece_ll).mean().round(4))
