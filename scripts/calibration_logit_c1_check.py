"""Side check for the default-arm section: the order of the penalty and the input scale in P1-style Platt.

Refits the variants of calibration_default_arm R1 on the stored B8 scores and adds C=1 on the logit
(`lr_logit_c1`), which R1 does not have. Binary primary datasets (c_min >= 50); tuned boosters and
the CatBoost twin. Brier, mean over datasets; also median fitted slopes.
Usage: nice .venv/bin/python -m scripts.calibration_logit_c1_check > results/calibration_logit_c1_check.txt
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
R = "results/"
FLOOR = 1e-12
MODELS = ("catboost", "xgboost", "lgbm", "catboost_logloss")


def logit(s):
    s = np.clip(s, FLOOR, 1 - FLOOR)
    return np.log(s / (1 - s))


def fit(feat, pen, s, y, s_test):
    lr = LogisticRegression(random_state=0, penalty=pen, max_iter=100 if pen else 1000).fit(feat(s)[:, None], y)
    return lr.predict_proba(feat(s_test)[:, None])[:, 1], float(lr.coef_[0, 0])


VARIANTS = {"prob_c1": (lambda s: s, "l2"), "prob_nopen": (lambda s: s, None),
            "logit_nopen": (logit, None), "logit_c1": (logit, "l2")}


def one_model(model, primary):
    ck = joblib.load(R + f"ckpt/strict-split/{model}.joblib")
    stored = joblib.load(R + f"ckpt/{model}.joblib")
    rows = []
    for d in primary:
        y = np.concatenate(stored[d]["labels"])
        for b in (1, 2):
            for q in range(4):
                e = ck[d][(b, q)]
                out = {v: [] for v in VARIANTS}
                slope = {v: [] for v in VARIANTS}
                for f in range(4):
                    s = e["C_scores"][f][:, 1].astype(np.float64)
                    s_test = e["test_scores"][f][:, 1].astype(np.float64)
                    for v, (feat, pen) in VARIANTS.items():
                        p, c = fit(feat, pen, s, e["C_labels"][f], s_test)
                        out[v].append(p)
                        slope[v].append(c)
                rows.append(dict(dataset=d, **{v: float(np.mean(2 * (np.concatenate(out[v]) - y) ** 2)) for v in VARIANTS},
                                 **{"slope_" + v: float(np.median(slope[v])) for v in VARIANTS}))
    return pd.DataFrame(rows).groupby("dataset").mean()


def main():
    profile = pd.read_csv(R + "ckpt/strict-split/profile.csv").set_index("dataset")
    primary = list(profile[(profile.c_min >= 50) & (profile.task == "binary")].index)
    per = {m: one_model(m, primary) for m in MODELS}
    groups = {"tuned (mean of catboost, xgboost, lgbm)": sum(per[m] for m in MODELS[:3]) / 3,
              "twin (catboost_logloss)": per["catboost_logloss"]}
    strata = {"all": primary, "c_min < 200": [d for d in primary if profile.c_min[d] < 200],
              "c_min >= 200": [d for d in primary if profile.c_min[d] >= 200]}
    for g, x in groups.items():
        print(g)
        for lab, ds in strata.items():
            z = x.loc[ds]
            print(f"  {lab:13s} n {len(ds):2d}  penalty on score {(z.prob_c1 - z.prob_nopen).mean():+.4f}  "
                  f"input without penalty {(z.prob_nopen - z.logit_nopen).mean():+.4f}  "
                  f"penalty on logit {(z.logit_c1 - z.logit_nopen).mean():+.4f}  "
                  f"input under penalty {(z.prob_c1 - z.logit_c1).mean():+.4f}  "
                  f"total {(z.prob_c1 - z.logit_nopen).mean():+.4f}  "
                  f"median slopes prob_c1 {z.slope_prob_c1.median():.2f} prob_nopen {z.slope_prob_nopen.median():.2f} "
                  f"logit_c1 {z.slope_logit_c1.median():.2f} logit_nopen {z.slope_logit_nopen.median():.2f}")


if __name__ == "__main__":
    main()
