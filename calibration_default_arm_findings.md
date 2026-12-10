# Default-arm study: gates, deviations and raw findings (spec calibration_default_arm_plan.md, sha256 2a5604ab..., not pre-registered). The label B9 in the file headers of this study is unrelated to scripts/b9_*.py. The text for readers is the section in Findings_notes.md; where they differ the section wins.

Results: results/calibration_default_arm.{csv,txt}, results/calibration_p1_platt.csv. Binary primary: 41 datasets (c_min >= 50), Brier, Holm as in the spec; differences first minus second, negative is better.

## R1: why P1's Platt differs from ours (stored B8 scores)
- lr_prob_c1 (P1's code path: LogisticRegression C=1 on the predicted probability) minus platt: tuned +0.0235 [+0.0150, +0.0334], twins +0.0122 [+0.0089, +0.0157]; Holm p 3e-10 and 1e-9. P1's Platt is worse than ours on 40 of 41 datasets (tuned; 39 for twins).
- Split: S4 (L2 penalty C=1 vs none) +0.0203 tuned, +0.0091 twins; S3 (probability vs logit input) +0.0029 and +0.0025; S2 (no-penalty logit LR vs our Platt) +0.0004 and +0.0006, level in the +-0.002 sense. The loss is an interaction of the C=1 penalty and the probability input, and sits below 200 calibration rows (see the section).
- lr_prob_c1 minus raw_A: tuned +0.0010 [-0.0093, +0.0096], twins +0.0123 [+0.0088, +0.0158]: P1's Platt does not improve the twins.

## R2a: default-hyperparameter boosters (binary primary, calibrator minus raw_A, Holm over 8)
- catboost_default: isotonic +0.0045 (Holm 8.8e-05), venn_abers +0.0038 (0.00097), platt -0.0018 (0.067), beta -0.0016 (0.069). Rule: neither twin-like nor tuned-like. On all 52 binary: platt -0.0005, Holm p 1.
- xgboost+lgbm_default: isotonic -0.0125, venn_abers -0.0142, platt -0.0192, beta -0.0186, all Holm p < 0.002. Rule: tuned-like.

## R2b: nb and knn
- G1 (venn_abers - beta, log_loss_1e-3, nb+knn) -0.0145 [-0.0205, -0.0094], Holm 7.3e-08; G1 - G2 -0.0234, Holm 1.8e-12. On the three default boosters venn_abers - beta is +0.0088 (ahead on 0 of 41).

## Price of held-out rows (raw_A - raw_full, Brier)
default boosters: binary +0.0056 [+0.0036, +0.0082], multiclass +0.0119 [+0.0091, +0.0149].

## Predictions
- R1 T positive: held. S3 largest: not held; S4 is larger than S3 in both groups.
- R2a catboost twin-like: not held (neither). xgboost+lgbm tuned-like: held.
- R2b G1 and G1 - G2 negative: held.
- Floor sign change on datasets under 200 rows: not held as written (mean positive at both floors; the sign changes on 12 of 18 larger and 5 of 23 smaller datasets).

## Gates
G0, G1, G2 passed (bit-exact against B8), G3 12/12 tests, G4 passed after one audit fix (below): raw_full Brier/ECE max|diff| 6.7e-14, lr_prob_c1 vs Newton 1.3e-05.

## Deviations
- Not implemented: the check that the P1 statistic on the B8 csv reproduces the earlier like-for-like numbers.
- The report .txt has no header with gates, deviations or wall times, and no floor split by calibration-set size; those figures are recomputed from the csv in the section.
- report crashed once on a joblib pickling error (outer_labels is an lru_cache object, sent by reference to workers); labels are now computed in the parent. The audit first failed at 3.2e-08 because xgboost scores are float32 and the independent recomputation did not cast to float64 like the pipeline; fixed in the audit, tolerance unchanged. Neither fix touches a fit or a stored score.
