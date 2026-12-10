# B9: the Manokhin protocol on our datasets (R1 stored scores, R2 default models)

Spec v2 for the benchmark agent. Repo root, untracked until the owner approves a commit. No new datasets: every run uses the 108 datasets of `results/calibration_datasets.csv` and the B8 population. Inputs are B8's outputs and code: `scripts/calibration_strict_split.py` (92e0b39 plus the uncommitted float64 cast) and `results/calibration_strict_split.csv`; the report header records the sha256 of both and of this file. Read `calibration_strict_split_plan.md` first; this file only states what differs.

Specified before the run, not pre-registered: P1-style Platt on CatBoost and its log-loss twin was seen beforehand (Brier minus `raw_A`: +0.0024 and +0.0130).

## 0. Questions

Manokhin and Gronhaug (P1: arXiv 2601.19944, P2: PMLR 329:378-381, P3: arXiv 2605.03816) report weaker Platt, stronger Venn-ABERS and better-calibrated boosters than B8. Five explanations remain open:

- H1: P1's Platt is sklearn `LogisticRegression` (C=1, L2) on the positive-class score itself, not on its logit.
- H2: P1's pooled Venn-ABERS lead comes from badly calibrated models (KNN, naive Bayes), not from boosters.
- H3: sklearn's log loss clips at 2.2e-16 (36 nats per exact-zero error); isotonic can emit exact 0 and 1.
- H5: P1's uncalibrated baseline trains on 80 % of the data, its calibrated arms on 64 %.
- D8: P1's boosters are default-hyperparameter; ours are tuned (the twins on log loss).

| Run | Question | Decides |
|---|---|---|
| R1 | How much of P1's weak Platt comes from its form rather than from the held-out rows? Do the log-loss floors change isotonic's verdict? | H1 against H5; H3 on stored scores |
| R2a | Do default-hyperparameter boosters behave like our tuned boosters or like our twins? | D8 |
| R2b | With KNN and naive Bayes in the pool, does Venn-ABERS lead? | H2 |

Not to be redone: P1's Platt is `LogisticRegression(random_state)` on the (n,1) score; its log loss is sklearn's default, which clips at the dtype's eps (2.2e-16 for float64, 1.2e-7 for float32, which is what XGBoost emits).

## 1. Operating rules

1. Unattended, as B8 section 1 rules 1, 4, 5, 6, 8, 9, 10, with one change: **no commits and no pushes.** Everything stays untracked until the owner approves a specific commit. Run order: unit tests, G0, R1, G1, G2, `--time`, binary datasets, multiclass datasets, report, G4. Check `ps` before each launch (power guard running; no other compute job).
2. One compute job at a time; no edits to `benchmark/`, `scripts/calibration_strict_split.py` or `config.py` while a job runs. New code goes into new files only. Kill by PID, never by pattern. The new script never calls B8's `exclude()` and never writes under `results/ckpt/strict-split/`.
3. Published numbers do not move. Nothing here writes `optuna_models.joblib`, `best_params.csv` or any committed CSV.
4. "Class scores" for `predict_proba` output.
5. Every contrast below is run and reported whatever it shows. Deviations are dated lines under "Deviations" in the report. The sha256 of this file is written to `results/ckpt/default-arm/spec.sha256` before the first fit and checked at `--report`.

## 2. R1: P1-style Platt and log-loss floors on stored scores

Input: `results/ckpt/strict-split/<model>.joblib` for the eight B8 models, blocks 1 and 2 (`C_scores`, `C_labels`, `test_scores`: per outer fold, split q); `labels` and `preds` (`raw_full`) from `ckpt_path(model)`. Binary datasets: primary 41 (c_min >= 50, median |C| 187), sensitivity all 52. Scores are cast to float64 before every fit. Multiclass is out of scope (P1 is binary).

Variants fitted on C and applied to the same A-model's test scores (positive-class score `s`; the two output columns are `[1-p, p]`):

| Variant | Feature | Fit |
|---|---|---|
| `lr_prob_c1` | `s` | P1's: `LogisticRegression(random_state=RANDOM_STATE)`, L2, C=1, lbfgs, max_iter 100, on an (n,1) matrix, `predict_proba[:, 1]` |
| `lr_prob_nopen` | `s` | `penalty=None`, max_iter 1000 |
| `lr_logit_nopen` | logit of `s` clipped at the repo's `FLOOR` (1e-12) | `penalty=None`, max_iter 1000 |
| `isotonic_p1` | `s` | `IsotonicRegression(out_of_bounds="clip")`, no normalisation, so exact 0 and 1 can occur (P1's isotonic) |

Per fit record: converged (no ConvergenceWarning) and separable (C scores perfectly separate the classes; `penalty=None` is then ill-posed and the result depends on the solver's stopping). Report the count per model.

Reference rows recomputed from the checkpoint: `raw_A`, `isotonic`, `platt`, `beta`, `raw_full`. Metrics: `brier`, `ece`, `log_loss_1e-3`, `log_loss` (1e-6), `log_loss_1e-12`, `log_loss_eps` (floor `np.finfo(np.float64).eps`, own function on float64; sklearn's `log_loss` takes no `eps` and clips by dtype).

Family F, `brier`, primary population, per-dataset mean over the tuned boosters (`catboost`, `xgboost`, `lgbm`) and over their twins (`*_logloss`), Holm over 8:

- S2 `lr_logit_nopen` minus `platt` (smoothing, slope bound, solver);
- S3 `lr_prob_nopen` minus `lr_logit_nopen` (input space);
- S4 `lr_prob_c1` minus `lr_prob_nopen` (penalty);
- T `lr_prob_c1` minus `platt` (the total; S2 + S3 + S4).

Test and effect as B8 section 5 (Wilcoxon over datasets, bootstrap interval, Hodges-Lehmann, "level" is the whole interval inside +-0.002). "Level" is defined for Brier only; log-loss contrasts are reported with intervals and no level verdict.

Descriptive: the same on `log_loss_1e-3` and `log_loss_eps`; the H1/H5 split on the same datasets, (`lr_prob_c1` minus `raw_A`) plus (`raw_A` minus `raw_full`) equals (`lr_prob_c1` minus `raw_full`); S4 by |C| stratum (c_min below 200, 200 and above), since C=1 shrinks more on fewer rows; S2 to S4 on datasets with no separable cell; all eight models separately; the share of datasets where each variant is worse than `raw_A`; P1's statistic (section 6). Floors: for `isotonic` and `isotonic_p1`, (variant minus `raw_A`) at floors 1e-3, 1e-6, 1e-12 and eps, tuned boosters, twins, `random_forest`, `svc`, split by |C| stratum, and the number of runs where the sign differs between 1e-3 and eps.

Output `results/calibration_p1_platt.csv` and a section of the report.

## 3. R2: default-hyperparameter arm

Seven models (keys `*_default`), library defaults and no tuning, no class weights:

| Model | Definition | Fits at once, threads |
|---|---|---|
| `catboost` | `CatBoostNativeWrapper(cat_cols, prior_start=False, loss_function, random_state, verbose=0, thread_count)`, no `bootstrap_type`: CatBoost's own defaults (not `build_catboost`, which forces Bernoulli) | 4, 3 |
| `xgboost` | `build_xgboost({})` | 16, 1 |
| `lgbm` | `build_lgbm({})` (`subsample_freq=1` is inert at subsample 1) | 16, 1 |
| `hgb` | `build_hgb({})` (single-threaded by construction) | 16, none |
| `random_forest` | `build_forest({})` | 4, 3 |
| `knn` | the `svc` grid estimator's preprocessing (target encoder, mean imputer, scaler), then `KNeighborsClassifier(5)` | 16, none |
| `nb` | same preprocessing, then `GaussianNB()` | 16, none |

The header records: `get_all_params()` of one binary and one multiclass CatBoost fit; the knn and nb pipelines; the target encoder is fit in-sample and on multiclass treats the class index as numeric (as the repo's `svc`); knn scores take at most six values and nb scores are largely exact 0/1 (record the share on three datasets); P1 feeds knn and nb unscaled features. Tuned LightGBM has `class_weight="balanced"` in every stored configuration and the default does not, so for `lgbm` "default against tuned" mixes selection with weights: report `lgbm` separately.

Layout: B8 section 2 (`split_indices` over each outer training part T_f, blocks 1 and 2 only). `raw_full` is a fit of the default model on all of T_f, once per (dataset, outer fold), shared by both blocks. Fits: 7 models x 108 datasets x 4 folds x (2 blocks x 4 splits + 1) = 27,216. Test labels come from the outer split, asserted against the stored labels of `random_forest` on the gate datasets.

Calibrators: the repo's five (`FITS`: isotonic, venn_abers, platt, temperature, beta) on every dataset; on binary also `lr_prob_c1`, `lr_prob_nopen`, `lr_logit_nopen`, `isotonic_p1`. Metrics as B8 `FULL` plus `log_loss_1e-12` and `log_loss_eps`. No size sweep, no controls, no reliability tables, no bagged or crossfit variants.

New code: its own fit job, fit cell, cell evaluator and run loop. Imported from the B8 module: `split_indices`, `population`, `evaluate`, `FITS`, `honest_fit`, `contrast_test`, `holm_family`, `Frame`. Checkpoints `results/ckpt/default-arm/<model>.joblib`: per dataset, `(block, q)` entries as in B8 (without `A_scores`) and a `"full"` entry with the test scores per outer fold; atomic writes, resume per (dataset, block); failed cells (3 attempts) go to `results/ckpt/default-arm/excluded.json`.

Order: the 52 binary datasets for all seven models, cheapest model first (`nb`, `knn`, `hgb`, `random_forest`, `lgbm`, `xgboost`, `catboost`), then the 56 multiclass datasets. Every test below is binary, so the report can run after the binary pass; multiclass is descriptive. Cap 12 h wall; complete datasets only.

Cost gate: `--time` runs ten datasets (B8's `timing_datasets`), all seven models, one block with its full fits, and projects each model onto the 108 by the ratio of B8's stored `catboost` block time over all 108 to the same over the ten. Continue if the projected total is within 5 h; above that run the binary pass only and say so.

## 4. Tests (R2)

Population and aggregation as B8: primary c_min >= 50 (41 binary), per-dataset mean over the models of the group, blocks 1 and 2, one test over datasets.

- Family D, `brier`, Holm over 8: two groups, `catboost_default` alone and the mean of `xgboost_default` and `lgbm_default`, times four calibrators (isotonic, venn_abers, platt, beta), calibrator minus `raw_A`. "Twin-like": platt minus `raw_A` is level and isotonic minus `raw_A` is positive. "Tuned-like": platt minus `raw_A` is negative with Holm p < 0.05.
- Family G, `log_loss_1e-3`, Holm over 2: G1 = (venn_abers minus beta) over the mean of `nb_default` and `knn_default`; G1 minus G2 paired over datasets, with G2 the same quantity over the three default boosters. H2 is the interaction, so G2 alone is descriptive.

Descriptive, each under a header saying so: G2 alone; `nb` and `knn` separately; G on `log_loss_eps` and `brier`; the default-minus-tuned and default-minus-twin difference of (calibrator minus `raw_A`) per booster for platt and beta, with a paired bootstrap interval; `raw_A` minus `raw_full` on default boosters, binary and multiclass, next to B8's three-booster values (tuned +0.0060 / +0.0086, twins +0.0040 / +0.0074); on `catboost_default` the H1/H5 split on `brier` and `log_loss_eps`; `lr_*` and `isotonic_p1` variants against `platt` on every default model; raw `ece` and `brier_rel` per default model; P1's statistic (section 6) per model and calibrator, pooled with and without `nb` and `knn`; all 52 binary as sensitivity; multiclass separately.

## 5. Predictions (specified before the runs, to be scored after)

- R1: T is positive on both groups; S3 is the largest of S2 to S4. H1 is falsified if T is level in both groups.
- R2a: `catboost_default` is twin-like; the `xgboost_default` and `lgbm_default` mean is tuned-like.
- R2b: G1 is negative and G1 minus G2 is negative, each with Holm p < 0.05.
- Floors: for tuned boosters (isotonic minus `raw_A`) changes sign between the 1e-3 and eps floors on the c_min < 200 stratum (the stored B8 values are -0.0071 at 1e-3 and +0.0628 at 1e-6).

## 6. P1's statistic and the report

Per (model, dataset, block, split) cell, binary, primary population, on `brier` and `log_loss_eps`: d = calibrated minus baseline, treated as 0 when |d| < 1e-12; relative change 100 * d / baseline; cells whose baseline is below 1e-12 are dropped (P1's rule, the main statistic). Sensitivity: also drop baselines below 0.01 (our rule; our Brier sums both classes, twice P1's scale), and say how many cells go. "Improved" is d < 0 over the retained cells. Report mean, median and share improved per calibrator, against `raw_A` and against `raw_full`. P1's unit is one outer fold; ours pools the four outer folds. Never place it next to absolute differences without saying the two can rank calibrators differently.

Outputs: `scripts/calibration_default_arm.py` (modes `--r1`, `--time`, `--run`, `--report`), `tests/test_calibration_default_arm.py`, `results/calibration_p1_platt.csv`, `results/calibration_default_arm.csv`, `results/calibration_default_arm.txt` (header: sha256 of this file, of the B8 script and of the B8 csv, populations and counts, exclusions, deviations, gate results, wall times). A draft results section goes to `calibration_default_arm_findings.md` (untracked), not into `Findings_notes.md`, which holds B8's uncommitted section.

## 7. Gates and tests

- G0 (R1): `raw_A`, `platt` and `raw_full` rows recomputed from the checkpoints reproduce the B8 CSV for 20 random cells to 1e-9; `lr_prob_c1` reproduces P1's code path (an (n,1) matrix, `predict_proba[:, 1]`) on a synthetic miscalibrated scorer to 1e-12 and an independent Newton solve of the same objective to 1e-4 (lbfgs's tolerance); P1's statistic, run on the B8 CSV, reproduces the like-for-like numbers of the comparison draft (for example, our PR-AUC boosters, Platt: -10.0 % mean, 76 % improved; state the metric used). A mismatch is a deviation, not a stop.
- G1 (R2): every default builder fits twice on three datasets (one binary, one multiclass, one with categorical columns) with max absolute difference below 1e-12, and passes the class-coverage rule of B8.
- G2 (R2): the new fit path with the stored tuned `best_params` of `random_forest`, `xgboost` and `catboost` reproduces B8's `raw_A` test scores on three datasets to 1e-6, and a full fit with those parameters reproduces the stored `preds` (B8's G1).
- G3, unit tests: A, C and test partition the rows; one full fit per (dataset, fold); the P1 statistic and its baseline rule on known inputs; `log_loss_eps` on a hand-computed case with float32 input; Family F, G and D helpers on known inputs; `lr_*` and `isotonic_p1` on a synthetic scorer, including a separable C set.
- G4, audit after the last block: 20 random cells recomputed with independent minimal numpy code to 1e-9 (`raw_full` Brier and ECE), and `lr_prob_c1` Brier against the Newton solve to 1e-3.

## 8. Limits to state in the report

No new datasets, so no TabArena and no replication of P1's 30 tasks; seven models, not P1's 21; two blocks; a 3/16 calibration share against P1's 16 %, and A at 9/16 against 64 %; R1 removes H5 by construction because `raw_A` and the calibrators share the same A; the tested binary population has median |C| 187 against P1's median calibration size of about 1,600, so calibration size remains a confounder of any comparison with P1's numbers; the repo's calibrators floor at 1e-12, P1's float32 models were clipped at 1.2e-7; library defaults of the pinned versions; CatBoost with `prior_start=False` and without Bernoulli is CatBoost's own default, not the repo's.
