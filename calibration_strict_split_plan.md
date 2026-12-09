# B8: calibration with disjoint train, calibration and test rows

Spec v3 for the benchmark agent. Put it at the repo root as `calibration_strict_split_plan.md`. It is self-contained: it refers to no other plan. B1 to B7 are done and committed (c05b12c). This file adds one experiment (B8, with a size sweep B8b and a contamination diagnostic), and two side studies (S1, S2). It was reviewed against the code at c05b12c and for statistical design; the findings are applied.

This is an unattended run. Section 1 says how to work without asking anything. Every decision the experiment needs is taken in this file.

## 0. Question and why B2 and B4 are not enough

Question: what does post-hoc calibration do to a model's Brier score, calibration error and ranking when train, calibration and test rows are disjoint, and the calibrator is fitted on the class scores of the very model it corrects?

What B2 (cross-fold) and B4 (own inner out-of-fold scores) leave open:

- B2 fits each calibrator on other folds' stored class scores. Those come from other models with other configurations, and those models trained on the fold being corrected, so its labels reach the calibrator indirectly.
- B4 removes that link (the test fold plays no role). Its calibration rows are still training rows of the final model, and its calibration set is pooled over 12/16 of the rows, far more than a practitioner has on a 1,000-row dataset.
- Calibration set size is confounded with dataset size in both. B5 varies it, but on the cross-fold layout, 72 datasets and 8 models.

B8 uses the layout a practitioner uses: fit on A, calibrate on C, test on the outer test rows; A, C and test are disjoint, and the calibrator sees only the class scores of the model it corrects. Section 11 lists what B8 still does not fix.

Primary metric: Brier score (section 5). Binned top-label ECE stays in every table but is descriptive, because its bias depends on the calibrator (S2 measures it): a calibrator that emits few distinct values has a lower ECE noise floor, and at calibration sets of 50 to 200 rows ECE hides most of the harm a calibrator does.

## 1. Operating rules (unattended)

1. Do not ask the user anything and do not wait for approval. For anything this file did not foresee, choose the option closest to its intent, continue, and list it under "Deviations" in the report with the reason.
2. Exactly two commits, and no other. Commit 1, before any experiment fit: this file (it already holds the S1 list), the scripts, the tests, and the report code tested on synthetic input. Commit 2, after the last wave: results, report, Findings section, and any code fix the gates forced, listed under "Deviations" with `git diff --stat` of the fix. Checkpoints are never committed (`results/ckpt` is ignored). Do not push unless earlier results were delivered that way.
3. Pre-registration: the report header carries the hash of commit 1. A later change to the design is a dated line under "Deviations", never an edit of commit 1.
4. A failing gate: investigate up to three distinct hypotheses, fix the cause, rerun the gate. If it still fails, exclude the affected model, record it, and continue with the others. Never loosen a tolerance to pass a gate.
5. A failing (model, dataset): retry twice, then exclude and list it. Never impute.
6. Completeness rule: a dataset enters a family only if every model in that family's mean has all valid splits of every primary block finished so far; if a gate excluded a model, the family uses the remaining models and the report header names the exclusion.
7. Waves (section 10) run in order. The report can be built from the finished waves at any time, so an interrupted run still delivers. Wall-clock limits: 96 h in total; S1 and wave 5 12 h each; if more than 48 h have passed when wave 1 ends, skip wave 2 and say so.
8. Run nothing else on the machine during a wave. Keep the thread settings of section 2 so that gate G2 holds.
9. Rules that carry over from the earlier plans, stated in full: published numbers do not move (no change to MODEL_LABELS, README tables, figures, `calibration_datasets.csv`, `calibration_repairs.csv`, `calibration_parametric.csv`, `calibration_own_oof.csv`, `best_params.csv`; record the aggregate keys of `optuna_models.joblib` before and after; no script here writes it); populations come from `results/calibration_datasets.csv` (column `dataset`; 108 datasets, 52 binary and 56 multiclass; `n_classes` and `n_rows` from `results/datasets.csv`); wording is "class scores" for `predict_proba` output, never "probabilities", in code comments, reports and docs; every new function has a test; `import torch` comes first in each script.
10. If `tests/`, `pyproject.toml` or `uv.lock` are missing, run `git sparse-checkout disable`. `relplot==1.0.3` is pinned in `pyproject.toml`; use `uv run`.

## 2. Protocol (B8)

Definitions. A block b is one seed, `RANDOM_STATE + b`. Primary blocks are b = 1 and b = 2. Block 0 (seed `RANDOM_STATE`) is the contamination diagnostic and the gate, never part of the primary averages. A split q in 0..3 is the q-th split of one block's `StratifiedKFold(4, shuffle=True, random_state=RANDOM_STATE + b)`.

Per model m, dataset d, outer fold f (as stored), block b and split q:

1. Outer split exactly as `outer_training_parts` in `scripts/calibration_own_oof.py`; assert the test labels against the stored labels. The test rows stay untouched until step 5.
2. Apply the block's StratifiedKFold to the outer training part T_f (rows in stored order, `X_train`, `y_train`). The held-out indices of split q are C (calibration rows); the rest is A (training rows). A is 9/16, C is 3/16 and test is 4/16 of the dataset. Because all four splits of a block are used, every row of T_f is a calibration row exactly once per block. Class coverage (every class in A and in C, in all four outer folds) depends on labels only: check it for all datasets before the first fit. A dataset that fails is excluded from that block for every model and logged (the reviewer's simulation found no failure).
3. Fit the model on A with `best_params[f]` from the stored checkpoint: `X_train.iloc[a_idx]` without `reset_index`, as B4 does. `fit_predict` takes one prediction frame, so stack the C rows and the test rows in one call and split the result by position. Thread settings: the script defines its own `PARALLEL` (fits at once, threads per fit) and does not change B4's: `catboost`, `catboost_logloss`, `random_forest` (4, 3); `lgbm`, `lgbm_logloss`, `xgboost`, `xgboost_logloss`, `svc` (16, 1); `resnet` (1, None; one fit at a time on the device the search used); `mlp` (4, None; CPU, as `benchmark/models/registry.py` configures it). It may import functions from B4's script but no mutable state.
4. Fit each calibrator of `benchmark.calibration` (`fit_isotonic`, `fit_venn_abers`, `fit_platt`, `fit_temperature`, `fit_beta`, unchanged) on the class scores and labels of C only, and apply it to the test class scores of the same A-model. Venn-ABERS costs about 0.4 ms per unique test score and class column, whatever |C| is (0.8 s for 1,028 binary test rows), so it runs only in the main evaluation of the primary blocks, never in the size sweep, the crossfit variants or block 0.
5. Variants per (m, d, b, q):
   - `raw_A`: the A-model, no calibrator. This is the reference for every calibrator contrast.
   - `isotonic`, `venn_abers`, `platt`, `temperature`, `beta`: calibrated on C.
   - `raw_full`: the stored predictions of the model trained on all of T_f (no refit). Context, and the comparator of family K.
   - Controls (block 1 only): `insample_isotonic` and `insample_platt` (calibrator fitted on the A-model's class scores on A itself, the practitioner's mistake); `oracle_isotonic` (isotonic fitted on the test rows, Brier only, an optimistic bound on the attainable gain).
   Per block and outer fold, two averaged variants: `bagged_raw` (mean over q of the raw_A test class scores) and `crossfit_<cal>` for cal in isotonic, platt, temperature, beta (mean over q of the calibrated test class scores; the layout of `CalibratedClassifierCV(cv=4, ensemble=True)`).
6. Metrics on the test rows, pooled over the four outer folds (PR AUC is the mean over folds), one value per (m, d, b, q), and one per (m, d, b) for the averaged variants. Use the existing functions: `brier_score` (sums over both classes), `expected_calibration_error` (top-label; 15 equal-width bins over [min, max] of the observed confidence, `np.digitize` on the interior edges, `calibration.py:54-58`), `classwise_ece` (tie-group rates, `calibration.py:75-83`), `smooth_ece` (`relplot`), `log_loss_floored` with the repo's 1e-3 partial (`calibration_metrics.py:36`), column `log_loss_1e-3`; the 1e-6 default is column `log_loss`, descriptive. `benchmark.metrics.pr_auc_score` for PR AUC. Binary only: `brier_rel` and `brier_res` (Murphy decomposition on 10 equal-mass bins of the positive-class score, pooled over folds).
7. Per (m, d): average each metric over the splits q, then over the primary blocks completed so far. Keep the SD over splits (ddof=1) as `sd_split`: it excludes test-set noise, so it is never shown as an error bar. One observation per dataset enters every test.
8. Tie-break control for binary PR AUC (B3): `tiebreak_ranks(calibrated, raw)` from `scripts/calibration_parametric.py`, with `raw` = the same split's raw_A test class scores per outer fold. On multiclass report the PR AUC change of isotonic and Venn-ABERS and label it "ties plus reordering by renormalization", because one-vs-rest followed by renormalization can reorder class scores within a column.

Checkpoints: `results/ckpt/strict-split/<model>.joblib` maps dataset to {(block, q): {`C_idx` and `C_scores` and `C_labels` and `test_scores` per outer fold, `time`}}. Write it atomically after each (dataset, block). Resume skips only stored (dataset, block) pairs. Stored scores are enough to recompute every variant without refits (the calibrators are deterministic).

## 3. Size sweep (B8b)

Primary block 1 only, all eight models. From the stored class scores of C of each split, draw calibration subsets of n_c rows, n_c in {50, 100, 200, 400}, 5 draws per size (draw index = seed 0 to 4), using `allocation` and `draw` of `scripts/calibration_set_size.py` (at least one row per class). A size enters a dataset only if |C| >= n_c in all four outer folds. Fit `isotonic`, `platt`, `temperature`, `beta` on each subset (no Venn-ABERS), apply to the same test class scores, average over draws and splits. The model is fixed, so only the calibration set size varies. Population rule: all size tables use the fixed all-sizes population (c_min >= 400, section 4); tables over the full population eligible at each size carry the header "population changes with n_c".

## 4. Models and populations

- Models, every wave (eight): `catboost`, `xgboost`, `lgbm`, `random_forest`, `svc`, `catboost_logloss`, `xgboost_logloss`, `lgbm_logloss`. The last three are the boosters tuned on log loss. Note: `svc` is `SVC(probability=True)`, which already contains an internal Platt fit, so post-hoc Platt on `svc` is a second Platt map; report it as such.
- Wave 5 (descriptive only): `resnet` and `mlp`, block 1 only.
- Define c_min(d) as the minimum over outer folds of |C| (about floor((n_rows - ceil(n_rows / 4)) / 4)). Primary population: c_min >= 50 (89 datasets: 41 binary, 48 multiclass). Sensitivities: all 108, and c_min >= 100 (72: 31, 41). All-sizes population for the sweep: c_min >= 400 (41: 16 binary, 25 multiclass; roughly n_rows >= 2,100). Strata, half-open: [0,100), [100,200), [200,400), [400,inf), over all 108.
- Report per dataset the smallest class count in C (min over folds and splits). Stratify multiclass descriptives by it (<10, 10 to 30, >30). Temperature is the reference calibrator for multiclass in the text; Platt, beta and isotonic run one class against the rest and renormalize (a heuristic).

## 5. Pre-specified tests

Unit of analysis: the per-dataset mean over the models in the family, within a task. Test: Wilcoxon signed-rank (`scipy.stats.wilcoxon`, zeros dropped; an all-zero input gives p = 1 and is recorded as "all zero") over datasets. Effect: mean difference with a 95% percentile bootstrap interval (2,000 resamples over datasets, a fresh `np.random.default_rng(0)` per test) and the Hodges-Lehmann estimate (median of Walsh averages) with its own bootstrap interval. "Level" means the whole interval lies inside +-0.002 (that is two one-sided tests at 0.025 each); it is never inferred from a non-significant p.

Family P, Holm over 8, metric `brier`, primary population, mean over `catboost`, `xgboost`, `lgbm` (complete after wave 1):

- P1, P2: Platt minus `raw_A`, binary and multiclass.
- P3, P4: isotonic minus `raw_A`, binary and multiclass.
- P5, P6: temperature minus `raw_A`, binary and multiclass.
- P7, P8: Platt minus isotonic, binary and multiclass.

Family K, Holm over 4, metric `brier`, primary population, mean over the three boosters that have a log-loss twin (`catboost` with `catboost_logloss`, and so on), the practitioner's contrast at an equal label budget: (PR AUC-tuned A-model + Platt on C) minus the twin's `raw_full`, and `crossfit_platt` minus the twin's `raw_full`; binary and multiclass. Descriptive next to it: the same against the twin's `raw_A`, the twin plus temperature fitted on C, and the PR AUC difference.

Family Q, Holm over 2, size sweep, all-sizes population: per dataset the OLS slope of (Platt minus isotonic `brier`) on log2(n_c) over the four sizes, then Wilcoxon over datasets; binary and multiclass. The header states that this population is the datasets with about n_rows >= 2,100, so it answers "a small C on a large dataset", not "a small dataset".

Everything else is descriptive, and its header says so: P-type contrasts on every other metric (`ece`, `classwise_ece`, `smooth_ece`, `log_loss_1e-3`, `log_loss`, `brier_rel`, `brier_res`), each calibrator against `raw_A` by task and by |C| stratum, per model (with a sign-consistency line: how many of the eight models agree with the mean over the three boosters), the two sensitivity populations, mean replaced by the median over models, `random_forest` and `svc` and the log-loss twins separately, strata by the smallest class count in C and by `class_weight` in `best_params` (where the key exists), `raw_A` against `raw_full` (the price of giving a quarter of the training part to calibration), the `crossfit_*` and `bagged_raw` variants, the controls, a reliability table per equal-mass confidence decile for `raw_A` and each calibrator (block 1), and the counts of Platt and beta fits with a slope on the bound (`slopes_on_bound`).

PR AUC, binary, descriptive: isotonic and Venn-ABERS against `raw_A` with the B3 tie-break control; Platt and beta against `raw_A` with the number of datasets whose change is exactly zero (Platt is monotone, so a Wilcoxon test has almost nothing to test; the bootstrap interval against the +-0.002 margin is the tool).

## 6. Contamination diagnostic (block 0) and G2

The stored `best_params` were chosen by an inner CV that includes C, and in block 0 the four C sets are exactly the four validation folds of that search (`StratifiedKFold(4, shuffle, RANDOM_STATE)` over T_f), so block 0 is the most contaminated layout. In `results/search_inner_all.csv` (LightGBM) the selected configuration scores 0.0062 PR AUC higher on the search split than on a fresh split. Wave 3 therefore runs block 0 for all eight models (calibrators isotonic, platt, temperature, beta; no Venn-ABERS) and reports, descriptively, per task and model: (calibrated minus `raw_A`, Brier) in block 0 minus the same quantity averaged over blocks 1 and 2, with the bootstrap interval over datasets. Block 0 also serves gate G2.

## 7. Side study S1: strict retuning

The stored configuration depends weakly on C's labels. S1 measures how much that matters, with a noise reference.

- Datasets (drawn with a fixed seed, `numpy.random.default_rng(20261208)`, from the primary population, stratified by size tercile within task; listed in the order small, mid, large, small, mid, large, small, mid):
  - binary: monks1, qsar-biodegradation, thyroid-sick-euthyroid, bupa, hill-valley-with-noise, eeg-eye-state, monks3, blood-transfusion-service;
  - multiclass: autoUniv-au6-1000, thyroid-ann, nursery-4class, balance-scale, thyroid-sick, volcanoes-b2, autoUniv-au7-700, mfeat-fourier.
- Models `catboost` and `xgboost`. Block 1, split 0, every outer fold. Three arms: (a) the stored `best_params`; (b) a retune on A_f alone; (c) a second retune on A_f alone with `sampler_seed + 1`. Retune as `benchmark/nested_cv.py` does (about lines 112 to 118): `optuna.create_study(direction="maximize", sampler=spec.sampler(seed=spec.sampler_seed))`, `spec.objective(trial, X_A, y_A, StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE), n_classes, cat_cols)`, `N_TRIALS`, `catch=(Exception,)`, in-memory study, same thread settings as the search. Fit the A-model with each arm's configuration, then steps 3 to 6 of section 2.
- Report, per calibrator and per arm: (calibrated minus `raw_A`) for `brier`, `ece`, `prauc`; the A-model's PR AUC on C minus on test (selection optimism); the Platt slope fitted on C versus fitted on the test rows. The reference for "does the contamination matter" is (b) minus (a) against (c) minus (b), the noise of picking another configuration. No tests.
- Cost: projection = 2 x 0.75 x the sum of the stored `time` of the two models over these datasets (expected about 4 h, worst case about 20 h). If the projection exceeds 12 h, run the first four binary and the first four multiclass datasets of the list and say so.

## 8. Side study S2: bias of the calibration estimators

Purpose: measure how far binned ECE, classwise ECE, smooth ECE and Brier differences are from the true error, for each calibrator and size, with a known truth. It does not correct real results and cannot call a real gap "noise"; it supports statements of the form "the estimator is biased by X at this n". Run it right after the gates, before the waves, from stored raw class scores only (`scripts/calibration_noise_floor.py`, output `results/calibration_noise_floor.txt`).

- 20 binary datasets from the primary population, fixed seed (`default_rng(20261209)`), model `catboost`.
- Truth g(s): a beta calibration (`fit_beta`) of the labels on all stored raw class scores of the dataset, pooled over outer folds.
- Per dataset, n_c in {50, 100, 200, 400} and 200 draws: take n_c calibration rows and four test folds (the dataset's real fold sizes) as resamples of the empirical raw class scores; labels ~ Bernoulli(g(score)). Fit isotonic, platt, temperature and beta on the calibration rows of each fold, apply to its test fold, pool the four folds.
- True error of a fitted map: on a fresh sample of 100,000 scores from the same empirical distribution, with expected labels g(s) in place of draws, the weighted mean of |mean g - mean calibrated score| per distinct calibrated value (isotonic) or per 200 equal-mass bins (continuous maps and `raw`). Also the true Brier minus the Brier of g itself.
- Estimators: top-label ECE, positive-class ECE (`classwise_ece` on binary), smooth ECE, Brier minus its oracle. For binary input pass `s = np.column_stack([1 - p, p])` to the ECE functions.
- Report per n_c and pooled n: bias and SD of each estimator, and bias and SD of the contrasts (calibrator minus `raw`, and Platt minus isotonic). After `--report`, place the real ECE contrasts of B2, B4 and B8 next to these biases.

## 9. Gates and tests

- G0: for models with a B2 row, `raw_full` pooled ECE reproduces the B2 value of the same (model, dataset) to 1e-12 (label `MODEL_LABELS[key]`; `catboost_logloss` is the `EXTRA` label; `calibration_metrics.py` already asserts this against the B2 CSV). B2 has no row for `xgboost_logloss` and `lgbm_logloss`: recompute their pooled ECE from the checkpoint and check the stored labels against the outer split. G0 never excludes a model. Use registry keys, not labels, as the `model` column of every output.
- G1: as `gate` in `scripts/calibration_own_oof.py` (refit of one outer fold per model on all of T_f with `best_params`, against the stored predictions, tolerance 1e-6), on the datasets that function uses. For `resnet` and `mlp` report, do not assert (B4 exempts only `resnet`).
- G2: for block 0, split 0, per model: `held = next(iter(StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train)))[1]`; the A-model's class scores on C equal `oof[f][held]` of B4's `results/ckpt/inner-oof/<model>.joblib` (max absolute difference below 1e-6, same thread settings), and `labels[f][held]` equal the C labels. B4 covers `catboost`, `catboost_logloss`, `lgbm`, `xgboost`, `random_forest`, `svc`, `resnet`. Where a file is missing (`xgboost_logloss`, `lgbm_logloss`, `mlp`, or an absent checkpoint), recompute B4's first inner fit with `fit_predict` on the G1 datasets and compare; record "G2 by recomputation". For `resnet` the check holds only on the same device; for `resnet` and `mlp` report, do not assert.
- G3, unit tests in `tests/test_calibration_strict_split.py`: A, C and test partition the dataset's rows; the test labels equal the stored ones; seeds are deterministic; the coverage check works; split q of block 0 equals the corresponding inner split of B4; the module keeps a `FITS` dict of calibrators (as B4 does) and a wrapper asserts that each fit's input equals the stored C scores (or the sweep subset), with the controls going through a separate exempt path; on a synthetic miscalibrated scorer `oracle_isotonic` has lower Brier than honest isotonic and an in-sample calibrator fitted on overfit scores has higher Brier than the honest one; `crossfit_*` equals the mean of the four calibrated test class scores; the bootstrap and Holm helpers on known inputs.
- G4, audit after the last wave: recompute 20 random cells of the CSV from the stored scores with independent minimal numpy code (own ECE with 15 equal-width bins over [min, max] of the observed confidence, own Brier, own PR AUC, own per-dataset aggregation) and assert equality to 1e-9. Raw cells use the independent code only; calibrated cells refit through the package calibrators, which checks the pipeline and not the calibrators. A unit test does the same on synthetic input.

## 10. Waves, order and outputs

Step 1: verify the repo is clean; record the aggregate keys of `optuna_models.joblib`; assert that the ten checkpoints (the eight models, `resnet`, `mlp`) hold all 108 datasets with finite scores; run the class-coverage check. Write scripts and tests. Commit 1.

Step 2: gates G0 to G3, then S2.

Step 3: `--time` on ten datasets (the first five binary and first five multiclass of the primary population): per-model projection for each wave, logged. Venn-ABERS in the main evaluation is about 450 CPU-seconds per (model, split) over all datasets; fits are cheap next to it.

Step 4: waves, each complete before the next starts; within a wave, models in the order of section 4 and datasets in the population order.

- Wave 1: block 1, all eight models, with the size sweep, the controls and the reliability tables. The report works from here.
- Wave 2: block 2, all eight models (no sweep, no controls, no reliability tables).
- Wave 3: block 0 (section 6), all eight models; G2.
- Wave 4: S1.
- Wave 5: `resnet` and `mlp`, block 1 only, in increasing size order, until done or the 12 h cap; descriptive, no tests; list the datasets finished.

Fits: 8 models x 108 datasets x 4 outer folds x 4 splits = 13,824 per block, so about 41,500 in waves 1 to 3. The reviewer's estimate for model fits is 1 to 2 h per block (factor 2 either way); calibration work, mostly Venn-ABERS, is similar. Expect roughly 6 to 12 h for waves 1 to 3.

Step 5: `scripts/calibration_strict_split.py --report` writes `results/calibration_strict_split.csv` (columns: `model`, `dataset`, `n_classes`, `task`, `variant`, `size` (`full` or n_c), `draw`, `block`, `split` (0 to 3, or `avg` for `bagged_raw` and `crossfit_*`), `ece`, `brier`, `classwise_ece`, `smooth_ece`, `log_loss_1e-3`, `log_loss`, `prauc`, `brier_rel`, `brier_res`, `sd_split`), `results/calibration_strict_split_reliability.csv`, and `results/calibration_strict_split.txt`. The text header holds: the commit 1 hash, populations and counts, the distribution of |C|, exclusions, deviations, per-wave completion, G0 to G4 results. Then G4.

Step 6: Findings_notes.md gets one new section after "Tuning on log loss buys the calibration that repair could not": results only, no interpretation beyond what the tests say. Check the aggregate keys again, run the full test suite, commit 2.

Files: `scripts/calibration_strict_split.py` (modes `--gate`, `--time`, `--models`, `--blocks` (default 1 2), `--s1`, `--report`, `--audit`; resumable), `scripts/calibration_noise_floor.py`, `tests/test_calibration_strict_split.py`.

## 11. What B8 does not fix

- The test folds stay small (a quarter of a dataset with a median 1,028 rows), so every binned estimator is noisy on each dataset. Averaging over splits cuts split noise, not test noise; the Brier contrasts are paired on the same test rows, which is why Brier is primary.
- The calibration set is small (median about 190 rows). That is the realistic regime for these datasets. B8b gives the dependence on size, but only for datasets with n_rows of about 2,100 or more; the answer for a calibration set of thousands of rows on a small dataset does not exist.
- The stored configuration was chosen with C inside its CV. Block 0 and S1 measure the effect; they do not remove it from blocks 1 and 2.
- Multiclass Platt, beta and isotonic run one class against the rest and renormalize; no Dirichlet or other multiclass calibrator.
- Mostly boosters and 108 datasets; no claim about foundation models. `random_forest` and `svc` are descriptive in P (`svc` carries an internal Platt map).
- A model trained on A is weaker than the stored model trained on all of T_f, so calibrated variants are compared with `raw_A`; `raw_full` is context and the comparator in K only.
- No per-dataset choice of calibrator on C.

## 12. Decisions (final)

- C is 1/4 of the outer training part (3/16 of the dataset), with all four quarters of one seed used per block, so every row is a calibration row once per block; two primary blocks; block 0 only as diagnostic and gate.
- Primary metric Brier; ECE and the other metrics descriptive with the S2 bias table beside them.
- Families P (8), K (4), Q (2) as in section 5; averages over the three boosters in P and K.
- Primary population c_min >= 50; sensitivities all 108 and c_min >= 100.
- Margin +-0.002; bootstrap 2,000 resamples, a fresh seeded generator per test.
- Neural networks only in wave 5, descriptive.
- S1: 16 datasets as listed, two retune arms, the 12 h cap rule.

## Deviations

Dated lines, appended before commit 1; later ones go below with their own date.

- 2026-12-08: the user waived the wall-clock limits of section 1.7 (96 h, 12 h for S1 and wave 5, the 48 h rule for wave 2); S1 runs all 16 datasets and wave 5 runs to completion.
- 2026-12-08: commits and pushes need the user's explicit approval of the exact commit (the user's standing git rule), so section 1.2's "do not wait for approval" does not apply to them; commit 1 is made after that approval and before the first fit.
- Block 1 checkpoints also store `A_labels` and `A_scores` (the A-model's class scores on A), which `insample_isotonic` and `insample_platt` need and section 2 did not list.
- The csv has extra columns `prauc_tiebreak` (binary isotonic and Venn-ABERS, step 8), `flat_fits` and `fits` (Platt and beta, `slopes_on_bound`). `sd_split` is the SD over splits of `brier`. Each (variant, size, draw) has four rows (`split` 0 to 3) and one `avg` row; every table reads the `avg` rows. `raw_full` has one `avg` row per block. The size sweep computes the five light metrics (`ece`, `brier`, `classwise_ece`, `log_loss_1e-3`, `prauc`).
- `brier_rel` and `brier_res` are in the units of `brier` (twice the positive-class value), with each row's outcome replaced by its tie group's rate before the 10 equal-mass bins.
- G2 compares every split and every outer fold of block 0 (not only split 0), through the pipeline's own `fit_cell`; where B4 has no file it recomputes B4's `inner_oof`.
- S1 searches the four outer folds one after another, each search with the registry's own thread settings.
- S2's true error is the weighted mean over the four folds' maps of each map's error on the fresh sample, not the error of the pooled four-fold output.
- Evaluated cells are cached in `results/ckpt/strict-split/eval`; `--report --fresh` recomputes them. A primary block counts as finished when every model has it for every covered dataset it was not excluded from.
- 2026-12-08: gate step failed at G2 for xgboost_logloss (KeyError in B4's inner_oof, whose PARALLEL table lacks the key). Fix: scripts/calibration_strict_split.py extends B4's PARALLEL table with this module's keys (one line, in commit 2). G2 results up to that point matched B4 at 0.0e+00.
- 2026-12-09: G4 audit first failed on one cell (xgboost_logloss, hill-valley-with-noise, raw_A, ece, 2.5e-8): the audit's own ECE summed the stored float32 scores in float32, while the package accumulates in float64. Fix: the audit casts the scores to float64 (one line, in commit 2); the pipeline value was exact.
- 2026-12-09: a commit 92e0b39 ("Calibration experiment plan corrected", 2026-12-08 20:08, not made by this session) holds the G2 PARALLEL fix and the first deviation line; the tree of the scripts that ran waves 1 to 5, S1 and S2 is the same as in 92e0b39 (the G4 audit cast came later). So the repository has three commits for B8, not two; the report header cites d1880ce, the pre-registration commit.
- 2026-12-09: G4 audits split-level cells (five variants; ece, brier, prauc), not the per-dataset aggregation, the averaged variants, Venn-ABERS, controls, the sweep or the other metrics. The report numbers were re-derived from the csv by an independent recomputation outside the pipeline (P, K, Q, sweep, controls, block 0, S1, S2 all matched to four decimals; 48 further cells of the averaged and control variants to 3e-16).
- 2026-12-09: plan section 8 asked for the real B2, B4 and B8 ECE contrasts next to S2's biases; the txt gives the biases only, and the Findings quote the contrast bias against the B8 ECE contrasts instead.
- 2026-12-09: the controls table (insample_*, oracle_*) is paired with the two-block mean of raw_A while it is a block 1 table; the effect is at most 0.0001 and no quoted figure moves at four decimals.
- 2026-12-09: the report header's G2 line says "0 against B4" for the log-loss twins; for xgboost_logloss and lgbm_logloss it is a recomputation through the same code, so a self-consistency check. The 332-test suite ran before the two one-line fixes; the B8 and noise-floor test files (34 tests) were rerun after them.
