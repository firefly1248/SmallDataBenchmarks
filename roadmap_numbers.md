# Roadmap numbers

Numbers for the small-data roadmap article, from the spec of 2026-12-09 (revision 2). Part A is extracted from finished results, Part B recomputes a metric from stored predictions (no new fits), Part C is new compute. Every table names its population. "not in the saved results" marks what could not be found; nothing was recomputed to fill a gap.
Sources of the numbers: `results/roadmap_a1.txt`, `results/roadmap_a4.txt`, `results/roadmap_a5.txt` (A1, A4, A5, from `scripts/roadmap_numbers.py`), `results/metric_sensitivity*.{txt,csv}` (B), `results/feature_selection_arms*.{csv,txt}` (C, from `scripts/feature_selection_arms.py`).

## A1. What "small" means here

| population | datasets | n_rows min / median / max | n_features | n_classes | minority share |
|---|---|---|---|---|---|
| 1. as given (`results/datasets.csv`) | 146 | 50 / 1518 / 10000 | 2 / 14 / 10000 | 2 / 3 / 100 | 0.0011 / 0.109 / 0.5 |
| 2. UCI++ duplicates dropped (`config.DUPLICATE_DATASETS`, 15) | 131 | 50 / 1212 / 10000 | 2 / 14 / 10000 | 2 / 3 / 100 | 0.0011 / 0.139 / 0.5 |
| 3. figure population (complete cases of `scores(automl=True)`) | 108 | 50 / 1027.5 / 10000 | 2 / 13 / 310 | 2 / 3 / 10 | 0.0025 / 0.188 / 0.5 |

- Trivial filter (min over the roster of mean PR AUC below 0.99) drops 3 of the 131: banknote-authentication, twonorm, wine. That leaves 128 published; the script names 128 as the number that replaces 146 in the text, 131 and 108 are the other counts the README uses.
- `n_rows` is capped at 10 000. `n_rows_original` differs from it on 18 of the 146; the largest original is 245 057. On the 108 the original rows run 50 / 1027.5 / 245 057.
- Source: `results/roadmap_a1.txt`.

## A2. Feature selection: what is already measured

Source: `demo-notebooks/notebooks/feature_selection/` (standalone_tests_feature_selection, selector_characterization, catboost_select_features). No new runs.

| asked | answer | where |
|---|---|---|
| nature of the data | synthetic generators: three small simulations (city and price, hour x distance, a linear suppressor), a pool of 196 columns (14 useful: 10 additive and 4 acting only with a partner; 182 noise), and in 8c two public tables (Default of Credit Card Clients, Diabetes 130-US) with an injected noise block or a synthetic outcome. The notebook calls Part 2 "an existence proof" that "says nothing about how often this happens in real data" | standalone notebook intro, Part 2; selector_characterization 8c |
| methods | the Part 3 table has 12 scores (MI, F test, IV, mRMR F, mRMR RF, RF impurity, RF permutation, CB PVC, CB SHAP, CB LFC, CB permutation, drop-column); Parts 4 to 7 add feature_engine selectors, MultiSURF, CatBoost elimination, LightGBM as selector, PLS, BorutaShap, pair scans and cutoffs with a stated error; selector_characterization compares 8 rules that return a set (9 with copies) and 3 rankings. There is no single table of eleven | notebook headings, Part 3 table, selector_characterization "The selectors" |
| seeds | Part 2: seeds 42, 7 and 1, and mutual information over 20 other seeds; Part 3: five seeds; 4a: six seeds; 6 and 7: 3 seeds with 5 shuffles each; selector_characterization: 3 seeds per cell (7100 to 7102) in a 2^4 design | notebook summaries |
| draft claims covered | "univariate tests drop features the model needs": shown on synthetic data only; "I ran eleven selection methods": wrong count, see the row above | same |
| "a selection step that sits inside the cross-validation rather than before it" | not measured: each run uses one stratified 70/30 split per seed with a fresh draw, no comparison of selection inside a fold loop against selection before it. Part C closes it | notebooks; Part C below |

## A3. Search width and sampler

Search width (`results/search_flatness.txt`, plan `search_flatness_plan.md`): LightGBM, 60 random candidates per dataset and two candidate seeds, 105 datasets (103 for early stopping, 25 large for halving). Differences are the arm minus the 60-candidate full search pick, mean PR AUC over datasets, 97.5 % interval, delta 0.0025.

| claim | hypothesis | n | mean difference [interval] | label as recorded |
|---|---|---|---|---|
| C1a, many configurations score alike (article: 39 of 60) | H1: mean of the near-best set minus the argmax | 105 | -0.0065 [-0.0088, -0.0045] | refuted; premise fails (median share 13.5 of 60 [10.8, 17.9], article 39) |
| C1b, search need not be exhaustive | H2: 20 candidates minus 60 | 105 | -0.0047 [-0.0073, -0.0024] | inconclusive |
| C2, halving keeps quality (large stratum) | H3: halving pick minus full search pick | 25 | -0.0020 [-0.0063, +0.0000] | inconclusive; median 0.0000; cost ratio median 0.42 (article 0.60) |
| C3, early stopping sets the number of trees | H4: early-stopping pick minus full search pick | 103 | -0.0061 [-0.0101, -0.0028] | inconclusive (the t-interval disagrees with the bootstrap) |

Trimming the search is not supported by these results: H1 (any near-best configuration is as good as the best) is refuted and H2 to H4 are inconclusive.

ConfOpt against TPE (published form, `README.md` Observations, `Findings_notes.md`): LightGBM, five sampler seeds, 131 datasets, +0.0016 PR AUC [+0.0006, +0.0027] averaged over seeds (p 0.04; p 0.009 on the three seeds added after a two-seed look found no difference; positive in 24 of 25 seed pairings). The median gap is 0.0000 and without the five largest gains and losses the mean is +0.0009. ECE rises from 0.068 to 0.077 on 108 calibration datasets (p 3e-8 over datasets, 0.03 over seeds). The search takes about twice as long in total and four times as long on a median dataset.

## A4. Calibration of the top tier against CatBoost

Source: `results/calibration_metrics.csv`, rows `variant == "raw"`, 108 datasets for every model. Brier is as stored in that file; ECE is top-label (`ece`, not classwise). Difference is model minus baseline, negative means the model is better.

| model | Brier | ECE |
|---|---|---|
| TabFM (zero-shot) | 0.1881 | 0.0367 |
| TabPFN-3 (GridSearch) | 0.2127 | 0.0443 |
| TabPFN-3.5 (GridSearch) | 0.2103 | 0.0429 |
| TabPFN-3.5-fast (GridSearch) | 0.2129 | 0.0427 |
| TabICL (GridSearch) | 0.1905 | 0.0405 |
| CatBoost (Optuna), tuned on PR AUC | 0.2394 | 0.0685 |
| CatBoost log loss (Optuna) | 0.2172 | 0.0378 |

Paired Wilcoxon over the 108 datasets, family of five comparisons per baseline, Holm.

| model vs | Brier diff, ahead / behind, Holm p (CatBoost PR AUC) | ECE diff (CatBoost PR AUC) | Brier diff, Holm p (CatBoost log loss) | ECE diff (CatBoost log loss) |
|---|---|---|---|---|
| TabFM | -0.0513, 104 / 4, 1.6e-17 | -0.0318 | -0.0291, 1.9e-13 | -0.0011, not distinguishable from estimator noise |
| TabPFN-3 | -0.0266, 83 / 25, 3.2e-05 | -0.0242 | -0.0044, 0.19 | +0.0065 |
| TabPFN-3.5 | -0.0290, 85 / 23, 3.2e-05 | -0.0256 | -0.0069, 0.127 | +0.0051 |
| TabPFN-3.5-fast | -0.0264, 82 / 26, 5.4e-05 | -0.0258 | -0.0043, 0.19 | +0.0049, distinguishable from noise |
| TabICL | -0.0489, 101 / 7, 9.2e-17 | -0.0280 | -0.0267, 1.8e-09 | +0.0027, distinguishable from noise |

- Noise floor (`results/calibration_noise_floor.csv`): top-label ECE of CatBoost raw scores on 20 binary datasets x 200 draws, estimator minus truth mean +0.0110, sd 0.0164; 2 x the estimator SE of a mean difference is 0.0019. The floor covers 20 binary datasets and CatBoost only, the comparison 108 datasets of all class counts, and assumes independent errors.
- Against PR AUC tuned CatBoost every top-tier model is ahead on Brier (Holm at most 5.4e-5). Against log-loss tuned CatBoost only TabFM and TabICL are ahead on Brier; the three TabPFN variants are not separable, and no top-tier ECE is lower than 0.0378 by more than 0.0011.
- Source: `results/roadmap_a4.txt`.

### A4u. TabPFN with class balancing undone

The TabPFN grid tunes `balance_probabilities` on PR AUC. On binary data PR AUC does not change with it, so the tie goes to True: 603 of 624 binary folds over the three versions. TabPFN applies it last, dividing by the training class shares and renormalising, so it inverts exactly from the stored predictions; the grid's `n_estimators` choice does not change. Multiclass rows stay as stored. Baseline: CatBoost log loss (Optuna); Holm over the models per metric.

| model | binary (52): Brier, ahead | binary: ECE, Holm | pooled (108): Brier, ahead | pooled: ECE, Holm |
|---|---|---|---|---|
| TabPFN-3 | -0.0251, 47 | +0.0053, 0.27 | -0.0208, 89 | +0.0025, 0.77 |
| TabPFN-3.5 | -0.0325, 44 | +0.0021, 1 | -0.0270, 91 | -0.0008, 0.074 |
| TabPFN-3.5-fast | -0.0293, 46 | +0.0042, 1 | -0.0250, 94 | -0.0001, 0.24 |
| TabFM | | | -0.0291, 92 | -0.0011, 0.77 |
| TabICL | | | -0.0267, 81 | +0.0027, 0.093 |

- Every Brier and log-loss gap has Holm p below 2e-6. With balancing undone, all five top-tier models are ahead of the log-loss booster on Brier by 0.021 to 0.029; none separates on ECE.
- Source: `results/roadmap_a4u.txt`, per dataset `results/tabpfn_unbalanced_calibration.csv`.

## A5. Robustness of the ranking to the split seed

Source: `results/split_seeds.csv`, 3 seeds, 7 models (catboost, hgb, lgbm, tabfm, tabicl, tabpfn3, tabpfn35), 30 datasets scored by every model under every seed.

| comparison | models in another position | max shift | Spearman |
|---|---|---|---|
| seed 0 vs 1 | 2 of 7 | 1 | 0.964 |
| seed 0 vs 2 | 2 of 7 | 1 | 0.964 |
| seed 1 vs 2 | 0 of 7 | 0 | 1.000 |

First place by seed: tabfm, tabpfn35, tabpfn35. Confirms the owner's figures (permutation of 2 of 7, max shift 1, Spearman 0.964, first place alternates between TabFM and TabPFN-3.5). Source: `results/roadmap_a5.txt`.

## B. Sensitivity of the decision to the metric

Rule and thresholds fixed before the first ROC AUC computation: `results/metric_sensitivity_rule.txt`, sha256 bd37c22bc9fee1fcb4b287d0134a4e1fac2cd7e3d7fb02c262a4cf00d0aa2ec6. No new fits; per-fold scores from stored predictions, mean of four folds.

Population: 21 models (17 of MODEL_LABELS plus 4 AutoML at 300 s), 108 datasets with all 21 models, from the 128 published. 20 datasets leave because a model has no predictions for them (25 missing pairs: TabFM 20, TabICL 4, LightAutoML 1; the four TabICL datasets and the LightAutoML one are also missing for TabFM); the verdict applies to these 108.

| asked | PR AUC | ROC AUC |
|---|---|---|
| first place | TabFM | TabFM |
| top three | TabFM, TabPFN-3.5, TabICL | TabFM, TabPFN-3.5, TabPFN-3.5-fast |
| significant pairs of 210 (Holm 0.05) | 150 | 152 |
| AutoML positions (AutoGluon / MLJAR / FLAML / LightAutoML) | 6 / 9 / 15 / 7 | 6 / 9 / 14 / 7 |
| foundation models significantly better than an AutoML framework | 20 of 20 pairs | 20 of 20 pairs |
| average rank, position 3 vs 4 | TabICL 5.02, TabPFN-3.5-fast 5.20 | TabPFN-3.5-fast 4.88, TabICL 4.95 |

- Pairs whose significance differs between the metrics: 10 of 210; pairs whose sign flips between significant verdicts: 0.
- Description only: 8 of 21 models in another position, max shift 3, Spearman 0.990. The A5 zero point (2 of 7, shift 1, 0.964) is on another roster, so the two are not directly comparable.
- Result by the pre-registered rule: the decision changes. The only trigger is item 2, the top three: TabICL and TabPFN-3.5-fast swap the third place. The test cannot separate them (Holm 1 under both metrics; mean score differences -0.0004 and -0.0003), first place is the same and no pair flips sign. The first-place pair TabFM vs TabPFN-3.5 is also not separable (Holm 1 and 0.934).
- Checks: PR AUC recomputed from stored predictions matches the stored scores within 1e-9 and the published aggregate within 1e-6 on 2663 of 2663 pairs with predictions (of 2688 in the population), 0 quarantined. 11 PR AUC pairs lie within 0.01 of the class-prevalence floor; 64 ROC AUC pairs have a mean below 0.52 (planning-relax, meta-data, wholesale-region and the autoUniv tables); both are listed in the summary.
- Source: `results/metric_sensitivity_summary.txt`, `results/metric_sensitivity.csv`.

## C. Feature selection on real data

Population: 128 datasets (131 minus 3 trivial), 4 outer folds, 512 units, 0 failed. Final model: the tuned CatBoost of `results/best_params.csv` with the parameters of the same outer fold, identical in all arms. Arm `none` reproduces the stored CatBoost scores (0 datasets differ by more than 1e-9). Weighted PR AUC.

Arms: `none` all features; `filter` top-k by mutual information with the target; `model` features whose CatBoost importance is at least q times the mean (sees the other features). k and q are chosen in the inner loop, with "keep every feature" first in both grids so a tie keeps everything. Rankings are fitted on the outer-train rows only. The stored parameters were tuned on all features and fixed for every arm, which favours `none`: a null or negative result for selection is conservative, a positive one is stronger.

Mean PR AUC over 128 datasets: none 0.8304, filter 0.8309, model 0.8306.

| contrast (a minus b), n = 128 | median [bootstrap interval] | mean | equal / ahead / behind | Wilcoxon raw p | Holm over the three |
|---|---|---|---|---|---|
| filter - none | +0.0000 [+0.0000, +0.0000] | +0.0005 | 96 / 21 / 11 | 0.121 | 0.362 |
| model - none | +0.0000 [+0.0000, +0.0000] | +0.0002 | 85 / 23 / 20 | 0.196 | 0.393 |
| model - filter | +0.0000 [+0.0000, +0.0000] | -0.0003 | 76 / 22 / 30 | 0.877 | 0.877 |

The arm kept every feature (so it equals `none`) in 460 of 512 outer folds for `filter` and 440 for `model`. Mean share of features kept: filter 0.95, model 0.92.

Selection before the split (rankings on all rows of the dataset, test rows included, the k or q the proper arm chose), whole population of 128, not a subset:

| contrast | median | mean | equal / ahead / behind | raw p | Holm over the three leaky contrasts |
|---|---|---|---|---|---|
| filter_leaky - none | +0.0000 | +0.0005 | 96 / 16 / 16 | 0.443 | 0.443 |
| model_leaky - none | +0.0000 | +0.0018 | 81 / 29 / 18 | 0.0039 | 0.0116 |
| model_leaky - filter_leaky | not in the saved summary | | | 0.0117 | 0.0234 |
| filter_leaky - filter (leak alone) | +0.0000 | +0.0001 | 106 / 11 / 11 | 0.808 | outside the Holm family |
| model_leaky - model (leak alone) | +0.0000 | +0.0016 | 86 / 32 / 10 | 0.0003 | outside the Holm family |

Mean PR AUC with selection before the split: filter 0.8309, model 0.8322. The number for the article's phrase: ranking on all rows lifts the model-based arm by +0.0016 over the same arm inside the fold, where selection inside the fold gains +0.0002 over no selection.

Source: `results/feature_selection_arms_summary.txt`, per-dataset and per-fold scores in `results/feature_selection_arms.csv`.

## Small data

Tuning excess: LightGBM, TPE 50 trials, 5 seeds, 131 datasets. Inner-loop score minus outer score, mean over folds and seeds.

| n_rows | datasets | inner - outer, mean / median | fresh split - outer, mean |
|---|---|---|---|
| 50-200 | 18 | +0.0197 / +0.0092 | +0.0026 |
| 200-500 | 23 | +0.0162 / +0.0106 | +0.0051 |
| 500-1,000 | 21 | +0.0066 / +0.0068 | +0.0016 |
| over 1,000 | 69 | -0.0025 / -0.0000 | -0.0044 |

TabICL against tuned CatBoost, 108 datasets scored by all 21 models:

| n_rows | datasets | mean | median | TabICL ahead |
|---|---|---|---|---|
| up to 500 | 36 | +0.0180 (95 % bootstrap over datasets +0.0095 to +0.0279) | +0.0090 | 29 |
| 500-2,000 | 30 | +0.0456 | +0.0071 | 26 |
| over 2,000 | 42 | +0.0124 | +0.0021 | 35 |

Up to 500 rows, AutoGluon (300 s) against CatBoost: mean +0.0000, ahead on 20, behind on 16. TabICL is ahead of AutoGluon on 28 of 36.

Source: `results/roadmap_small.txt`.

## D. Numbers that the roadmap article uses and the sections above do not carry

Recomputed from `results/` on 2026-12-14 by `results/roadmap_article_checks/check_a.py` to `check_e.py` (shared loader `load.py`; run each from any directory, the output is stored next to the script). Where a table below was first computed in another section the earlier one stands; this section only adds splits and contrasts.

### D1. TabICL against the outer and the tuning score of LightGBM, datasets of 200 rows or fewer

16 of the 108 datasets have 200 rows or fewer. LightGBM: TPE, 50 trials, 5 seeds, mean of `outer`, `search` and `fresh` per dataset (`results/search_inner_all.csv`); TabICL: `mean_prauc` of the 108-dataset frame.

| comparison | mean difference | TabICL ahead |
|---|---|---|
| TabICL - LightGBM outer score | +0.0369 | 16 of 16 |
| TabICL - LightGBM search (tuning) score | +0.0133 | 10 of 16 |
| TabICL - LightGBM fresh-split score | | 15 of 16 |
| LightGBM search - outer | +0.0236 | |
| TabICL - tuned CatBoost | +0.0225 | 13 of 16 |

Source: `results/roadmap_article_checks/check_a.txt` (script `check_a.py`).

### D2. glioma16 and the 500-row subgroup of the feature selection arms

glioma16 (50 rows, 16 features), mean PR AUC per arm: none 0.9042, model 0.8232, model_leaky 0.8801. Per outer fold (none / model / model_leaky): fold 0 0.7546 for all three, fold 1 0.9004 / 0.5764 / 0.8040, fold 2 1.0 for all three, fold 3 0.9617 for all three. All of the gap is in fold 1.

At 500 rows or fewer (40 of the 128 datasets):

| contrast | all 40 | without glioma16 (39) |
|---|---|---|
| model - none, mean [95 % bootstrap over datasets] | -0.0020 [-0.0067, +0.0008], 8 up / 7 down | -0.0000 [-0.0011, +0.0011], 8 up / 6 down |
| filter - none | +0.0015 [+0.0004, +0.0027], ahead 11, behind 1 | +0.0015 [+0.0004, +0.0028] |
| model_leaky - model | +0.0037 [+0.0008, +0.0077] | +0.0024 [+0.0004, +0.0051] |

The most negative leak is hill-valley-with-noise (1,212 rows, 100 features): model_leaky - model = -0.0165.

Source: `results/roadmap_article_checks/check_a.txt`.

### D3. Split-seed study at the level of one dataset

`results/split_seeds.csv`, TabICL - CatBoost per dataset and seed, 30 datasets, 3 seeds. Spread = max minus min over the seeds.

| group | datasets | median SD over seeds | median spread | 90th percentile spread | largest spread | sign changes |
|---|---|---|---|---|---|---|
| all | 30 | 0.0021 | 0.0041 | 0.0332 | 0.0774 | 8 |
| 500 rows or fewer | 10 | 0.0132 | 0.0249 | 0.0339 | 0.0508 | 4 |
| over 500 rows | 20 | 0.0009 | 0.0017 | 0.0293 | 0.0774 | 4 |

CatBoost's own score: median SD over seeds 0.0100 at 500 rows or fewer, 0.0028 over all 30. Per-seed mean TabICL - CatBoost at 500 rows or fewer: 0.0159, 0.0211, 0.0098.

Source: `results/roadmap_article_checks/check_b.txt`.

### D4. Post-release binary datasets (14), against CatBoost

`results/post_release.csv`. Paired differences, bootstrap 10,000 draws over datasets.

| model | mean | interval | median | ahead / behind |
|---|---|---|---|---|
| TabICL | +0.0135 | [+0.0031, +0.0225] | +0.0117 | 13 / 1 |
| TabPFN-3 | +0.0082 | [-0.0039, +0.0172] | +0.0116 | 12 / 2 |
| LightGBM | -0.0035 | [-0.0167, +0.0052] | +0.0020 | 10 / 4 |

Ratio of the post-release mean gap to the same model's mean gap against CatBoost on the 108 datasets: TabICL 0.57 (0.0135 / 0.0235), TabPFN-3 0.37 (0.0082 / 0.0219).

Source: `results/roadmap_article_checks/check_b.txt`.

### D5. Default CatBoost against CatBoost tuned on PR AUC, by size

Default = `catboost_default`, `raw_full`, block 1 of `results/calibration_default_arm.csv` (library defaults, built bare: `build_default` in `scripts/calibration_default_arm.py`). Tuned = "CatBoost (Optuna)". 108 datasets. Difference = tuned minus default.

| rows | datasets | PR AUC mean [95 % bootstrap] | median | tuned ahead / behind | Brier: tuned / default / log-loss tuned | ECE: tuned / default / log-loss tuned |
|---|---|---|---|---|---|---|
| all | 108 | +0.0069 [+0.0031, +0.0110] | +0.0016 | 64 / 40 (p 0.001) | 0.239 / 0.232 / 0.217 | 0.0685 / 0.0583 / 0.0378 |
| up to 500 | 36 | +0.0075 [-0.0006, +0.0166] | -0.0001 | 17 / 19 (p 0.38) | 0.312 / 0.281 / 0.265 | 0.1266 / 0.0924 / 0.0718 |
| up to 200 | 16 | +0.0028 [-0.0087, +0.0152] | +0.0007 | 8 / 8 | 0.312 / 0.268 / 0.255 | 0.1566 / 0.1107 / 0.0947 |
| 200-500 | 20 | +0.0113 [+0.0008, +0.0247] | -0.0006 | 9 / 11 | 0.312 / 0.291 / 0.273 | 0.1026 / 0.0778 / 0.0535 |
| 500-2,000 | 30 | +0.0069 [+0.0001, +0.0141] | +0.0044 | 21 / 8 | 0.312 / 0.311 / 0.292 | 0.0675 / 0.0653 / 0.0337 |
| over 2,000 | 42 | +0.0063 [+0.0020, +0.0113] | +0.0002 | 26 / 13 | 0.125 / 0.133 / 0.123 | 0.0195 / 0.0242 / 0.0116 |

TabICL against default CatBoost at 500 rows or fewer: mean +0.0255, median +0.0174, ahead on 33 of 36 (against tuned CatBoost: +0.0180, +0.0090, 29 of 36). Brier is the multiclass-summed scale of `calibration_metrics.csv`.

Source: `results/roadmap_article_checks/check_c.txt` (script `check_c.py`).

### D6. One table by size band (the size-band figure in the article)

`results/roadmap_article_checks/size_table.csv`, script `check_d.py`. Bands 50-200, 200-500, 500-2,000, over 2,000. 108 datasets: 16 / 20 / 30 / 42. Tuning excess (LightGBM, 131 datasets: 18 / 23 / 38 / 52): +0.0197 / +0.0162 / +0.0018 / -0.0020 (medians +0.0092 / +0.0106 / +0.0017 / 0.0000; fresh split +0.0026 / +0.0051 / -0.0021 / -0.0037). Fold spread, median over datasets of the median over models of the SD of the four fold scores: 0.0517 / 0.0255 / 0.0142 / 0.0028 (means 0.0597 / 0.0304 / 0.0181 / 0.0088). TabICL - tuned CatBoost: median +0.0071 / +0.0096 / +0.0071 / +0.0021, ahead 13 of 16 / 16 of 20 / 26 of 30 / 35 of 42.

### D7. Calibration of TabICL and TabFM split by class count (against CatBoost log loss, raw variant)

| model | task | ECE diff | Brier diff |
|---|---|---|---|
| TabICL | binary (52) | +0.0099, lower on 15, raw p 0.00015 | -0.0279, lower on 37, raw p 0.0013 |
| TabICL | multiclass (56) | -0.0040, raw p 0.62 | -0.0256, raw p 7e-08 |
| TabFM | binary (52) | +0.0034, raw p 0.62 | -0.0270, raw p 7.8e-06 |
| TabFM | multiclass (56) | -0.0053, raw p 0.062 | -0.0311, raw p 1.2e-09 |

Source: `results/roadmap_article_checks/check_e.txt`. The TabICL temperature choice (0.7 in 114 of 120 recorded binary folds) is read from `results/best_params.csv`.

### D8. Serving times at the scale of a small dataset

`results/inference_speed.csv`, mean over the four folds of `predict_1row_s`, range over the four datasets with at most 350 training rows (66, 123, 161, 302):

| model | one call |
|---|---|
| CatBoost | 0.1 to 0.8 ms |
| TabICL | 0.13 to 0.92 s |
| TabPFN-3.5 | 0.65 to 0.90 s |
| TabPFN-3.5-fast | 0.27 to 0.86 s |
| TabFM (MPS) | 0.9 to 2.0 s |
| TabFM (CPU) | 10 to 25 s |

Slowest dataset (volcanoes-c1, 7,500 training rows): TabPFN-3.5 77.8 s, TabPFN-3.5-fast 39.8 s, TabFM (MPS) 66.2 s, TabICL 22.0 s, CatBoost 0.11 ms. `predict_1row_s` is the time of one call that scores one row, not a per-row cost.

### D9. Pointers and web sources

- Size sweep of post-hoc calibrators (isotonic worse than raw at 100 held-out rows or fewer, break-even near 200; Platt helps on binary data from 100; temperature never hurts): `Findings_notes.md`, size-sweep table of the strict-split section (Brier against `raw_A`, datasets of about 2,100 rows or more, C of 50 to 400, boosters tuned on PR AUC).
- Web sources read on 2026-12-14: Elor and Averbuch-Elor (arXiv 2201.08528: threshold optimization gives quality similar to balancing for label metrics); TabICL README FAQ (no tests below 300 samples; TabICLv2 pretrained on 300 to 48K training samples); Google Cloud blog of 2026-09-01 (TabFM in BigQuery in preview); TabPFN-2.5 report (arXiv 2511.08667: base model synthetic only, Real-TabPFN-2.5 tuned on 43 real datasets, deduplicated against TabArena); Hugging Face model card of TabICL v1 checkpoints and AutoGluon's TabICL page (BSD-3-Clause).

## Part 0. Draft against repository

Draft: ~/.sdb-runs/roadmap_article_draft.md (line numbers refer to it). Verdicts: ok / wrong / mixed / no source. Paths relative to SmallDataBenchmarks unless stated.

| claim | line | repository | path | verdict |
|---|---|---|---|---|
| 146 datasets, nested CV 4x4, weighted PR AUC | 1, 19, 45, 75 | 146 as given; 131 after the 15 UCI++ duplicates; 128 after trivial; 108 in the figures | results/datasets.csv, results/roadmap_a1.txt | mixed: 146 is the as-given count, the published tables use 131 (or 108) |
| Friedman then Wilcoxon + Holm, one dataset per observation | 19 | benchmark/stats.py | benchmark/stats.py | ok |
| TabNet and ResNet "at the bottom of the table" | 27 | TabNet last (0.7507); ResNet 0.8234 is above SGD, LogReg, MLP and about equal to SVC (0.8248) | Findings_notes.md cost table (~1583) | wrong for ResNet, ok for TabNet |
| TabNet 0.5946 to 0.7507 after two bug fixes | 27 | 0.5946 is after the first fix (split), 0.7507 after the second (zero gradient steps); pre-fix mean is a mean over survivors | Findings_notes.md 45-65 | mixed: 0.5946 is not the starting point |
| Top tier TabFM 0.8653, 3.5 0.8627, 3.5-fast 0.8608, 3 0.8591, TabICL 0.8574 "each over its own coverage" | 29, 49 | numbers reproduce from the checkpoints, but over different populations (below) | results/ckpt/*.joblib, FoundationModels_notes.md TL;DR | mixed |
| TabPFN-3 0.8591 vs README 0.8571 | 29, 49, alt text | 0.8591 is the mean over all 146 entries (15 duplicates included); 0.8571 over the 131 without duplicates. README, Findings (0.8570 rounded in the cost table) and the FM notes TL;DR (0.8591, never updated when the others moved to 131) disagree | results/ckpt/tabpfn3.joblib | wrong base: 0.8571 is the like-for-like number |
| TabFM 0.8653 and TabICL 0.8574 | 29 | include the 15 duplicates: TabFM 0.8634 on its 111 non-duplicate datasets, TabICL 0.8551 on 127; TabPFN-3.5 and 3.5-fast are 131 without duplicates | results/ckpt/tabfm.joblib, tabicl.joblib | mixed populations; the 0.0079 spread mixes them |
| Spread of the five is 0.0079 | 31 | 0.8653 - 0.8574; on duplicate-free coverage 0.8634 - 0.8551 = 0.0083 | as above | arithmetic ok, populations mixed |
| CatBoost 0.8116, mean rank 3.98 vs 1.94, rank one on 10 vs 56 | 29, 49 | from the earlier 105-dataset table over five models including the removed TabPFN 2.6; TabFM is 0.8386 on that subset, not 0.8653; CatBoost is 0.8342 over its 131 | FoundationModels_notes.md 40-60 | wrong comparison: 0.8116 sits next to numbers from other populations |
| Cost range 4.3 to 34.7 hours "for the same benchmark" | 31 | TabFM 4.3 h on MPS over 126 datasets, TabICL 34.7 h on CPU over 142; README calls the times not comparable | README.md 82, Findings_notes.md 1583 | wrong as stated |
| "The model choice inside the top tier is a cost decision, not an accuracy one" | 31 | TabFM vs TabPFN-3 separates (p = 0.009, 74 of 108); 3.5 vs 3 separates (p = 0.01, 72 of 108) | README.md, FoundationModels_notes.md 250-256 | contradicted |
| Licences (TabPFN weights non-commercial, TabICL BSD-3) | 37 | README note on weights; not re-checked against upstream licence texts here | README.md | not checked |
| Per-row scoring 1.8 s TabICL, 2.0 s 3.5-fast, 0.2 ms CatBoost; worst 78 s (3.5), 66 s (TabFM); 15 datasets | 39 | table matches; the 66 s is TabFM on MPS | FoundationModels_notes.md 137-152 | ok |
| "Half to four fifths" of a test fold per single row | 39 | stated in the notes | FoundationModels_notes.md 154 | ok |
| TabFM median 27 s from 4 fits vs TabICL 148; 2.7x per fit; CPU 8-55x slower | 43 | matches | FoundationModels_notes.md 126-128, 163 | ok |
| "Every TabPFN version scored all 146 datasets it was given" | 45 | 131 of 131 | README.md 142 | wrong denominator |
| TabFM dropped 20, TabICL 4 | 45 | matches (126 and 142 of 146) | README.md 142 | ok |
| Image 2 values (9.2 s TabFM on a GPU, 2.0 to 4.3 s TabPFN, CatBoost 0.8116 Apache-2.0, TabNet 0.7507) | 49 | 9.2 s is MPS; CatBoost 0.8116 is the wrong base (above) | FoundationModels_notes.md | mixed |
| Seasonal baseline: 192 bursts, 48 channels, electricity series | 55 | not in this repository (demo-notebooks tensor_* notebooks) | ~/Projects/demo-notebooks/notebooks/imputation | outside this repo, not checked |
| "I ran eleven selection methods" | 63 | the standalone_tests notebook has 20+ methods in Part 3 and more in Parts 4-7 (MI, F test, IV, mRMR variants, RF/CatBoost importances, drop-column, feature_engine selectors, PIMP, knockoffs, CPSS, ShapRFECV, BorutaShap, PLS, EBM, MultiSURF, ...) | demo-notebooks/notebooks/feature_selection/standalone_tests_feature_selection.ipynb | wrong count; no single "eleven" |
| Univariate tests drop features the model needs | 63 | shown on synthetic generators only; the notebook calls Part 2 an existence proof and says it "says nothing about how often this happens in real data" | same notebook, intro | measured on synthetic data only |
| "A selection step that sits inside the cross-validation rather than before it" | 65 | not measured in these notebooks (selection runs on a 70/30 split with a fresh draw, not inside a CV loop vs before it); Part C closes it | notebooks above, results/feature_selection_arms.csv | not measured before Part C |
| TabNet no score on 26 of 146, FT-Transformer on 79 | 73 | matches | Findings_notes.md 26-27, FT_transformer_notes.md 22 | ok |
| PR AUC floor runs from 0.01 to 0.95 over 146 datasets | 75 | matches | Findings_notes.md 78 | ok |
| TabNet trained on zero gradient steps on 82 datasets | 75 | matches (82 of 146) | Findings_notes.md 50-52 | ok |
| "The AutoML numbers ... were scored with ROC AUC. Rescored with PR AUC on the same runs ..." | 77 | the published AutoGluon and MLJAR numbers were upstream 2020-21 ROC AUC results carried over, never run in this fork; the PR AUC numbers come from a re-run. On the re-run's stored predictions the metric swap moves no AutoML position (Part B: 6/9/15/7 under PR AUC, 6/9/14/7 under ROC AUC) | Findings_notes.md 144-175, results/metric_sensitivity_summary.txt | wrong: not "the same runs", and the metric alone does not reorder them |
| Every foundation model separates from all four frameworks; AutoGluon above classical models | 77 | 20 of 20 foundation-vs-AutoML pairs separate; AutoGluon over CatBoost +0.0126, p 0.002 | FoundationModels_notes.md 214-230 | ok |
| 98.08 percent accuracy, Borderline-SMOTE (collection paper) | 79 | external, not in the repository | n/a | no source here |
| 1,506 blends, none beats the best single model | 85 | 1506 blends of five foundation models and four boosters on 111 datasets; best Holm-adjusted p is 1 | README.md 131, Findings_notes.md 875-890 | ok; the 111 datasets and the model set are not in the draft |
| Not re-tested: SMOTE | 83 | not in the repository | n/a | consistent with the rule |

## What went wrong and what stayed undone

- Part C first start failed 5 s after launch (2026-12-09 22:59), was restarted and then stopped by hand at 23:00 for a code review. The review fixes were applied, Part B rerun, and Part C relaunched at 23:14:13. Every stored unit file is from the relaunch (the oldest is 23:18:02); the run ended 2026-12-10 22:21:47, 23 h 7 min after the relaunch, 512 of 512 units and 0 failed.
- The power guard froze Part C for 49 min on 2026-12-10 (battery below 30 %, 10:44:56 to 11:34:15). Two calibration runs (E4, E5) shared the machine for part of the run. The seconds in `results/feature_selection_arms.csv` are therefore not clean timings. Slowest units: multiple-features folds 7.7 to 14.2 h, plant-species-leaves-shape folds 15.0 to 23.1 h.
- Part B covers 108 of the 128 published datasets: 20 have no predictions from at least one of the 21 models. Its verdict "the decision changes" rests on a swap between two models the test cannot separate (third and fourth place); read it with that.
- Part C used the whole population for the selection-before-split line, not half. The stored hyperparameters were tuned on all features, which favours the arm without selection; the null result is conservative, not neutral.
- A2 and A3 were extractions only, as specified; A2 has no measurement on real data of selection inside against before the cross-validation, which Part C supplies.
- Part 0 is a manual reconciliation of the draft with the repository. Not checked: licence texts against upstream, the 98.08 percent SMOTE figure (external), the electricity and burst numbers (demo-notebooks tensor notebooks, outside this repository). The divergences found are listed, none fixed, as specified: the README (0.8571) and the FM notes TL;DR (0.8591) disagree on TabPFN-3.
- `article.md` and everything outside `results/`, `roadmap_numbers.md` and the Part C files is unchanged.
