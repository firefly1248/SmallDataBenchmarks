# Plan: add random-forest-mc

## Question

Does RF-MC (`random-forest-mc` 1.6.0, "Random Forest with Tree Selection Monte Carlo Based") match sklearn's Random Forest on PR AUC? And how good are its probabilities, given that it builds every tree on a class-balanced batch?

Reference over the 131 datasets: the stored Random Forest scores 0.8320 in 7.1 h. Calibration is read on the 108-dataset calibration population.

## The method, as the code does it

- **Batches.** Each tree draws `n_train` rows per class for fitting and `n_val` rows per class for selection.
  - `n_train` is 10, or `n_train_frac` times the smallest class when that is larger.
  - `n_val` is `batch_val_pclass`, capped at the smallest class minus `n_train`.
  - So the smallest class in the training fold caps every tree, and most majority-class rows go unused in any one tree.
- **Selection.** With the default `get_best_tree=True` the threshold stays at 1.0. A slot redraws only the feature subset, up to `max_discard_trees=10` times, then keeps the candidate with the best validation accuracy if it reaches 1/K + 0.05; otherwise it redraws the batches, and after 100 attempts it keeps the best. A tree therefore costs up to about 10 builds. Its weight under `weighted_trees` is that same selection accuracy, so it is optimistic.
- **No selection on tiny classes.** When the smallest class in an inner training fold has 10 rows or fewer, `n_val` is 0, every candidate scores 1.0 and the first is kept.
  - In the 4x4 CV this happens on 5 datasets: kr-vs-k, the two plant-species sets, robot-failure-lp1 and movement-libras-10.
  - Up to 29 datasets have at most 20 rows in that class, and so get only a few validation rows.
  - Their refit on the outer fold has 2-3 validation rows per class, so search and refit differ in kind there.
- **Prior correction.** The leaves estimate balanced-class posteriors. `class_priors="train"` multiplies the aggregated forest probabilities by the training class shares and renormalises (C++ `predict_row_proba`, after voting).
  - For a binary target the map is strictly monotone: AP is identical to 16 digits.
  - The map can be undone exactly from stored predictions.
- **Other switches.** `leaf_alpha` is Laplace smoothing. Soft voting and score-weighted trees are set through `setSoftVoting` and `setWeightedTrees` after construction, not as constructor arguments; `predict_proba` re-reads them on every call.
- **Data handling.**
  - Categoricals are native, as strings.
  - Rows with missing values are dropped at fit. None of the 131 datasets has any after loading.
  - Classes are sorted as strings (`"0", "1", "10", "2"`), and probabilities come back as dicts keyed by those strings.
- **Engine.** There is a C++ engine (`engine="cpp"`). Output is identical at 1 and 4 threads.
  - Its public `fit()` then converts every tree to Python objects. That is 60-75 % of the fit time and most of the peak memory: 2.1 GB against 0.27 GB on magic at the top of the space. Prediction does not use those objects.
  - A fitted model cannot be pickled.

## Probe (4-fold CV, no tuning, scratch venv: Python 3.12, pandas 3.1)

This is motivation, not evidence: the configs were picked by hand on the same folds, against an untuned RF.

| Dataset | RF 500 trees | RF-MC package defaults | RF-MC config B | B + prior correction |
|---|---|---|---|---|
| bupa | 0.786 / 0.369 / 0.105 | 0.723 / 0.451 / 0.055 | 0.791 / 0.382 / 0.113 | 0.791 / 0.372 / 0.098 |
| contraceptive-method-choice | 0.562 / 0.609 / 0.129 | 0.469 / 0.657 / 0.089 | 0.587 / 0.583 / 0.037 | 0.588 / 0.562 / 0.051 |
| bank-marketing | 0.561 / 0.139 / 0.018 | 0.344 / 0.341 / 0.125 | 0.493 / 0.296 / 0.042 | 0.493 / 0.158 / 0.034 |
| abalone-11class | 0.256 / 0.821 / 0.101 | 0.223 / 0.877 / 0.113 | 0.267 / 0.830 / 0.042 | 0.270 / 0.799 / 0.044 |

Cells are PR AUC / Brier / ECE. Config B: 300 trees, `n_train_frac` 0.5, `batch_val_pclass` 50, `split_supervision` 1, soft voting.

- On package defaults (16 trees, hard voting) it is far below RF. Config B beats untuned RF on PR AUC on three of the four and trails on bank-marketing.
- The prior correction leaves binary PR AUC unchanged and lowers Brier on all four. ECE moves both ways.
- `leaf_alpha=1.0` worsened Brier and ECE on all four.
- `selection="ensemble"` was 8-10x slower and scored lower, so it stays out on cost.

## Key

One key, `rfmc`, selected on PR AUC like `random_forest`:

- TPE with 50 trials (`N_TRIALS`), sampler seed `RANDOM_STATE`.
- C++ engine, `random_seed=RANDOM_STATE`.
- `class_priors="train"` is fixed. It is the package's documented correction for its own sampling, and on binary data a PR AUC search could only pick it at random. The uncorrected probabilities are recovered from the stored predictions as a diagnostic. The correction is part of the model, not a fitted calibrator.

A log-loss arm (`rfmc_logloss`, with `random_forest_logloss` as its control) was dropped after the smoke run, about 20 h of compute. Our data sits mostly outside the method's niche, large imbalanced sets with an abundant majority class: the smallest class in an inner fold has a median of 60 rows, so a tree sees at most 44 % of the training rows on the median dataset. Whether balanced batches calibrate better under log-loss selection stays open.

## Search space

| Parameter | Range | Note |
|---|---|---|
| `n_trees` | int 50-500 | RF's range |
| `n_train_frac` | float 0.05-0.9 | floor of 10 rows per class |
| `batch_val_pclass` | int 5-50 | shares the smallest class with `n_train` |
| `max_feature` | {sqrt, log2, all} of the feature count | RF's `max_features` choices; each tree's feature count is uniform in [2, this] |
| `max_depth` | int 2-16 | depth past about log2(K · n_train) + 1 never binds |
| `min_samples_split` | int 1-10 | the package's minimum child size, not sklearn's node size; at 10 rows per class, 10 or more gives one-leaf trees |
| `split_supervision` | {0, 1, 2} | |
| `leaf_alpha` | float 0-2 | |
| `soft_voting` | {True, False} | set after construction |
| `weighted_trees` | {True, False} | set after construction |

Fixed at the defaults: `selection="per_tree"`, `get_best_tree`, `max_discard_trees`, `score_split`, `split_rule`, `split_lookahead`, `feature_sampling`, `tree_weighting`, `missing_strategy`, `tau_floor_eps`, `max_tree_attempts`, and `categorical_split="mode"` (it acts on only 16 of the 131 datasets).

## Code changes

- **Dependency.** `pyproject.toml` and `uv.lock` get `random-forest-mc==1.6.0`.
  - PyPI has no macOS wheel, so uv builds the sdist: C++17 with nanobind, about 8 s on Python 3.11.
  - `engine="auto"` falls back to pure Python silently when the build fails, so the wrapper asks for `engine="cpp"` and a test checks that it imports.
  - The package is a week old and has one author.
- **New `RFMCWrapper(ClassifierMixin, BaseEstimator)`.** It holds hyperparameters only, with no hand-written `get_params`.
  - `fit` builds the engine and calls `process_dataset` followed by `_cpp_engine.fit(X, y, n_threads)`. This skips the Python tree copies. It was verified bit-identical to the public `fit()` on a categorical multiclass sample, and a test keeps that equality, since it uses private attributes behind the exact pin.
  - `fit` sets the voting switches and silences the package's per-fit "rows dropped" warning.
  - `predict_proba` maps columns by `str(k)` for k in 0..K-1 and clips to [0, 1]: rows sum to 1 + 2e-16, which `brier_score_loss` rejects.
- **Other files.**
  - `objectives.py`: `rfmc_objective`.
  - `build.py`: `build_rfmc`.
  - `registry.py`: the `rfmc` key.
- **Execution mode.** As for `random_forest`: inner folds in loky processes, outer folds sequential, `INNER_FIT_THREADS` (3) engine threads per search fit and `N_JOBS` at refit. The draft said one thread per fit; `random_forest` in fact runs these counts, and RF-MC output does not depend on the thread count (tested).
- **Tests:**
  - the `cpp` engine imports;
  - the private fit equals the public one;
  - repeat fits are identical, in-process and in a loky worker;
  - `clone` of an unfitted wrapper keeps every parameter;
  - with 12 classes, column k is label k;
  - toggling each voting switch changes the output;
  - an end-to-end run with `n_trials=2`.

The code is written in a worktree under `~/.sdb-runs` while the MLP chain runs. It enters the repository only after the chain ends, since nothing gets edited under a running job.

## Before the full run

1. Tests, then the code commit, with the owner's approval of that commit.
2. A smoke run (`--run smoke`, `KEEP_STUDIES=1`) for `rfmc` on 6 datasets chosen for this method's risks:
   - `plant-species-leaves-margin`: 100 classes, no selection;
   - `kr-vs-k`: the smallest inner class;
   - `letter`: string class order;
   - `bank-marketing`: categorical and imbalanced;
   - `eeg-eye-state`: 10k balanced rows, the cost driver;
   - `arcene`: 10 000 features.
3. Projection from the smoke times, and a gate: an RF-MC key projected above 24 h wall, or a peak memory that does not fit 4 processes in 24 GB, means I come back with options instead of launching.
4. The full run of `rfmc`.
   - Check that nothing else holds the machine, then: one job at a time, power guard restarted, done-markers anchored.
   - After it, `grep -E "Trial [0-9]+ failed with (value|parameters)"`.

The smoke run took 65 min on the 6 datasets, 1.94x the stored RF time on them (0.09x on kr-vs-k to 3.0x on letter), with a peak of 5.3 GB summed RSS. Projection: about 14 h, at worst about 21 h.

## Analysis

**PR AUC** is paired over the 131 datasets: the mean difference with a 95 % bootstrap CI, the Wilcoxon p and wins. One Holm family of two covers `rfmc` against `random_forest` and against `extra_trees`.

If the label is added, the Holm p quoted in Findings is this family's, and the all-models family's p for the same pair is stated beside it.

**Calibration** is read on the 108-dataset population, `rfmc` against `random_forest` (both selected on PR AUC). Brier is the one primary test. Top-label ECE and the signed confidence gap are secondary and reported with raw p.

The isotonic and Venn-ABERS repairs are run for `rfmc`. This needs an extra-sources option in `scripts/calibration_repairs.py`: today it reads labelled models only and rewrites the published population and repair table. The new source writes to a separate file and leaves both untouched.

**Diagnostics**, without p-values:

- Brier and ECE with the prior correction undone;
- picked `n_train_frac`, `leaf_alpha` and voting switches;
- PR AUC difference and ECE by imbalance bucket, to show whether RF-MC loses inside its niche or outside it;
- PR AUC and Brier on the 5 datasets searched without selection, and on the 29 with at most 20 rows in the smallest inner class.

## Known asymmetries

- RF uses `CatFeaturesEncoder`; RF-MC uses its own categorical splits. Each gets its native handling.
- RF searches `class_weight` and `min_samples_leaf`; RF-MC is balanced by construction and searches 10 dimensions against RF's 6, with the same 50 trials.
- The stored Random Forest ran in August. Its scores repeat, but its 7.1 h is not a like-for-like time. The cost row reports `rfmc`'s own hours.

## Publishing

The decision on an "RF-MC (Optuna)" label is taken after the results:

- If RF-MC trails both `random_forest` and `extra_trees` on PR AUC, it stays a control row, like `lgbm_extra`. The published figures then do not move.
- Otherwise the label goes into the publishing commit, with the list of changed Holm verdicts and of trivial datasets that re-enter (`results.py:77`).

Findings, README and the cost row follow, each with the owner's approval.

## Out of scope

- `selection="ensemble"`, `featImportanceMC` and threshold tuning.
- Merging forests and incremental training.
- A package-defaults key: tuned against tuned answers the question.

## Deviations

- The repairs of `rfmc` are computed in `scripts/rfmc_effect.py` and written to `results/rfmc_effect.csv`, not through an extra-sources option in `scripts/calibration_repairs.py`. The published population and repair table stay untouched either way.
