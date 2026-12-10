SmallDatasetBenchmarks
======================
Testing machine learning classifiers on small tabular datasets. The original blog post is here: https://www.data-cowboys.com/blog/which-models-are-best-for-small-datasets

## Setup

```bash
uv sync
```

## Experiments

Results are produced in `figures.ipynb`; run `scripts/calibration_repairs.py` first, the notebook reads the calibration population and the per-dataset repairs it writes. Each benchmark uses nested cross-validation (4-fold outer × 4-fold inner) with stratified random splits and fixed seeds. The evaluation metric is **PR AUC** (weighted average precision, OvR), which, unlike ROC AUC, is not inflated by a large majority class. Differences between models are tested with Friedman followed by pairwise Wilcoxon signed-rank with Holm correction, one dataset per observation. Calibration is reported separately as Brier score and top-label ECE, since PR AUC scores ranking only.

| Script | Description |
|---|---|
| `compare_baseline_models.py` | SVC, Logistic Regression, Random Forest — tuned with `GridSearchCV` |
| `optuna_models.py` | SVC, LogReg, TabPFN-3, TabPFN-3.5, TabPFN-3.5-fast, TabICL (GridSearch); TabFM (zero-shot); RF, XGBoost, SGD, LightGBM, LightGBM-linear, CatBoost, HistGradientBoosting, ResNet, TabNet (Optuna TPE, 50 trials per outer fold) |
| `benchmark_autogluon.py` | AutoGluon 1.6.3 with a 300s wall-clock budget per fold (`best_quality` preset, nothing excluded, Ray, `num_cpus=16`) |
| `benchmark_mljar.py` | MLJAR Supervised 1.3.2 with a 300s wall-clock budget per fold (`Compete` mode, `n_jobs=16`) |
| `benchmark_flaml.py` | FLAML 2.7.0 with a 300s wall-clock budget per fold (log loss, `n_jobs=16`) |
| `benchmark_lightautoml.py` | LightAutoML 0.4.2 with a 300s wall-clock budget per fold (`TabularUtilizedAutoML`, log loss on binary tasks, `cpu_limit=16`) |

Foundation-model weights carry their own licences, separate from the code:

| Model | Code | Weights |
|---|---|---|
| TabPFN-3, TabPFN-3.5, TabPFN-3.5-fast | Apache-2.0 | Prior Labs licence: non-commercial and non-production use only, outputs included |
| TabFM | Apache-2.0 | `tabfm-non-commercial-v1.0` |
| TabICL | BSD-3-Clause | BSD-3-Clause |

`results/datasets.csv` gives each dataset's size, features, classes and minority share; `results/best_params.csv` every outer fold's chosen hyperparameters.

The scripts and `figures.ipynb` also read the probability checkpoints, `results/ckpt/` and `results/*_ckpt.joblib`, which are too large for git: they are `checkpoints.tar.xz` (756 MB) in the [checkpoints-2026-11-02 release](https://github.com/firefly1248/SmallDataBenchmarks/releases/tag/checkpoints-2026-11-02); extract it at the repository root. The TabPFN and TabFM predictions in it fall under their weights' non-commercial licences.

The AutoML figures come from the **300s-per-fold** runs (`results/*_sec_300.joblib`, a 20-minute budget per dataset), the budget all four frameworks share. FLAML and LightAutoML were added in October 2026 ([details](Findings_notes.md#flaml-matches-lightgbm-and-xgboost-lightautoml-beats-them-neither-beats-catboost)); AutoGluon and MLJAR were re-run in September 2026 with probabilities stored, and AutoGluon again in October with nothing excluded and Ray ([details](Findings_notes.md#autogluon-re-run-with-nothing-excluded-and-ray)): the 300s numbers published before September were the upstream project's 2020 results, scored by ROC AUC rather than PR AUC, and ranked AutoGluon and MLJAR first — see [Findings_notes.md](Findings_notes.md#the-published-automl-numbers-were-roc-auc). A 1000s MLJAR run also exists (PR AUC, correctly scored) but the matching AutoGluon run was abandoned after 11 datasets, so plotting it would compare the two at different budgets.

FT-Transformer is **not in this iteration**. It and TabNet were previously reported on numbers produced by runs in which they were largely failing to train; TabNet is now measured properly. See [Findings_notes.md](Findings_notes.md#the-bug-that-produced-two-published-results) and [FT_transformer_notes.md](FT_transformer_notes.md).

To reproduce all results sequentially:

```bash
uv run python run_all.py
# AutoGluon must use the venv Python directly (Ray incompatibility with uv run),
# and stdout must be unbuffered to see progress in log files:
PYTHONUNBUFFERED=1 .venv/bin/python -u benchmark_autogluon.py
# LightAutoML pins xgboost<3 and statsmodels<=0.14.0, so it has its own venv.
# torch 2.14 with lightgbm 4.7 deadlocks there on macOS; the file pins the pair
# the main env uses.
uv venv .venv-lama --python 3.11
uv pip install --python .venv-lama/bin/python -r requirements-lightautoml.txt
PYTHONUNBUFFERED=1 .venv-lama/bin/python -u benchmark_lightautoml.py
```

Runs skip the 15 UCI++ duplicates listed in `config.DUPLICATE_DATASETS`, which every
figure drops anyway. After a run, `uv run python -m scripts.check_prevalence_baseline`
lists any (model, dataset) pair scoring no better than predicting the class prior —
the failure that once produced two published results.

### Categorical features

`compare_baseline_models.py` uses one-hot encoding. `optuna_models.py` handles categories properly:
- **CatBoost** — native `cat_features` support
- **TabPFN, TabFM** — native categorical indices
- **TabICL** — auto-detects categorical columns from pandas dtype
- **RF, XGBoost, LightGBM, HistGradientBoosting** — ordinal encoding via `category_encoders` (NaN handled natively)
- **ResNet, TabNet** — ordinal-encode + impute inside the wrapper (ResNet also standardises)
- **SVC, LogReg, SGD** — encoding strategy is a search hyperparameter (ordinal, target, James–Stein, m-estimate, CatBoost encoder)

The AutoML frameworks get the one-hot arrays of `compare_baseline_models.py` (`benchmark.data.load_data`) and infer column types themselves; the single models get the categorical columns (CatBoost natively, LightGBM and XGBoost as ordinal codes).

## Headline

The ranking has a clear top, and cost does not follow it.

**The foundation models are the top tier on their own, and AutoML is not in it.** On the 108 datasets the figures use, the weakest foundation model here, TabPFN-3, beats AutoGluon on 80 (+0.0092, Holm p = 2e-6), and all twenty foundation-versus-AutoML pairs separate. TabFM over CatBoost is +0.0257 on 87 of 108 (p = 1e-10). An earlier version of this README put AutoML first; that rested on AutoML scored by ROC AUC against everything else by PR AUC.

**Below them, AutoGluon heads the rest; LightAutoML beats LightGBM and XGBoost but not CatBoost, and FLAML and MLJAR sit with the boosters.** Over the same 131 datasets AutoGluon scores 0.8464 in 54.8 hours, past its budget ([note](#note-on-autogluon-operational-complexity)), LightAutoML 0.8392 in 36.2 (130 datasets), FLAML 0.8342 in 44.8 and MLJAR 0.8315 in 37.4, against CatBoost's 0.8342 in 116.4. AutoGluon separates from every classical model, CatBoost included (+0.0126, 74 wins of 108, Holm p = 0.002), and from the other three: LightAutoML is the closest (+0.0044, 71 wins, Holm p = 0.03). None of those three separates from CatBoost on the 108 datasets the figures use (over all 131, in a family of 13 comparisons, CatBoost beats FLAML on 85, Holm p 0.04); LightAutoML separates from LightGBM (Holm p = 0.04), XGBoost (0.001) and FLAML (+0.0062, 82 wins, Holm p = 3e-4).

**A new generation of foundation model arrived mid-benchmark; it scores higher and costs more.** Over the same 131 datasets, TabPFN-3.5 scores 0.8627 against TabPFN-3's 0.8571, a gain the test confirms (p = 0.01, 72 wins of 108), in **17.8 hours against 9.7**. TabPFN-3 was first recorded at 63.6 hours; re-run one job at a time it took 9.7, with the same scores to within 0.0001 on average ([details](Findings_notes.md#re-run-one-job-at-a-time-tabpfn-3-costs-a-seventh-of-its-stored-time)). The `v3.5-fast` variant costs 9.3 hours, level with TabPFN-3, for 0.8608, and the test cannot separate it from full 3.5 (p = 0.11). See [FoundationModels_notes.md](FoundationModels_notes.md).

**Foundation models are the cheapest way into the top tier, on the right hardware.** TabFM reaches 0.8653 over its 126 datasets in 4.3 hours, but it ran on MPS while everything else here ran on CPU. At the 8-55x CPU/MPS ratio measured on this machine, larger on larger datasets, that is 34-237 CPU-hours against XGBoost's 7.4, so its time column is not comparable to the rest of the table. On CPU the answer is now TabPFN-3.5-fast at 9.3 hours, ahead of TabICL's 29.8 over the same 131 datasets — and ahead of every AutoML framework at about a quarter of its wall time or less. The four current-generation models span 0.0079, and the test still separates TabFM from TabPFN-3 (p = 0.009, 74 wins of 108) — the gaps are small, not absent.

**The classical models are nearly interchangeable.** Over the same 131 datasets: CatBoost 0.8342, LightGBM-linear 0.8339, Random Forest 0.8320, LightGBM 0.8306, XGBoost 0.8282, HistGradientBoosting 0.8262 — the whole block spans 0.008. The test puts CatBoost above HistGradientBoosting (Holm p = 0.005) and ties it with LightGBM-linear, LightGBM, XGBoost and Random Forest; the 0.0014 gap over Random Forest, won on 71 of 108, clears the raw test (p = 0.003) but not the correction (Holm p = 0.18). Random Forest gets 0.8320 for 7.1 hours (an August run on a loaded machine; the true figure is lower); CatBoost gets +0.002 more for 116.4. sklearn's Extra Trees, a later separate variant outside the figures, score 0.8365 (see Observations). LightGBM-linear, level with CatBoost, costs explainability instead: LightGBM 4.6 has no TreeSHAP for linear trees, which leaves only approximate model-agnostic methods.

Coverage differs by model, and the means and hours above are each over a model's own datasets — 146 for the models that predate the duplicate skip, 131 for CatBoost and the two TabPFN-3.5 variants, fewer where a foundation model refuses a dataset. Where two models are compared on cost, both numbers are over the same 131. Of the 131 datasets a run now covers, 111 are scored by every model; the rest are refused by one foundation model or another on feature or class limits. Every figure below uses complete cases only and states its own `n`. The rank distribution is drawn without the AutoML models and with both the tuned and the untuned entries of SVC, LogReg and Random Forest, while the critical-difference diagram includes AutoML and drops the untuned duplicates (108 datasets, 21 entries).

## Results

### Model performance relative to Random Forest baseline

![Model performance vs RF baseline](figures/model_performance_vs_rf.png)

### Time vs performance

Wall-clock training time per dataset vs mean PR AUC gain over RF.

![Time vs performance](figures/time_performance_tradeoff.png)

### Rank distribution across datasets

How often each model achieves each rank (1 = best on a given dataset).

![Rank distribution](figures/rank_distribution.png)

### Which differences the data supports

Average rank over the datasets every model scores, with a bar over each group the
paired test cannot separate. The top bar spans TabFM, TabPFN-3.5, TabICL and
TabPFN-3.5-fast. A bar requires every pair inside it to be inseparable, so TabPFN-3
falls outside it while sharing the second one: it separates from TabFM and full
TabPFN-3.5. No bar joins a foundation model to anything else. AutoGluon shares no
bar at all. LightAutoML shares one with CatBoost and MLJAR; FLAML shares bars with LightGBM,
XGBoost and HistGradientBoosting but not with CatBoost, ranked below every booster but
HistGradientBoosting.

![Critical difference diagram](figures/critical_difference.png)

### Calibration

PR AUC scores ranking only, so a model can order every case correctly and still be
systematically overconfident. Brier and ECE come from the same stored out-of-fold
predictions, all four AutoML frameworks included.

![Calibration vs performance](figures/calibration.png)

## Observations

- **Cost does not track performance.** The two most expensive models — TabNet (485.3 h) and ResNet (207.7 h) — finish last and fourth from last, both below Random Forest at 7.6 h. CatBoost spends 116.4 h to beat Random Forest by 0.002 over the same 131 datasets. Full ladder in [Findings_notes.md](Findings_notes.md#cost-does-not-track-performance).
- **Foundation models have no shared blind spot.** They match or beat the best of eleven classical models on 109 of 131 datasets (83.2%), and only 3 datasets have any classical model ahead by more than 0.02. An earlier version of this README claimed a blind spot on small imbalanced medical data; that was a scoring bug, described in [Findings_notes.md](Findings_notes.md#label-ordering-silently-changed-the-metric).
- **Ensembling never helped.** Averaging stored predictions — probability, logit and rank — over all 1506 blends of the five foundation models and four boosters fails to beat the best single model. The strongest, a logit average of TabFM and TabPFN-3.5, gains 0.0015 and wins on half the datasets; the best of 1506 tries at p = 0.04, it is nowhere near significant once corrected for them. No booster improves a foundation blend, CatBoost included.
- **Tune boosters on log loss if the probabilities matter.** Selecting on log loss instead of PR AUC cuts ECE by 35-45 % for XGBoost, CatBoost and LightGBM and takes CatBoost to 0.0378, between TabFM's 0.0367 and AutoGluon's 0.0398, with no measurable PR AUC change for CatBoost; XGBoost gives up 0.0025 (not significant after Holm over the four variants here) and LightGBM 0.0028 (Holm p = 0.004). CatBoost also tuned 1.6x faster ([details](Findings_notes.md#tuning-on-log-loss-buys-the-calibration-that-repair-could-not)).
- **Platt on held-out rows repairs PR AUC-tuned boosters; a default ridge penalty on the probability gives the gain back on small calibration sets.** A Platt map fitted on 3/16 of a dataset cuts Brier (summed over classes) by 0.0225 (binary) and 0.0106 (multiclass) for CatBoost, XGBoost and LightGBM tuned on PR AUC (Holm p at most 4e-8) and does nothing for the log-loss twins, which trained on all rows stay 0.004 to 0.007 ahead of the repaired tuned ones; isotonic needs about 200 calibration rows, and on multiclass the held-out rows cost about what the map gains ([details](Findings_notes.md#calibration-on-rows-the-model-never-saw-and-what-it-costs)). Scikit-learn's default `LogisticRegression` on the probability, how a public protocol fits Platt, is worse than Platt on the logit without a penalty by 0.0235 Brier on the tuned boosters and 0.0122 on the twins (41 binary datasets with at least 50 calibration rows), almost all of it below 200 calibration rows; default XGBoost and LightGBM also gain from Platt, default CatBoost gains little and loses with isotonic and Venn-ABERS ([details](Findings_notes.md#platt-with-a-default-ridge-penalty-on-the-probability-loses-001-to-004-brier-below-200-calibration-rows)).
- **FLAML matches LightGBM and XGBoost, LightAutoML beats them, neither beats CatBoost.** FLAML returns one model of its search; the test separates it from neither LightGBM nor XGBoost however they are tuned, it matches CatBoost's mean while CatBoost wins on 85 of 131 datasets (Holm p 0.04), and its ECE (0.0418) is that of log-loss LightGBM and XGBoost. Its time is its 300 s budget, 44.8 h. LightAutoML blends a linear model, LightGBM and CatBoost: it beats LightGBM and XGBoost on either objective (Holm p at most 0.002 over 13 comparisons), and the test cannot separate it from CatBoost. It stays within its budget, 36.2 h of 43.7, and fails on one dataset, `cnae-9`, inside its linear model ([details](Findings_notes.md#flaml-matches-lightgbm-and-xgboost-lightautoml-beats-them-neither-beats-catboost)).
- **Extra Trees splits make LightGBM worse.** With `extra_trees=True` it scores 0.018 lower (Holm p = 0.005, same family of four), and the same against a re-tune with another sampler seed, which moves no dataset by more than 0.05 except 2 (sd 0.011 against 0.054). The median dataset barely moves; the loss sits in 21 datasets that drop more than 0.05, six of them rule-generated such as `nursery-4class` and `monks3`. The cause is measured: LightGBM's random threshold never lands on a feature's top cut, and a two-level feature coded 1/2 is never split at all. One-hot makes `extra_trees` a no-op there but costs plain LightGBM 0.012; 2000 trees recover part of the `hill-valley` losses and none of the rule-generated ones. Leave it off ([details](Findings_notes.md#extra-trees-splits-cost-lightgbm-not-sklearns-forest)). Unlike linear trees, it keeps exact TreeSHAP.
- **sklearn's Extra Trees beat Random Forest.** `ExtraTreesClassifier`, tuned with the Random Forest search space, scores 0.0045 higher (92 ahead, 36 behind, Holm p = 3e-7 over the three Extra Trees control tests) with no detectable change in Brier or ECE over the 108 calibration datasets, which puts it level with CatBoost (+0.002, raw p = 0.08). It is a separate variant, outside the roster of the figures. Its 2.8 h of tuning do not compare with the August Random Forest run ([details](Findings_notes.md#extra-trees-splits-cost-lightgbm-not-sklearns-forest)).
- **DART does not beat tuned LightGBM or XGBoost at 50 trials, 500 trees and a learning rate up to 0.3; XGBoost's DART is slow.** With forced DART dropout LightGBM scores 0.0033 lower than its pooled controls (90 % interval [-0.0068, -0.0008]; 0.0024 with two DART seeds, 0.0016 without the one collapsed `pendigits` fold) and XGBoost 0.0020 lower ([-0.0032, -0.0008], 129 datasets), so a mean gain of 0.001 is excluded for both; the medians are near -0.0002. A learning-rate cap of 1.0 does not help DART on 31 datasets. Under PR AUC selection mean ECE rises from 0.067 to 0.106 for LightGBM and from 0.063 to 0.074 for XGBoost (median rises 0.013 and 0.002). Against seed re-runs with parallel folds, XGBoost's DART tunes at least 43x as long, per-dataset medians from 6x on binary datasets to 62x or more with ten or more classes, and re-predicts every kept tree each round; LightGBM's takes 2.35x ([details](Findings_notes.md#dart-buys-nothing-over-tuned-lightgbm-or-xgboost)).
- **ConfOpt in place of TPE: +0.0016 PR AUC, two thirds of it on five datasets, and worse calibration under PR AUC selection.** LightGBM's search with ConfOpt (OptunaHub wrapper, defaults) instead of TPE, five sampler seeds each, 131 datasets: +0.0016 [+0.0006, +0.0027] averaged over the seeds (p 0.04; p 0.009 on the three seeds added after a two-seed look found no difference; positive in 24 of 25 seed pairings). The median gap is 0.0000; without the five largest gains and losses the mean is +0.0009. ECE rises from 0.068 to 0.077 on the 108 calibration datasets (p 3e-8 over datasets, 0.03 over seeds; clear on two of the five seeds), for a reason not identified; selected on log loss (two seeds) the gap closes on one seed and mostly on the other. The search takes about twice as long in total and four times as long on a median dataset, almost all of it the sampler's 20 s per study run one fold at a time ([details](Findings_notes.md#confopt-gains-00016-pr-auc-over-tpe-two-thirds-of-it-on-five-datasets-and-calibrates-worse-under-pr-auc-selection)).
- **Another outer split keeps the verdicts.** On 30 datasets re-run under two more split seeds, every foundation model beats every booster on every split, and no pair the tests separate changes direction; the two pairs that flip are ties. A model's mean over the 30 moves by up to 0.0044 with the split, so gaps that small do not order close models ([details](Findings_notes.md#another-outer-split-keeps-the-verdicts-not-the-order-of-close-models)).
- **Datasets deposited after TabPFN-3 keep TabPFN-3 and TabICL ahead, by less on average.** On 14 datasets deposited after TabPFN-3's release (for 7 of them the data were public earlier), TabPFN-3 beats LightGBM on 12 (+0.012, Holm p 0.008) and CatBoost on 12 (+0.008, CI crossing zero, Holm p 0.017), and TabICL beats both. The mean gaps are 36 to 60 % of their UCI++ size, but the medians are not smaller: the UCI++ mean leans on a few datasets with very large gaps. These tests cannot separate leakage from how the new datasets differ ([details](Findings_notes.md#datasets-deposited-after-tabpfn-3-keep-tabpfn-3-and-tabicl-ahead-by-less-on-average)).
- **Foundation models are slow to serve.** Fitting them is nearly free; predicting reruns the training rows through the network on every call. One row takes about 2 s on TabPFN-3.5-fast or TabICL and 4 s on TabPFN-3.5, against under a millisecond for a gradient booster (median over 15 datasets, up to 78 s on the largest). See [FoundationModels_notes.md](FoundationModels_notes.md#what-a-fitted-model-costs-to-use).
- **Where foundation models win big is synthetic structured noise**, not small data generally: on `hill-valley-with-noise` CatBoost scores 0.5909 against TabICL's 0.9967.
- **The TabPFN line is the coverage answer.** All three of its versions score every dataset they are given — 131 of 131 — while TabICL refuses 4 and TabFM 20 on feature or class limits. On the 20 datasets TabICL or TabFM refuses, TabPFN beats the best of eleven classical models on 18.
- **PR AUC rank does not predict calibration.** TabFM has the lowest ECE (0.0367); AutoGluon (0.0398) and TabICL (0.0405) are next, in an order that depends on how ECE is binned; FLAML (0.0418), LightAutoML (0.0442) and MLJAR (0.0456) are ahead of every classical model tuned on PR AUC, but all four frameworks select on log loss, and the boosters tuned on log loss (0.0378 to 0.0409) match or beat them. CatBoost was near the bottom at 0.0848 while it started boosting from uniform probabilities rather than the class prior; re-run from the prior it is at 0.0685, behind XGBoost (0.0627) and LightGBM (0.0674), with PR AUC unchanged ([details](Findings_notes.md#catboost-started-from-uniform-probabilities)). Anything that consumes the probability rather than the ordering — a threshold, a cost model, a downstream expected value — gets a different answer from these two rankings.
- **A plain MLP in ResNet's search scores 0.0095 below ResNet on CPU, in 11.8 h against 30.8.** Same loop, 50 trials and ranges, 131 datasets: 0.8095 against 0.8191 (bootstrap interval [-0.0166, -0.0040], p = 3e-4), and below Random Forest (Holm p = 8e-4). Raising the lr bound to 1e-2 changes nothing (+0.0007, p = 0.32). See [details](Findings_notes.md#a-plain-mlp-matched-to-resnet-scores-00095-lower-at-two-fifths-of-the-cpu-cost).
- **Trained-from-scratch neural networks lose.** ResNet spends 207.7 h to land below Random Forest, and TabNet 485.3 h to finish last. The line is not "neural loses" — TabICL is a neural model and is both cheap and strong — but between *trained from scratch on your 1500 rows* and *pretrained, used in context*.
- Non-linear models outperform linear ones even on datasets with fewer than 100 samples.
- Proper categorical feature handling gives a meaningful boost on datasets with string features (~30% of the benchmark).

Method defects found and fixed during this iteration, including two that had produced published numbers, are written up in [Findings_notes.md](Findings_notes.md).

### Known gaps

- The ~10 % of compute already spent on the duplicate datasets is spent. The runners skip them now, which only helps a future run.

### Note on AutoGluon operational complexity

Running AutoGluon reliably in a long CPU benchmark required several non-obvious workarounds:

- **`dynamic_stacking=False` is required.** With the default `best_quality` preset, AutoGluon's stacking phase can consume more time during initialization than the `time_limit` budget allows, causing an `AssertionError` before any model is trained.
- **Model-family exclusions take registry keys.** `excluded_model_types=["NeuralNetFastAI", "NeuralNetTorch"]` passes class names; AutoGluon matches registry keys (`FASTAI`, `NN_TORCH`) and silently ignores anything else. The published 300 s run trained `NeuralNetTorch` despite it, and lacked FastAI only because `fastai` was not installed. The current run installs `fastai` and excludes nothing ([re-run](Findings_notes.md#autogluon-re-run-with-nothing-excluded-and-ray)).
- **Stdout must be unbuffered.** Launch with `python -u` or `PYTHONUNBUFFERED=1`, or background-process output is suppressed entirely.
- **Ray: parallel bagging, occasionally fails.** Without Ray, AutoGluon trains bagging folds one after another (2-5 of 14 cores busy when watched); Ray 2.58.0 runs them in parallel. Under AutoGluon 1.5.0 Ray hung; under 1.6.3 it failed once in 131 datasets, when its workers did not start and the fit raised. Ray workers can outlive a crash and must then be killed before restarting.
- **The budget is soft with Ray and FastAI.** 117 of 131 datasets ran over their 1200 s, 9 by more than double; the run took 54.8 h against the 43.7 h the budget implies. The published run never ran more than 17 s over.

MLJAR and FLAML ran without workarounds; LightAutoML needs its own environment and fails on one dataset. AutoGluon scores higher than all three (Holm p at most 0.03 on the 108 datasets).

## Follow-up projects

[tfm-drift](https://github.com/firefly1248/tfm-drift) tests, with a pre-registered plan, whether the foundation-model lead survives injected and real temporal drift. No primary test was rejected.

## Data

A subset of UCI++: "a huge collection of preprocessed datasets for supervised classification problems in ARFF format"
[![DOI](https://zenodo.org/badge/doi/10.5281/zenodo.13748.svg)](http://dx.doi.org/10.5281/zenodo.13748)

146 datasets, up to 10 000 rows each (larger datasets are subsampled). UCI++ reuses the same data in different configurations; 15 such duplicates are excluded from the figures, and runs now skip them, so a fresh run covers 131 — see [Findings_notes.md](Findings_notes.md#fifteen-datasets-are-duplicates).

A second collection, `--collection post-release`, holds 14 binary datasets deposited after 2026-05-05 (for 7 the data were public earlier) (`datasets/external.csv`: source, date, target, dropped columns and licence, CC0 or CC BY 4.0, per dataset).
