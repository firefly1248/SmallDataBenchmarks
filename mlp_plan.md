# Plan: add an MLP, matched to ResNet

## Question

Does a plain MLP do better or worse than ResNet when everything except the architecture is the same? And what does it cost?

Baseline over the 131 non-duplicate datasets the new keys cover: the stored ResNet takes 183.8 h and scores 0.8193 mean PR AUC; Random Forest scores 0.8320 in 7.1 h.

## Decisions

1. **ResNet control:** a full `resnet_cpu` run, behind its own cost gate. Taken as the default.
2. **Ordinal codes:** kept raw in both models, as the stored ResNet has them. A standardised-codes control on the 16 categorical datasets (about 6 % of the cost) can follow if wanted.
3. **TabM or RealMLP:** not part of this plan. It answers a different question, changes the lock, and its evidence starts at about 500 training rows, while 43 of the 131 datasets have at most 535 rows. It is a separate decision after the matched pair.

## Fixed by the owner

- Model: `rtdl.MLP.make_baseline(d_in, d_layers, dropout, d_out)` from rtdl 0.14.0.dev5. It uses Linear-ReLU-Dropout, with no normalisation and no skips.
- Training loop: `_train_rtdl`. That means AdamW at a fixed lr, early stopping on log loss over a stratified holdout, and batch 256. Search runs 200 epochs with patience 16; the refit runs 400 with patience 24.
- Budget: 50 TPE trials (`N_TRIALS_NN`), sampler seed `RANDOM_STATE`.
- Depth and width: the ranges of `resnet_objective`.

Inputs follow from the same parity: ResNet's `_Preprocessor` (decision 2).

## Search space

| MLP parameter | Range | ResNet counterpart |
|---|---|---|
| `n_layers` | int 1-8, `d_layers = [d_layer] * n_layers` | `n_blocks` 1-8 |
| `d_layer` | int 64-512, step 32 | `d_main` 64-512, step 32 |
| `dropout` | float 0.0-0.5 | `dropout_first` 0.0-0.5 |
| `lr` | 1e-5 to 1e-3, log | same |
| `weight_decay` | 1e-6 to 1e-3, log | same |

Each MLP layer stands in for one ResNet block. This is the range Gorishniy et al. (2021, arXiv 2106.11959, Tables 14-15) gave both models on datasets of this size. Two layers per block (2-16 layers) was rejected: it doubles the cost and leaves the paper's range. In quick fits 16 layers did train, though no better than 8.

The ranges match in names, not capacity. At 8 x 512 the MLP has 1.85M parameters against ResNet's 4.22M. The MLP tunes 5 parameters against ResNet's 7, so 50 trials cover its space more densely, a small advantage for it.

## Execution mode

Both new keys run:

- **On CPU, one torch thread per fit.** The wrappers take `device` and `n_threads`. `fit` sets `torch.set_num_threads(n_threads)` and restores the old value afterwards. Loky workers default to 3 threads each, so this is needed.
- **Inner folds in 4 loky processes,** as `tabnet_objective` already does for small data (`cross_val_score(n_jobs=N_INNER_FOLDS)`), with `parallel_folds=False`.

Why: on synthetic timings one thread is faster than MPS for small and mid configurations, and ten threads slower than one. The gain comes mostly from the four processes, about 3x. At the top of the space (8 x 512) MPS is 1.15-1.6x faster per epoch, which makes `resnet_cpu` the uncertain cost.

On CPU at a fixed thread count, repeated fits are bit-identical, including in a loky worker against the main process. CPU and MPS give different models for the same seed. No systematic effect on score is expected, but individual scores change.

## ResNet control

**`resnet_cpu`** is `resnet` with the same space, loop, trials and seeds, run in the MLP's mode. It gives:

- a like-for-like time;
- a score for the primary pair with no device difference;
- with `resnet_cpu` against the stored `resnet`, the re-run difference of one model. It serves as the noise floor for the MLP gap.

The stored 183.8 h also carries machine load: the run went at 1.31-1.58x its usual rate while cores were stolen. The gap from `resnet_cpu` is therefore an upper bound on the execution-mode share, not a measurement of it.

## Code changes

- `torch_wrappers.py`:
  - `_train_rtdl` takes `device=None`; `None` keeps today's behaviour, including the MPS-to-CPU fallbacks. It also returns the epoch of the restored weights.
  - `ResNetWrapper` gets `device=None` and `n_threads=None`. Its hand-written `get_params` is replaced by sklearn's default, which reads the constructor, so `clone` in `cross_val_score` cannot drop them. The fitted wrapper keeps the best epoch as `best_epoch_`; the epochs run are `min(best_epoch_ + patience, max_epochs)`.
  - New `MLPWrapper`, sharing preprocessing, label handling and predict with `ResNetWrapper` through a common base. Only the module differs.
- `objectives.py`: `mlp_objective` with the space above. Both it and `resnet_objective` take `device`, `n_threads` and `n_jobs` as bound arguments.
- `build.py`: `build_mlp` with 400/24. `build_resnet` takes `device` and `n_threads`, so the `resnet_cpu` refit also runs on CPU: every reported score comes from the refit.
- `registry.py`: keys `mlp` and `resnet_cpu`, both bound through `partial` in objective and build.
- Tests:
  - `resnet` predictions do not move: a one-off script (`~/.sdb-runs/mlp/golden_resnet.py`, outside the suite, since the MPS reference is machine-specific) against a reference captured at HEAD, on the MPS path and the CPU fallback above 500 features. Max difference 0.0.
  - `clone` keeps `device` and `n_threads`. Each key's objective hands `cross_val_score` a CPU, one-thread model with `n_jobs=4`, and its folds stay sequential. A model fitted in a loky worker, and one built by `spec.build`, has its parameters on CPU.
  - a CPU fit repeated in one process, and one in a loky worker, equals the main-process fit.
  - search-space plumbing, and label order handled as in `ResNetWrapper`.

The "MLP (Optuna)" label in `benchmark/plots.py` is not added with the code. It goes into the publishing commit (see Publishing). `resnet_cpu` stays unlabelled, like the lgbm control keys, and the analysis reads it from its checkpoint.

## Before the full run

1. Run the tests. The code commit goes in only with the owner's approval of that commit. Nothing gets edited under a running job: loky workers re-import modules from disk.
2. Smoke run with `--run smoke` and `KEEP_STUDIES=1`, so that nothing lands in the real checkpoints, on 5 datasets: about 300, about 1500 and 10000 rows, one with categoricals, and `cnae-9` (wide, and already on the CPU fallback in the stored run).
3. Projection: for each size bucket, the smoke time over the stored ResNet time on the same datasets, times the stored bucket total over 131.
4. Gate, per key, on wall hours: `mlp` above 24 h or `resnet_cpu` above 40 h means I come back with the options rather than launching that key. For `resnet_cpu` the options are a stratified subset of about 25 datasets, or a re-time on 6. For `mlp`, every lever (epoch cap, lr floor, fewer trials) breaks parity.
5. Chain: `mlp`, then `resnet_cpu`. One job at a time, power guard restarted, done-markers anchored.
6. After each key: `grep -E "Trial [0-9]+ failed with (value|parameters)"` on its log, stderr included. `catch=(Exception,)` turns a broken loky pool or an OOM into a failed trial ("failed with value None") that still counts toward the 50.

## Cost

Three independent estimates from synthetic step timings, for 4 processes:

| | MLP CPU-h | MLP wall | `resnet_cpu` CPU-h | `resnet_cpu` wall |
|---|---|---|---|---|
| A | 32 | 8-12 | - | - |
| B (146 datasets) | 26-39 | 8-12 | 52-76 | 16-24 |
| C | 40 | 13-16 | 140-170 | 46-58 |

They disagree on `resnet_cpu` by 3x, because of the MPS-versus-CPU speed at 8 x 512. The smoke run settles it. Datasets above 5000 rows carry about 61 % of the cost.

## Analysis

Primary: `mlp` against `resnet_cpu`, paired over all 131 datasets, with the current 128-dataset figure set as a sensitivity row. The set is fixed now, so it does not depend on the MLP's own scores. Reported:

- the mean difference, with a 95 % paired bootstrap CI and a Wilcoxon p;
- wins per model.

"Separable" requires both a CI that excludes 0 and p < 0.05, as in "Which headline gaps the data actually supports". The spread of `resnet_cpu` minus `resnet` per dataset is reported beside it as the noise floor.

Secondary, one Holm family:

- `mlp` against the stored `resnet`;
- `resnet_cpu` against the stored `resnet`, the re-run difference.

Diagnostics, read after and reported descriptively, without p-values:

- the picked lr for both models: the share at or above 6.3e-4 (the top tenth of the log range) and at or below 1.6e-5. Under the prior each is 10 %; the stored ResNet gives 12.7 % and 10.6 %.
- picked depth (share at 7-8 layers) and parameter count;
- best epoch at refit, recomputed by refitting from the stored `best_params`, since CPU fits repeat exactly;
- the 16 categorical datasets and the 43 with at most 535 rows. At batch 256, such a dataset gets one optimiser step per epoch in the search.

## Known asymmetries

- **Against the MLP:**
  - no normalisation, so the raw ordinal codes reach it unscaled. ResNet's first layer is also a plain Linear, so ResNet is only partly protected.
  - the lr range is shared and caps at 1e-3, against Gorishniy 2021's 1e-2. On one synthetic dataset, with one seed, the MLP at 1e-5 scored 0.739 against 0.856 at 1e-3; ResNet scored 0.823 against 0.871.
  - If more than 25 % of the MLP's picks land in the top tenth of the lr range, a control `mlp_lr1e-2` restricted to those datasets can measure the effect. The owner decides after the run.
- **For the MLP:** a smaller space for the same 50 trials.
- **Shared:** the loss has no class weights. The refit holds out about 15 % for stopping, 20 % below about 130 rows; `glioma16` stops on 5 holdout rows in the search and 7 at the refit.

## Publishing

Adding the "MLP (Optuna)" label changes more than one row:

- The Wilcoxon-Holm family grows from 190 to 210 pairs, so every published Holm p moves (the README has verdicts at 0.03-0.04), along with the Friedman ranks and the CD diagram.
- `benchmark/results.py:77` drops a dataset only while every labelled model scores at least 0.99 on it. Three datasets are dropped today: `wine`, `banknote-authentication` and `twonorm`. If the MLP falls below 0.99 on any of them, that dataset re-enters and every figure mean moves.

Before the publishing commit, I list the changed Holm verdicts and the re-entered datasets, and re-check the README and Findings numbers. The label, a Findings section, a README line and a cost-table row follow. The cost row sits beside `resnet_cpu`, over 131 datasets. Each commit needs the owner's approval.

Recorded with the results: torch 2.10.0 (unpinned in pyproject, locked in uv.lock) and one thread per fit.

## Out of scope

- TabM, RealMLP and their HPO.
- PLR embeddings, ensembling the top trials, class weights.
- Any change to `resnet`'s stored results.
