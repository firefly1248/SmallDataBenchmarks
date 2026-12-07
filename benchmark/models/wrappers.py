"""sklearn-style wrappers for the foundation models, CatBoost and random-forest-mc,
which take their categorical columns natively."""
from __future__ import annotations

import logging

import torch  # must precede catboost to win the OpenMP init race
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.base import BaseEstimator, ClassifierMixin

from config import RANDOM_STATE


class TabPFNNativeWrapper(ClassifierMixin, BaseEstimator):
    """Wrap TabPFNClassifier, resolving categorical names to indices at fit time.

    ``model_version`` has no default: the package moves its own default between
    releases, and a checkpoint that does not name its weights cannot be
    reproduced. ``benchmark.models.grid_search.TABPFN_VERSIONS`` holds the keys.

    ``auto_scale_n_estimators`` raises the effective ensemble size on wide
    datasets while leaving the reported ``best_params`` at the requested value.
    """

    def __init__(
        self,
        cat_cols: list[str],
        model_version: str,
        n_estimators: int = 4,
        balance_probabilities: bool = False,
        auto_scale_n_estimators: bool = True,
        device: str = "cpu",
        **tabpfn_params,
    ) -> None:
        self.cat_cols = cat_cols
        self.n_estimators = n_estimators
        self.balance_probabilities = balance_probabilities
        self.model_version = model_version
        self.auto_scale_n_estimators = auto_scale_n_estimators
        self.device = device
        self.tabpfn_params = tabpfn_params

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in self.cat_cols:
            if col in X.columns:
                X[col] = X[col].fillna("missing").astype(str)
        return X

    def _cat_indices(self, X: pd.DataFrame) -> list[int]:
        cols = list(X.columns)
        return [cols.index(c) for c in self.cat_cols if c in cols]

    @staticmethod
    def _patch_tabpfn_auth() -> None:
        """Retry verify_token on network timeout.

        api.priorlabs.ai is occasionally slow, which otherwise surfaces as a
        spurious TabPFNLicenseError mid-run.
        """
        import tabpfn.browser_auth as _ba  # noqa: PLC0415

        if getattr(_ba, "_verify_token_patched", False):
            return

        _orig = _ba.verify_token

        def _robust_verify(token: str, api_url: str) -> "bool | None":
            import urllib.request, urllib.error  # noqa: PLC0415
            url = f"{api_url.rstrip('/')}/protected/"
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            for _ in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return resp.status == 200
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        return False
                    return None
                except Exception:
                    pass
            return None

        _ba.verify_token = _robust_verify
        _ba._verify_token_patched = True  # type: ignore[attr-defined]

    def fit(self, X, y):
        self._patch_tabpfn_auth()
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        X = self._prepare(X)
        self._model = TabPFNClassifier.create_default_for_version(
            ModelVersion(self.model_version),
            n_estimators=self.n_estimators,
            categorical_features_indices=self._cat_indices(X),
            balance_probabilities=self.balance_probabilities,
            ignore_pretraining_limits=True,
            auto_scale_n_estimators=self.auto_scale_n_estimators,
            n_preprocessing_jobs=1,
            device=self.device,
            **{k: v for k, v in self.tabpfn_params.items()
               if k not in ("n_estimators", "balance_probabilities",
                            "ignore_pretraining_limits", "auto_scale_n_estimators",
                            "n_jobs", "n_preprocessing_jobs", "device",
                            "model_version")},
        )
        self._model.fit(X, y)
        self.classes_ = self._model.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self._model.predict_proba(self._prepare(X))

    def predict(self, X) -> np.ndarray:
        return self._model.predict(self._prepare(X))

    def get_params(self, deep: bool = True) -> dict:
        params: dict = {
            "cat_cols": self.cat_cols,
            "n_estimators": self.n_estimators,
            "balance_probabilities": self.balance_probabilities,
            "model_version": self.model_version,
            "auto_scale_n_estimators": self.auto_scale_n_estimators,
            "device": self.device,
        }
        params.update(self.tabpfn_params)
        return params

    def set_params(self, **params) -> "TabPFNNativeWrapper":
        self.cat_cols = params.pop("cat_cols", self.cat_cols)
        self.n_estimators = params.pop("n_estimators", self.n_estimators)
        self.balance_probabilities = params.pop("balance_probabilities",
                                                self.balance_probabilities)
        self.model_version = params.pop("model_version", self.model_version)
        self.auto_scale_n_estimators = params.pop("auto_scale_n_estimators",
                                                  self.auto_scale_n_estimators)
        self.device = params.pop("device", self.device)
        self.tabpfn_params.update(params)
        return self


class TabICLNativeWrapper(ClassifierMixin, BaseEstimator):
    """Wrap TabICLClassifier, which preprocesses and auto-detects cats itself.

    Device defaults to CPU: MPS segfaults when the benchmark runs detached in
    the background on Apple silicon, though it works interactively.

    ``batch_size`` is 4 against a library default of 8, to cap peak memory on
    this 24 GB machine. Predictions are unaffected. ``cat_cols`` is unused,
    kept for parity with the other native wrappers.
    """

    def __init__(
        self,
        cat_cols: list[str],
        n_estimators: int = 8,
        softmax_temperature: float = 0.9,
        device: str = "cpu",
        batch_size: int = 4,
        **tabicl_params,
    ) -> None:
        self.cat_cols = cat_cols
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.device = device
        self.batch_size = batch_size
        self.tabicl_params = tabicl_params

    def fit(self, X, y):
        from tabicl import TabICLClassifier
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self._model = TabICLClassifier(
            n_estimators=self.n_estimators,
            softmax_temperature=self.softmax_temperature,
            device=self.device,
            batch_size=self.batch_size,
            **{k: v for k, v in self.tabicl_params.items()
               if k not in ("n_estimators", "softmax_temperature", "device", "batch_size")},
        )
        self._model.fit(X, y)
        self.classes_ = self._model.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return self._model.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return self._model.predict(X)

    def get_params(self, deep: bool = True) -> dict:
        params: dict = {
            "cat_cols": self.cat_cols,
            "n_estimators": self.n_estimators,
            "softmax_temperature": self.softmax_temperature,
            "device": self.device,
            "batch_size": self.batch_size,
        }
        params.update(self.tabicl_params)
        return params

    def set_params(self, **params) -> "TabICLNativeWrapper":
        self.cat_cols = params.pop("cat_cols", self.cat_cols)
        self.n_estimators = params.pop("n_estimators", self.n_estimators)
        self.softmax_temperature = params.pop("softmax_temperature",
                                              self.softmax_temperature)
        self.device = params.pop("device", self.device)
        self.batch_size = params.pop("batch_size", self.batch_size)
        self.tabicl_params.update(params)
        return self


class TabFMNativeWrapper(ClassifierMixin, BaseEstimator):
    """Wrap TabFMClassifier (Google's 1.6B-parameter tabular foundation model).

    Auto-detects cats from dtype; ``cat_cols`` is unused, kept for parity.

    ``n_estimators`` is 4 against a library default of 32, and ``max_num_rows``
    caps in-context rows at 5000 since memory is superlinear in context length
    — that cap binds on 22 of the 126 eligible datasets. ``device`` reaches the
    checkpoint loader, not the classifier, which runs where the weights landed;
    CPU is 8-55x slower. Measurements: FoundationModels_notes.md.
    """

    def __init__(
        self,
        cat_cols: list[str],
        n_estimators: int = 4,
        max_num_rows: int = 5000,
        device: str = "mps",
        random_state: int | None = None,
    ) -> None:
        self.cat_cols = cat_cols
        self.n_estimators = n_estimators
        self.max_num_rows = max_num_rows
        self.device = device
        self.random_state = random_state

    def fit(self, X, y):
        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        self._model = TabFMClassifier(
            model=tabfm_v1_0_0.load(model_type="classification", device=self.device),
            n_estimators=self.n_estimators,
            max_num_rows=self.max_num_rows,
            random_state=self.random_state,
        )
        self._model.fit(X, y)
        self.classes_ = self._model.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return self._model.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        return self._model.predict(X)


class CatBoostNativeWrapper(ClassifierMixin, BaseEstimator):
    """Wrap CatBoostClassifier to use native ``cat_features`` from DataFrame cols.

    ``ClassifierMixin`` must precede ``BaseEstimator`` in the MRO so sklearn
    1.7's ``get_tags()`` identifies this as a classifier.
    """

    def __init__(self, cat_cols: list[str], prior_start: bool = True, **catboost_params) -> None:
        self.cat_cols = cat_cols
        self.prior_start = prior_start
        self.catboost_params = catboost_params

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in self.cat_cols:
            if col in X.columns:
                X[col] = X[col].fillna("missing").astype(str)
        return X

    def _cat_indices(self, X: pd.DataFrame) -> list[int]:
        return [i for i, col in enumerate(X.columns) if col in self.cat_cols]

    def _pool(self, X, y=None) -> Pool:
        X = self._prepare(X)
        baseline = None if self._init is None else np.tile(self._init, (len(X), 1))
        return Pool(X, y, cat_features=self._cat_indices(X), baseline=baseline)

    def fit(self, X, y):
        # Boost from the training prior, as XGBoost 3.2 and LightGBM 4.6 do for
        # binary and multiclass alike. CatBoost starts from uniform probabilities,
        # and an undertrained fit (free under PR AUC tuning) stays near its start.
        # boost_from_average does this for Logloss only; a baseline covers
        # MultiClass too. prior_start=False reproduces the uniform start.
        self._init = None
        if self.prior_start:
            _, counts = np.unique(y, return_counts=True)
            log_prior = np.log(counts / counts.sum())
            # Branch on the loss, not the fold: a multiclass fold can hold two
            # classes. Logloss takes one raw score, the log-odds of the second;
            # MultiClass one per class. No other loss is supported here.
            loss = self.catboost_params["loss_function"]
            self._init = log_prior[1:] - log_prior[0] if loss == "Logloss" else log_prior
        self._model = CatBoostClassifier(**self.catboost_params)
        self._model.fit(self._pool(X, y))
        self.classes_ = self._model.classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self._model.predict_proba(self._pool(X))

    def predict(self, X) -> np.ndarray:
        return self._model.predict(self._pool(X))

    def get_params(self, deep: bool = True) -> dict:
        params: dict = {"cat_cols": self.cat_cols, "prior_start": self.prior_start}
        params.update(self.catboost_params)
        return params

    def set_params(self, **params) -> "CatBoostNativeWrapper":
        self.cat_cols = params.pop("cat_cols", self.cat_cols)
        self.prior_start = params.pop("prior_start", self.prior_start)
        self.catboost_params.update(params)
        return self


class RFMCWrapper(ClassifierMixin, BaseEstimator):
    """random-forest-mc 1.6.0 on its C++ engine: each tree is grown on a class-balanced
    batch and kept, among up to ``max_discard_trees`` candidates, by its accuracy on
    held-out rows of each class. Categorical (object) columns are split natively.

    ``max_feature`` is "sqrt", "log2" or "all" of the feature count; each tree draws its
    feature count from [2, that]. ``soft_voting`` and ``weighted_trees`` are not
    constructor arguments of the package and are set on the forest. ``class_priors="train"``
    rescales the aggregated class scores by the training class shares, the package's
    correction for its balanced batches.

    ``fit`` drives the engine directly: the package's ``fit()`` then copies every tree into
    Python objects that prediction never reads, most of its time and memory. A test keeps
    the two identical.
    """

    _TARGET = "__rfmc_target__"

    def __init__(self, n_trees: int = 16, n_train_frac: float | None = None,
                 batch_val_pclass: int = 10, max_feature: str = "all", max_depth: int | None = None,
                 min_samples_split: int = 1, split_supervision: int = 0, leaf_alpha: float = 0.0,
                 soft_voting: bool = False, weighted_trees: bool = False,
                 class_priors: str | None = None, n_threads: int = 1) -> None:
        self.n_trees = n_trees
        self.n_train_frac = n_train_frac
        self.batch_val_pclass = batch_val_pclass
        self.max_feature = max_feature
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.split_supervision = split_supervision
        self.leaf_alpha = leaf_alpha
        self.soft_voting = soft_voting
        self.weighted_trees = weighted_trees
        self.class_priors = class_priors
        self.n_threads = n_threads

    def _forest(self, n_features: int):
        from random_forest_mc import RandomForestMC
        k = {"sqrt": int(np.sqrt(n_features)), "log2": int(np.log2(n_features)),
             "all": n_features}[self.max_feature]
        forest = RandomForestMC(
            engine="cpp", target_col=self._TARGET, n_trees=self.n_trees,
            n_train_frac=self.n_train_frac, batch_val_pclass=self.batch_val_pclass,
            max_feature=max(2, k), max_depth=self.max_depth,
            min_samples_split=self.min_samples_split, split_supervision=self.split_supervision,
            leaf_alpha=self.leaf_alpha, class_priors=self.class_priors,
            n_threads=self.n_threads, random_seed=RANDOM_STATE)
        forest.setSoftVoting(self.soft_voting)
        forest.setWeightedTrees(self.weighted_trees)
        return forest

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.forest_ = self._forest(X.shape[1])
        data = X.reset_index(drop=True).assign(**{self._TARGET: np.asarray(y)})
        # process_dataset warns on every call that rows with missing values were dropped
        # (none are: the datasets have no missing values), through the root logger.
        previous = logging.root.manager.disable
        logging.disable(logging.WARNING)
        try:
            self.forest_.process_dataset(data)
        finally:
            logging.disable(previous)
        self.forest_._sync_params_to_cpp()
        self.forest_._cpp_engine.fit(self.forest_._X, self.forest_._y, self.n_threads)
        return self

    def predict_proba(self, X) -> np.ndarray:
        rows = self.forest_.predict_proba(X.reset_index(drop=True))
        # Rows can sum to 1 + 2e-16, which brier_score_loss rejects.
        return np.clip([[row[str(c)] for c in self.classes_] for row in rows], 0.0, 1.0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
