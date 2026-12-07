"""Tests for benchmark.models.grid_search and the nested-CV model routing."""
from __future__ import annotations

import re

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from benchmark.models.grid_search import (
    GRID_SEARCH_MODELS,
    TABPFN_VERSIONS,
    build_grid_search,
)
from benchmark import nested_cv
from benchmark.models.registry import MODELS
from benchmark.nested_cv import run_nested_cv
from config import N_TRIALS_NN


class TestBuildGridSearch:
    @pytest.fixture
    def inner_cv(self):
        return StratifiedKFold(n_splits=2, shuffle=True, random_state=0)

    @pytest.mark.parametrize("model_name",
                             ["svc", "logreg", "tabpfn3", "tabpfn35", "tabpfn35fast", "tabicl"])
    def test_returns_grid_search_cv(self, model_name, inner_cv):
        gs = build_grid_search(model_name, inner_cv, cat_cols=[])
        assert isinstance(gs, GridSearchCV)

    def test_raises_for_unknown_model(self, inner_cv):
        with pytest.raises(ValueError, match="not a grid-search model"):
            build_grid_search("random_forest", inner_cv, cat_cols=[])

    @pytest.mark.parametrize("model_name", ["svc", "logreg"])
    def test_no_cat_strategy_without_cat_cols(self, model_name, inner_cv):
        gs = build_grid_search(model_name, inner_cv, cat_cols=[])
        grids = gs.param_grid if isinstance(gs.param_grid, list) else [gs.param_grid]
        for g in grids:
            assert "cat_enc__strategy" not in g

    @pytest.mark.parametrize("model_name", ["svc", "logreg"])
    def test_cat_strategy_present_with_cat_cols(self, model_name, inner_cv):
        gs = build_grid_search(model_name, inner_cv, cat_cols=["col1"])
        grids = gs.param_grid if isinstance(gs.param_grid, list) else [gs.param_grid]
        assert all("cat_enc__strategy" in g for g in grids)

    def test_svc_grid_has_kernel_variants(self, inner_cv):
        gs = build_grid_search("svc", inner_cv, cat_cols=[])
        kernels = {v for g in gs.param_grid for v in g.get("svc__kernel", [])}
        assert "rbf" in kernels
        assert "linear" in kernels

    def test_logreg_grid_has_elasticnet_ratio(self, inner_cv):
        gs = build_grid_search("logreg", inner_cv, cat_cols=[])
        assert "lr__l1_ratio" in gs.param_grid

    @pytest.mark.parametrize("model_name", ["svc", "logreg"])
    def test_fit_and_predict_on_iris(self, model_name, inner_cv, iris_df):
        X, y = iris_df
        gs = build_grid_search(model_name, inner_cv, cat_cols=[])
        gs.fit(X, y)
        proba = gs.predict_proba(X)
        assert proba.shape == (len(X), 3)

    def test_grid_search_models_constant(self):
        assert GRID_SEARCH_MODELS == {"svc", "logreg", "tabicl",
                                      "tabpfn3", "tabpfn35", "tabpfn35fast"}

    def test_tabfm_is_not_a_grid_search_model(self, inner_cv):
        assert "tabfm" not in GRID_SEARCH_MODELS
        with pytest.raises(ValueError, match="not a grid-search model"):
            build_grid_search("tabfm", inner_cv, cat_cols=[])

    @pytest.mark.parametrize(("model_name", "version"), TABPFN_VERSIONS.items())
    def test_tabpfn_keys_pin_their_checkpoint(self, model_name, version, inner_cv):
        """The keys differ only by weights, so the version must be explicit."""
        gs = build_grid_search(model_name, inner_cv, cat_cols=[])
        assert gs.estimator.get_params()["model_version"] == version

    @pytest.mark.parametrize("model_name",
                             ["tabpfn3", "tabpfn35", "tabpfn35fast", "tabicl"])
    def test_torch_models_search_serially(self, model_name, inner_cv):
        assert build_grid_search(model_name, inner_cv, cat_cols=[]).n_jobs == 1

    @pytest.mark.parametrize("model_name", TABPFN_VERSIONS)
    def test_tabpfn_generations_share_one_grid(self, model_name, inner_cv):
        """Same search space, so a difference between them is the weights."""
        gs = build_grid_search(model_name, inner_cv, cat_cols=[])
        assert gs.param_grid == {"n_estimators": [4, 8],
                                 "balance_probabilities": [True, False]}
        assert gs.estimator.get_params()["auto_scale_n_estimators"] is True


class TestModelLimits:
    """Datasets past a model's hard limits are skipped, not fitted."""

    @staticmethod
    def _frame(n_features: int, n_classes: int, n_rows: int = 40):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(
            rng.normal(size=(n_rows, n_features)),
            columns=[f"f{i}" for i in range(n_features)],
        )
        y = np.tile(np.arange(n_classes), n_rows // n_classes + 1)[:n_rows]
        return X, y

    def test_tabfm_skips_many_class_datasets(self):
        X, y = self._frame(n_features=5, n_classes=11, n_rows=44)
        scores, preds, labels, best = run_nested_cv(X, y, "tabfm", cat_cols=[])
        assert all(np.isnan(s) for s in scores)
        assert preds is None and labels is None and best is None

    @pytest.mark.parametrize("model_name", ["tabfm", "tabicl"])
    def test_wide_datasets_are_skipped(self, model_name):
        X, y = self._frame(n_features=500, n_classes=2)
        scores, *_ = run_nested_cv(X, y, model_name, cat_cols=[])
        assert all(np.isnan(s) for s in scores)

    def test_class_limit_is_tabfm_only(self):
        """TabPFN-3 lifted the 10-class cap, and TabICL never had one."""
        assert MODELS["tabfm"].limits["max_classes"] == 10
        assert "max_classes" not in MODELS["tabicl"].limits
        assert MODELS["tabpfn3"].limits == {}


class TestLgbmExtraControls:
    """The control variants must differ from their base only where their name says."""

    @pytest.mark.parametrize(("model_name", "extra", "encoder"), [
        ("lgbm", False, None), ("lgbm_seed1", False, None), ("lgbm_2000", False, None),
        ("lgbm_extra_2000", True, None), ("lgbm_onehot", False, "onehot"),
        ("lgbm_extra_cat", True, "category"), ("lgbm_linear", False, None)])
    def test_build_routes_variant(self, model_name, extra, encoder):
        from benchmark.models.registry import build_final_model
        pipe = build_final_model(model_name, {}, 2, [])
        assert pipe.named_steps["lgbm"].extra_trees is extra
        assert pipe.named_steps["lgbm"].linear_tree is (model_name == "lgbm_linear")
        low = pipe.named_steps.get("low_levels")
        assert (low.mode if low else None) == encoder

    @pytest.mark.parametrize("model_name", ["lgbm_seed1", "lgbm_extra_cat", "extra_trees"])
    def test_runs_end_to_end(self, model_name, monkeypatch):
        monkeypatch.setattr(nested_cv, "N_TRIALS", 2)
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.integers(0, 3, 80).astype(float), "b": rng.normal(size=80)})
        y = (X.a + rng.normal(size=80) > 1).astype(int).to_numpy()
        scores, *_ = run_nested_cv(X, y, model_name, cat_cols=[])
        assert np.all(np.isfinite(scores))

    def test_seed1_samples_other_trials(self, monkeypatch):
        monkeypatch.setattr(nested_cv, "N_TRIALS", 2)
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
        y = (X.a > 0).astype(int).to_numpy()
        base = run_nested_cv(X, y, "lgbm", cat_cols=[])[3]
        assert run_nested_cv(X, y, "lgbm_seed1", cat_cols=[])[3] != base


class TestDartVariants:
    """DART switches the booster and adds its two drop rates; nothing else moves."""

    def test_build_routes_booster(self):
        from benchmark.models.registry import build_final_model
        assert build_final_model("lgbm_dart", {}, 2, []).named_steps["lgbm"].boosting_type == "dart"
        assert build_final_model("lgbm", {}, 2, []).named_steps["lgbm"].boosting_type == "gbdt"
        assert build_final_model("xgboost_dart", {}, 2, []).named_steps["xgb"].booster == "dart"
        assert build_final_model("xgboost_seed1", {}, 2, []).named_steps["xgb"].booster == "gbtree"

    def test_drop_rates_reach_the_booster(self):
        import json
        from benchmark.models.registry import build_final_model
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
        y = (X.a > 0).astype(int).to_numpy()
        lgbm = build_final_model("lgbm_dart", {"n_estimators": 5, "drop_rate": 0.3, "skip_drop": 0.1}, 2, []
                                 ).fit(X, y).named_steps["lgbm"].booster_.params
        assert (lgbm["boosting_type"], lgbm["drop_rate"], lgbm["skip_drop"], lgbm["max_drop"]) == ("dart", 0.3, 0.1, -1)
        xgb = build_final_model("xgboost_dart", {"n_estimators": 5, "rate_drop": 0.3, "skip_drop": 0.1}, 2, []
                                ).fit(X, y).named_steps["xgb"].get_booster()
        booster = json.loads(xgb.save_config())["learner"]["gradient_booster"]
        assert booster["name"] == "dart"
        assert float(booster["dart_train_param"]["rate_drop"]) == pytest.approx(0.3)
        assert float(booster["dart_train_param"]["skip_drop"]) == pytest.approx(0.1)

    @pytest.mark.parametrize(("model_name", "drop_key"), [("lgbm_dart", "drop_rate"), ("xgboost_dart", "rate_drop")])
    def test_runs_end_to_end(self, model_name, drop_key, monkeypatch):
        monkeypatch.setattr(nested_cv, "N_TRIALS", 2)
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
        y = (X.a > 0).astype(int).to_numpy()
        scores, _, _, params = run_nested_cv(X, y, model_name, cat_cols=[])
        assert np.all(np.isfinite(scores))
        assert {drop_key, "skip_drop"} <= set(params[0])


class TestConfOpt:
    """ConfOpt replaces TPE in LightGBM's search; the space and the budget stay LightGBM's.
    Its resume and concurrent folds are tested with TPE's in TestParallelFolds."""

    @pytest.mark.parametrize("key", ["lgbm_confopt", "lgbm_confopt_logloss_unweighted"])
    def test_space_matches_the_objective(self, key):
        X, y = TestParallelFolds._data()
        spec = MODELS[key]
        study = optuna.create_study(direction="maximize")
        study.optimize(lambda t: spec.objective(t, X, y, 2, 2, []), n_trials=1)
        assert study.trials[0].distributions == spec.sampler.args[0]

    def test_dtaci_adapts_only_when_fixed(self):
        """The wrapper's DtACI update never reaches the searcher it predicts with; the
        dtaci keys route it there, so the interval widths move once conformal trials run."""
        def objective(trial):
            p = {n: trial._suggest(n, d) for n, d in MODELS["lgbm_confopt"].sampler.args[0].items()}
            return -(np.log(p["learning_rate"]) + 3) ** 2 - p["num_leaves"] / 1e3

        def alphas(key):
            sampler = MODELS[key].sampler(seed=0)
            optuna.create_study(direction="maximize", sampler=sampler).optimize(objective, n_trials=40)
            return sampler.get_thread_searcher_copy().sampler.fetch_alphas()
        before = MODELS["lgbm_confopt"].sampler(seed=0).get_thread_searcher_copy().sampler.fetch_alphas()
        assert alphas("lgbm_confopt") == before
        assert alphas("lgbm_confopt_dtaci_trials100") != before

    def test_none_reaches_lightgbm_as_none(self):
        from benchmark.models.registry import build_final_model
        pipe = build_final_model("lgbm_confopt", {"class_weight": "none"}, 2, [])
        assert pipe.named_steps["lgbm"].class_weight is None


class TestParallelFolds:
    """Concurrent outer folds and a resumed study must reproduce the sequential, uninterrupted search."""

    @staticmethod
    def _data():
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
        return X, (X.a + 0.5 * X.b > 0).astype(int).to_numpy()

    @pytest.mark.parametrize("model_name", ["lgbm", "xgboost", "lgbm_confopt"])
    def test_parallel_equals_sequential(self, model_name, monkeypatch, tmp_path):
        from dataclasses import replace
        from benchmark.models import registry
        monkeypatch.setattr(nested_cv, "STUDY_DIR", str(tmp_path))
        monkeypatch.setattr(nested_cv, "N_TRIALS", 12)  # past the samplers' 10 random startup trials
        X, y = self._data()
        assert registry.MODELS[model_name].parallel_folds
        parallel = run_nested_cv(X, y, model_name, cat_cols=[], dataset_name="par")
        monkeypatch.setitem(registry.MODELS, model_name,
                            replace(registry.MODELS[model_name], parallel_folds=False))
        sequential = run_nested_cv(X, y, model_name, cat_cols=[], dataset_name="seq")
        assert parallel[0] == sequential[0] and parallel[3] == sequential[3]
        assert all(np.array_equal(p, q) for p, q in zip(parallel[1], sequential[1]))

    @pytest.mark.parametrize("model_name", ["xgboost", "lgbm_confopt"])
    def test_resumed_study_matches_uninterrupted(self, model_name, monkeypatch, tmp_path):
        monkeypatch.setattr(nested_cv, "STUDY_DIR", str(tmp_path))
        X, y = self._data()
        monkeypatch.setattr(nested_cv, "N_TRIALS", 12)
        whole = run_nested_cv(X, y, model_name, cat_cols=[], dataset_name="whole")
        monkeypatch.setattr(nested_cv, "N_TRIALS", 5)
        run_nested_cv(X, y, model_name, cat_cols=[], dataset_name="cut")
        monkeypatch.setattr(nested_cv, "N_TRIALS", 12)
        resumed = run_nested_cv(X, y, model_name, cat_cols=[], dataset_name="cut")
        assert resumed[3] == whole[3] and resumed[0] == whole[0]

    def test_stale_sampler_state_is_not_used(self, monkeypatch, tmp_path, capsys):
        import optuna
        monkeypatch.setattr(nested_cv, "STUDY_DIR", str(tmp_path))
        monkeypatch.setattr(nested_cv, "N_TRIALS", 3)
        X, y = self._data()
        run_nested_cv(X, y, "xgboost", cat_cols=[], dataset_name="d")
        storage = nested_cv._storage("xgboost")
        study = optuna.load_study(study_name="d/fold0", storage=storage)
        study.set_user_attr("sampler", {**study.user_attrs["sampler"], "finished": 2})
        nested_cv._study(nested_cv.MODELS["xgboost"], storage, "d", 0)
        assert "a trial behind" in capsys.readouterr().out

    def test_single_thread_hgb_matches_hgb(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from benchmark.models.build import SingleThreadHGB
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 5))
        y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)
        params = {"max_iter": 50, "random_state": 0}
        assert np.array_equal(SingleThreadHGB(**params).fit(X, y).predict_proba(X),
                              HistGradientBoostingClassifier(**params).fit(X, y).predict_proba(X))


class TestStudyStorage:
    """Stored studies resume a cut-off run; they must not change an uninterrupted one."""

    @pytest.fixture(autouse=True)
    def small_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(nested_cv, "STUDY_DIR", str(tmp_path))
        monkeypatch.setattr(nested_cv, "N_TRIALS", 3)

    @staticmethod
    def _data():
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
        return X, (X.a + rng.normal(size=40) > 0).astype(int).to_numpy()

    @staticmethod
    def _study(fold: int) -> optuna.Study:
        return optuna.load_study(study_name=f"d/fold{fold}", storage=nested_cv._storage("sgd"))

    def _trials(self, fold: int) -> list[dict]:
        return [t.params for t in self._study(fold).trials if t.state.is_finished()]

    def test_stored_run_matches_in_memory(self, monkeypatch):
        """Past TPE's 10 random startup trials, so the model-based sampling is covered too."""
        monkeypatch.setattr(nested_cv, "N_TRIALS", 12)
        X, y = self._data()
        in_memory = run_nested_cv(X, y, "sgd", cat_cols=[])
        stored = run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name="d")
        assert in_memory[3] == stored[3]
        assert in_memory[0] == stored[0]

    def test_rerun_adds_only_the_missing_trials(self, monkeypatch):
        X, y = self._data()
        run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name="d")
        first = [self._trials(fold) for fold in range(4)]
        self._study(0).ask()  # a trial the kill cut off: RUNNING forever, and not counted
        monkeypatch.setattr(nested_cv, "N_TRIALS", 5)
        run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name="d")
        for fold in range(4):
            trials = self._trials(fold)
            assert len(trials) == 5
            assert trials[:3] == first[fold]

    def test_drop_studies_removes_one_dataset(self):
        X, y = self._data()
        for name in ("d", "e"):
            run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name=name)
        nested_cv.drop_studies("sgd", "d")
        names = optuna.study.get_all_study_names(nested_cv._storage("sgd"))
        assert sorted(names) == [f"e/fold{fold}" for fold in range(4)]


class TestRunPrefix:
    """A named run keeps its checkpoints and studies apart from the default ones."""

    def test_paths(self):
        from benchmark.checkpoints import ckpt_path
        assert ckpt_path("lgbm") == "results/ckpt/lgbm.joblib"
        assert ckpt_path("lgbm", "split1") == "results/ckpt/split1/lgbm.joblib"
        assert nested_cv._storage("lgbm", "split1").endswith("/split1/lgbm.db")

    def test_split_seed_changes_the_outer_split(self, monkeypatch):
        monkeypatch.setattr(nested_cv, "N_TRIALS", 2)
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
        y = (X.a > 0).astype(int).to_numpy()
        default = run_nested_cv(X, y, "sgd", cat_cols=[])
        other = run_nested_cv(X, y, "sgd", cat_cols=[], split_seed=1)
        assert any(not np.array_equal(a, b) for a, b in zip(default[2], other[2]))

    def test_named_run_keeps_its_own_checkpoints_and_studies(self, tmp_path, monkeypatch):
        from benchmark import checkpoints
        monkeypatch.setattr(checkpoints, "CKPT_DIR", str(tmp_path / "ckpt"))
        monkeypatch.setattr(nested_cv, "STUDY_DIR", str(tmp_path / "optuna"))
        monkeypatch.setattr(nested_cv, "N_TRIALS", 2)
        for run in ("", "split1"):
            (tmp_path / "ckpt" / run).mkdir(parents=True, exist_ok=True)
            (tmp_path / "ckpt" / run / "sgd.joblib").write_bytes(b"")
        assert checkpoints.available_models() == ["sgd"]
        assert checkpoints.available_models("split1") == ["sgd"]
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
        y = (X.a > 0).astype(int).to_numpy()
        run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name="d")
        run_nested_cv(X, y, "sgd", cat_cols=[], dataset_name="d", split_seed=1, run="split1")
        nested_cv.drop_studies("sgd", "d", run="split1")
        assert optuna.study.get_all_study_names(nested_cv._storage("sgd", "split1")) == []
        assert len(optuna.study.get_all_study_names(nested_cv._storage("sgd"))) == 4


class TestRegistry:
    """Every key resolves to what the runner did before the registry existed."""

    # objective function, its bound keywords, limits, n_trials, sampler seed; None = GridSearch
    EXPECTED = {
        "svc": None, "logreg": None, "tabpfn3": None, "tabpfn35": None, "tabpfn35fast": None,
        "tabicl": None, "tabfm": None,
        "random_forest": ("rf_objective", {}), "extra_trees": ("rf_objective", {"forest": "ExtraTreesClassifier"}),
        "xgboost": ("xgb_objective", {"scoring": "PR"}), "sgd": ("sgd_objective", {}), "catboost": ("catboost_objective", {}),
        "lgbm": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_linear": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "linear_tree": True}),
        "lgbm_extra": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "extra_trees": True}),
        "hgb": ("hgb_objective", {}),
        "xgboost_logloss": ("xgb_objective", {"scoring": "LL"}),
        "catboost_logloss": ("catboost_objective", {"scoring": "LL"}),
        "lgbm_logloss": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_2000": ("lgbm_objective", {"scoring": "PR", "max_trees": 2000, "max_lr": 0.3}),
        "lgbm_extra_2000": ("lgbm_objective", {"scoring": "PR", "max_trees": 2000, "max_lr": 0.3, "extra_trees": True}),
        "lgbm_onehot": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "low_levels": "onehot"}),
        "lgbm_cat": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "low_levels": "category"}),
        "lgbm_extra_onehot": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "extra_trees": True,
                                                 "low_levels": "onehot"}),
        "lgbm_extra_cat": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "extra_trees": True,
                                              "low_levels": "category"}),
        "xgboost_seed1": ("xgb_objective", {"scoring": "PR"}),
        "lgbm_dart": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "dart": True}),
        "lgbm_dart_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "dart": True}),
        "lgbm_wide": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 1.0}),
        "lgbm_dart_wide": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 1.0, "dart": True}),
        "xgboost_dart": ("xgb_objective", {"scoring": "PR", "dart": True}),
        "lgbm_dart_logloss": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3, "dart": True}),
        "lgbm_confopt": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3,
                                            "class_weights": ("balanced", "none")}),
        "lgbm_rerun": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_confopt_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3,
                                                  "class_weights": ("balanced", "none")}),
        "lgbm_trials100": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_confopt_trials100": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3,
                                                      "class_weights": ("balanced", "none")}),
        "lgbm_logloss_unweighted": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3,
                                                       "class_weights": (None,)}),
        "lgbm_confopt_logloss_unweighted": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3,
                                                               "class_weights": ("none",)}),
        "lgbm_logloss_unweighted_seed1": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3,
                                                             "class_weights": (None,)}),
        "lgbm_confopt_logloss_unweighted_seed1": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3,
                                                                     "class_weights": ("none",)}),
        "lgbm_trials100_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_confopt_trials100_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3,
                                                            "class_weights": ("balanced", "none")}),
        "lgbm_seed2": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_seed3": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_seed4": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3}),
        "lgbm_confopt_seed2": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_seed3": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_seed4": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_dtaci_trials100": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_dtaci_trials100_seed1": ("lgbm_objective", {"scoring": "PR", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_logloss": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_confopt_logloss_seed1": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3, "class_weights": ("balanced", "none")}),
        "lgbm_logloss_seed1": ("lgbm_objective", {"scoring": "LL", "max_trees": 500, "max_lr": 0.3}),
        "tabnet": ("tabnet_objective", {}), "ft_transformer": ("ft_transformer_objective", {}),
        "resnet": ("resnet_objective", {}),
        "mlp": ("mlp_objective", {"device": "cpu", "n_threads": 1, "n_jobs": 4}),
        "resnet_cpu": ("resnet_objective", {"device": "cpu", "n_threads": 1, "n_jobs": 4}),
        "mlp_lr1e-2": ("mlp_objective", {"max_lr": 1e-2, "device": "cpu", "n_threads": 1, "n_jobs": 4}),
        "rfmc": ("rfmc_objective", {}),
    }

    @staticmethod
    def _keywords(objective):
        from functools import partial
        from benchmark.metrics import LOG_LOSS_SCORER, PR_AUC_SCORER
        kw = dict(objective.keywords) if isinstance(objective, partial) else {}
        for k, v in kw.items():
            kw[k] = ("PR" if v is PR_AUC_SCORER else "LL" if v is LOG_LOSS_SCORER
                     else v.__name__ if isinstance(v, type) else v)
        return kw

    def test_keys_and_tuners(self):
        assert list(MODELS) == list(self.EXPECTED)
        assert GRID_SEARCH_MODELS == {k for k, s in MODELS.items() if s.grid is not None}
        assert [k for k, s in MODELS.items() if s.grid is None and s.objective is None] == ["tabfm"]

    @pytest.mark.parametrize("key", [k for k, v in EXPECTED.items() if v is not None])
    def test_objective_binding(self, key):
        from functools import partial
        spec = MODELS[key]
        name, keywords = self.EXPECTED[key]
        objective = spec.objective.func if isinstance(spec.objective, partial) else spec.objective
        assert objective.__name__ == name
        assert self._keywords(spec.objective) == keywords
        assert spec.sampler_seed == (int(key[-1]) if re.search(r"_seed\d$", key) else 0)
        assert (spec.sampler is optuna.samplers.TPESampler) == ("confopt" not in key)
        nn = ("tabnet", "ft_transformer", "resnet", "mlp", "resnet_cpu", "mlp_lr1e-2")
        assert spec.n_trials == (100 if "_trials100" in key else N_TRIALS_NN if key in nn else None)

    def test_limits(self):
        assert {k: s.limits for k, s in MODELS.items() if s.limits} == {
            "tabicl": {"max_features": 500}, "tabfm": {"max_features": 500, "max_classes": 10}}

    def test_labels_are_registered(self):
        from benchmark.plots import MODEL_LABELS
        assert set(MODEL_LABELS) <= set(MODELS)


class TestCpuTorchKeys:
    """``mlp`` and ``resnet_cpu``: one thread on the CPU in search and refit, inner folds in loky."""

    @staticmethod
    def _data(n=160):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                          "c": rng.choice(list("xyz"), size=n)})
        y = (X.a + (X.c == "x") + rng.normal(size=n) > 0.5).astype(int).to_numpy()
        return X, y

    @staticmethod
    def _wrappers():
        from benchmark.models.torch_wrappers import MLPWrapper, ResNetWrapper
        kw = dict(cat_cols=["c"], max_epochs=5, patience=3, device="cpu", n_threads=1)
        return [MLPWrapper(n_layers=2, d_layer=32, **kw),
                ResNetWrapper(n_blocks=1, d_main=32, d_hidden=32, **kw)]

    def test_clone_keeps_the_mode(self):
        from sklearn.base import clone
        for model in self._wrappers():
            params = clone(model).get_params()
            assert (params["device"], params["n_threads"]) == ("cpu", 1)

    def test_loky_workers_fit_on_cpu_and_match_the_main_process(self):
        import torch
        from sklearn.model_selection import cross_validate
        X, y = self._data()
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
        threads = torch.get_num_threads()
        for model in self._wrappers():
            par = cross_validate(model, X, y, cv=cv, n_jobs=2, return_estimator=True)
            seq = cross_validate(model, X, y, cv=cv, n_jobs=1, return_estimator=True)
            for est in par["estimator"]:
                assert next(est._model.parameters()).device.type == "cpu"
                assert 1 <= est.best_epoch_ <= est.max_epochs
            for a, b in zip(par["estimator"], seq["estimator"]):
                assert np.array_equal(a.predict_proba(X), b.predict_proba(X))
        assert torch.get_num_threads() == threads

    @pytest.mark.parametrize(("key", "params"), [
        ("mlp", {"n_layers": 2, "d_layer": 64, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-5}),
        ("resnet_cpu", {"n_blocks": 2, "d_main": 64, "d_hidden": 64, "dropout_first": 0.1,
                        "dropout_second": 0.0, "lr": 1e-3, "weight_decay": 1e-5})])
    def test_objective_searches_on_cpu_in_processes(self, key, params, monkeypatch):
        from benchmark.models import objectives
        seen = {}

        def spy(estimator, *args, n_jobs, **kwargs):
            seen.update(estimator.get_params(), n_jobs=n_jobs)
            return np.zeros(4)

        monkeypatch.setattr(objectives, "cross_val_score", spy)
        X, y = self._data()
        MODELS[key].objective(optuna.trial.FixedTrial(params), X, y, None, 2, ["c"])
        assert (seen["device"], seen["n_threads"], seen["n_jobs"]) == ("cpu", 1, 4)
        assert not MODELS[key].parallel_folds

    @pytest.mark.parametrize(("key", "high"), [("mlp", 1e-3), ("mlp_lr1e-2", 1e-2)])
    def test_mlp_lr_bound(self, key, high, monkeypatch):
        from benchmark.models import objectives
        monkeypatch.setattr(objectives, "cross_val_score", lambda *a, **k: np.zeros(4))
        trial = optuna.create_study().ask()
        X, y = self._data()
        MODELS[key].objective(trial, X, y, None, 2, ["c"])
        assert (trial.distributions["lr"].low, trial.distributions["lr"].high) == (1e-5, high)
        assert not MODELS[key].parallel_folds

    def test_refit_is_on_cpu_and_repeats(self):
        X, y = self._data()
        for key, best in [("mlp", {"n_layers": 3, "d_layer": 64, "dropout": 0.1}),
                          ("resnet_cpu", {"n_blocks": 2, "d_main": 64, "d_hidden": 64})]:
            model = MODELS[key].build(best, 2, ["c"])
            assert (model.device, model.n_threads, model.max_epochs) == ("cpu", 1, 400)
            p1 = model.fit(X, y).predict_proba(X)
            assert next(model._model.parameters()).device.type == "cpu"
            assert np.array_equal(p1, model.fit(X, y).predict_proba(X))

    def test_mlp_layers_follow_the_space(self):
        from benchmark.models.torch_wrappers import MLPWrapper
        X, y = self._data()
        model = MLPWrapper(cat_cols=["c"], n_layers=3, d_layer=96, max_epochs=2, device="cpu").fit(X, y)
        assert [blk.linear.out_features for blk in model._model.blocks] == [96, 96, 96]
        assert model._model.blocks[0].linear.in_features == 3

    def test_multiclass(self):
        X, y = self._data()
        y = np.where(X.b > 0.5, 2, y)
        for model in self._wrappers():
            proba = model.fit(X, y).predict_proba(X)
            assert proba.shape == (len(X), 3) and np.allclose(proba.sum(1), 1)

    @pytest.mark.parametrize("model_name", ["mlp", "resnet_cpu"])
    def test_runs_end_to_end(self, model_name, monkeypatch):
        from dataclasses import replace
        from benchmark.models import registry
        monkeypatch.setitem(registry.MODELS, model_name, replace(registry.MODELS[model_name], n_trials=2))
        X, y = self._data()
        scores, _, _, params = run_nested_cv(X, y, model_name, cat_cols=["c"])
        assert np.all(np.isfinite(scores))
        assert set(params[0]) == ({"n_layers", "d_layer", "dropout", "lr", "weight_decay"}
                                  if model_name == "mlp" else
                                  {"n_blocks", "d_main", "d_hidden", "dropout_first",
                                   "dropout_second", "lr", "weight_decay"})


class TestRFMC:
    """random-forest-mc: the C++ engine, the private fit, column order and the key."""

    @staticmethod
    def _data(n=240, k=3):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                          "c": rng.choice(list("xyz"), size=n)})
        score = X.a + (X.c == "x") + 0.5 * rng.normal(size=n)
        y = np.digitize(score, np.quantile(score, np.linspace(0, 1, k + 1)[1:-1]))
        return X, y

    @staticmethod
    def _model(**kw):
        from benchmark.models.wrappers import RFMCWrapper
        return RFMCWrapper(**{"n_trees": 30, "n_train_frac": 0.5, "batch_val_pclass": 10,
                              "max_depth": 6, "class_priors": "train", **kw})

    def test_cpp_engine_is_built(self):
        from random_forest_mc import cpp_model
        assert cpp_model.CPP_AVAILABLE

    @pytest.mark.parametrize("kw", [{}, {"soft_voting": True, "weighted_trees": True, "leaf_alpha": 1.0}])
    def test_private_fit_matches_the_package_fit(self, kw):
        X, y = self._data()
        model = self._model(**kw).fit(X, y)
        forest = model._forest(X.shape[1])
        forest.fit(X.assign(**{model._TARGET: y}))
        public = np.array([[row[str(c)] for c in model.classes_] for row in forest.predict_proba(X)])
        assert np.array_equal(model.predict_proba(X), np.clip(public, 0, 1))

    def test_repeats_across_fits_threads_and_loky_workers(self):
        from joblib import Parallel, delayed
        X, y = self._data()
        p1 = self._model().fit(X, y).predict_proba(X)
        assert np.array_equal(p1, self._model().fit(X, y).predict_proba(X))
        assert np.array_equal(p1, self._model(n_threads=3).fit(X, y).predict_proba(X))
        fit = delayed(lambda m: m.fit(X, y).predict_proba(X))
        for p in Parallel(n_jobs=2, backend="loky")(fit(self._model()) for _ in range(2)):
            assert np.array_equal(p1, p)

    def test_clone_keeps_every_parameter(self):
        from sklearn.base import clone
        model = self._model(soft_voting=True, max_feature="sqrt", n_threads=3)
        assert clone(model).get_params() == model.get_params()

    def test_column_k_is_class_k(self):
        # The package sorts classes as strings ("10" before "2"); a class is placed exactly by "a".
        n = 12 * 30
        rng = np.random.default_rng(0)
        y = np.repeat(np.arange(12), 30)
        X = pd.DataFrame({"a": y + 0.1 * rng.normal(size=n), "b": rng.normal(size=n)})
        proba = self._model(n_trees=50, max_depth=10, soft_voting=True).fit(X, y).predict_proba(X)
        assert proba.shape == (n, 12)
        assert (proba.argmax(axis=1) == y).mean() > 0.9

    @pytest.mark.parametrize("switch", ["soft_voting", "weighted_trees"])
    def test_voting_switches_reach_the_forest(self, switch):
        X, y = self._data()
        off = self._model().fit(X, y).predict_proba(X)
        assert not np.array_equal(off, self._model(**{switch: True}).fit(X, y).predict_proba(X))

    def test_rows_are_probabilities(self):
        X, y = self._data()
        proba = self._model(soft_voting=True).fit(X, y).predict_proba(X)
        assert proba.min() >= 0 and proba.max() <= 1 and np.allclose(proba.sum(1), 1)

    def test_runs_end_to_end(self, monkeypatch):
        from dataclasses import replace
        from benchmark.models import registry
        monkeypatch.setitem(registry.MODELS, "rfmc", replace(registry.MODELS["rfmc"], n_trials=2))
        X, y = self._data()
        scores, _, _, params = run_nested_cv(X, y, "rfmc", cat_cols=["c"])
        assert np.all(np.isfinite(scores))
        assert "n_trees" in params[0]
