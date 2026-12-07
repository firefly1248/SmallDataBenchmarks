"""Optuna search objectives, all ``(trial, X_train, y_train, inner_cv, n_classes, cat_cols)``
plus the keyword arguments the registry binds for a variant."""
from __future__ import annotations

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from benchmark.encoding import (
    CAT_STRATEGIES_LINEAR, CAT_STRATEGY_TREE, CatFeaturesEncoder,
    IMPUTER_STRATEGIES, SCALERS_LIST, _build_imputer, _build_scaler,
)
from benchmark.metrics import PR_AUC_SCORER
from benchmark.models.build import build_hgb, build_lgbm, build_xgboost
from benchmark.models.wrappers import CatBoostNativeWrapper, RFMCWrapper
from config import INNER_FIT_THREADS, N_INNER_FOLDS, N_JOBS, RANDOM_STATE


def rf_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                 forest=RandomForestClassifier) -> float:
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 500),
        "max_depth":         trial.suggest_int("max_depth", 2, 32),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "class_weight":      trial.suggest_categorical("class_weight", ["balanced", None]),
    }
    model = Pipeline([
        ("cat_enc", CatFeaturesEncoder(strategy=CAT_STRATEGY_TREE)),
        ("rf", forest(**params, random_state=RANDOM_STATE, n_jobs=INNER_FIT_THREADS)),
    ])
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=N_JOBS)))


def rfmc_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols) -> float:
    """random-forest-mc with its prior correction fixed on; executed as rf_objective."""
    params = {
        "n_trees":           trial.suggest_int("n_trees", 50, 500),
        "n_train_frac":      trial.suggest_float("n_train_frac", 0.05, 0.9),
        "batch_val_pclass":  trial.suggest_int("batch_val_pclass", 5, 50),
        "max_feature":       trial.suggest_categorical("max_feature", ["sqrt", "log2", "all"]),
        "max_depth":         trial.suggest_int("max_depth", 2, 16),
        "min_samples_split": trial.suggest_int("min_samples_split", 1, 10),
        "split_supervision": trial.suggest_categorical("split_supervision", [0, 1, 2]),
        "leaf_alpha":        trial.suggest_float("leaf_alpha", 0.0, 2.0),
        "soft_voting":       trial.suggest_categorical("soft_voting", [True, False]),
        "weighted_trees":    trial.suggest_categorical("weighted_trees", [True, False]),
    }
    model = RFMCWrapper(**params, class_priors="train", n_threads=INNER_FIT_THREADS)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=N_JOBS)))


def xgb_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                  scoring=PR_AUC_SCORER, dart=False) -> float:
    params = {
        "learning_rate":    trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "n_estimators":     trial.suggest_int("n_estimators", 50, 500),
        "max_depth":        trial.suggest_int("max_depth", 2, 10),
        "subsample":        trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma":            trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
    if dart:
        params["rate_drop"] = trial.suggest_float("rate_drop", 0.01, 0.5, log=True)
        params["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.5)
    model = build_xgboost(params, n_classes, cat_cols, dart=dart, n_jobs=1)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=scoring, n_jobs=N_JOBS)))


def sgd_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols) -> float:
    cat_strategy = trial.suggest_categorical("cat_strategy", CAT_STRATEGIES_LINEAR)
    imputer_strategy = trial.suggest_categorical("imputer", IMPUTER_STRATEGIES)
    scaler_name = trial.suggest_categorical("scaler", SCALERS_LIST)
    penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"])
    params = {
        "loss":          trial.suggest_categorical("loss", ["modified_huber", "log_loss"]),
        "alpha":         trial.suggest_float("alpha", 1e-6, 1e2, log=True),
        "penalty":       penalty,
        # 'optimal' produces NaN at very small alpha.
        "learning_rate": trial.suggest_categorical("learning_rate",
                                                   ["constant", "invscaling", "adaptive"]),
        "eta0":          trial.suggest_float("eta0", 1e-4, 1.0, log=True),
        "class_weight":  trial.suggest_categorical("class_weight", ["balanced", None]),
    }
    # l1_ratio is meaningless outside elasticnet.
    if penalty == "elasticnet":
        params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)
    model = Pipeline([
        ("cat_enc", CatFeaturesEncoder(strategy=cat_strategy)),
        ("imputer", _build_imputer(imputer_strategy)),
        ("scaler",  _build_scaler(scaler_name)),
        ("sgd",     SGDClassifier(**params, max_iter=1000, tol=1e-3,
                                  random_state=RANDOM_STATE, n_jobs=1)),
    ])
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=N_JOBS)))


def catboost_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                       scoring=PR_AUC_SCORER) -> float:
    params = {
        "learning_rate":      trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "depth":              trial.suggest_int("depth", 2, 10),
        "l2_leaf_reg":        trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "n_estimators":       trial.suggest_int("n_estimators", 50, 500),
        "bootstrap_type":     "Bernoulli",  # required to use subsample
        "subsample":          trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bylevel":  trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf", 1, 20),
        "random_strength":    trial.suggest_float("random_strength", 0.0, 10.0),
    }
    loss_function = "Logloss" if n_classes == 2 else "MultiClass"
    model = CatBoostNativeWrapper(
        cat_cols=cat_cols, loss_function=loss_function,
        random_state=RANDOM_STATE, verbose=0, thread_count=INNER_FIT_THREADS, **params,
    )
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=scoring, n_jobs=N_JOBS)))


def tabnet_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols) -> float:
    from benchmark.models.torch_wrappers import TabNetNativeWrapper
    params = {
        "n_d":           trial.suggest_int("n_d", 8, 64, step=8),
        "n_a":           trial.suggest_int("n_a", 8, 64, step=8),
        "n_steps":       trial.suggest_int("n_steps", 3, 10),
        "gamma":         trial.suggest_float("gamma", 1.0, 2.0),
        "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-3, log=True),
        "mask_type":     trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
        "lr":            trial.suggest_float("lr", 1e-3, 1e-1, log=True),
        "n_independent": trial.suggest_int("n_independent", 1, 4),
        "n_shared":      trial.suggest_int("n_shared", 1, 4),
    }
    model = TabNetNativeWrapper(cat_cols=cat_cols, max_epochs=200, patience=15, **params)
    # Below 1600 rows every inner fit lands on CPU, so the folds can run in
    # parallel; larger data trains on MPS, which the folds would contend for.
    n_jobs = N_INNER_FOLDS if len(X_train) < 1600 else 1
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=n_jobs)))


def ft_transformer_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols) -> float:
    from benchmark.models.torch_wrappers import FTTransformerWrapper
    d_token = trial.suggest_categorical("d_token", [64, 96, 128, 192, 256])
    params = {
        "d_token":            d_token,
        "n_blocks":           trial.suggest_int("n_blocks", 1, 6),
        "attention_dropout":  trial.suggest_float("attention_dropout", 0.0, 0.5),
        "ffn_d_hidden":       trial.suggest_int("ffn_d_hidden", 64, 512, step=32),
        "ffn_dropout":        trial.suggest_float("ffn_dropout", 0.0, 0.5),
        "residual_dropout":   trial.suggest_float("residual_dropout", 0.0, 0.3),
        "lr":                 trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "weight_decay":       trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    model = FTTransformerWrapper(cat_cols=cat_cols, max_epochs=200, patience=16, **params)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=1)))


def resnet_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                     device=None, n_threads=None, n_jobs=1) -> float:
    from benchmark.models.torch_wrappers import ResNetWrapper
    params = {
        "n_blocks":        trial.suggest_int("n_blocks", 1, 8),
        "d_main":          trial.suggest_int("d_main", 64, 512, step=32),
        "d_hidden":        trial.suggest_int("d_hidden", 64, 512, step=32),
        "dropout_first":   trial.suggest_float("dropout_first", 0.0, 0.5),
        "dropout_second":  trial.suggest_float("dropout_second", 0.0, 0.3),
        "lr":              trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "weight_decay":    trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    model = ResNetWrapper(cat_cols=cat_cols, max_epochs=200, patience=16,
                          device=device, n_threads=n_threads, **params)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=n_jobs)))


def mlp_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                  device=None, n_threads=None, n_jobs=1, max_lr=1e-3) -> float:
    """ResNet's depth, width, lr and weight-decay ranges; one layer per ResNet block."""
    from benchmark.models.torch_wrappers import MLPWrapper
    params = {
        "n_layers":     trial.suggest_int("n_layers", 1, 8),
        "d_layer":      trial.suggest_int("d_layer", 64, 512, step=32),
        "dropout":      trial.suggest_float("dropout", 0.0, 0.5),
        "lr":           trial.suggest_float("lr", 1e-5, max_lr, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    model = MLPWrapper(cat_cols=cat_cols, max_epochs=200, patience=16,
                       device=device, n_threads=n_threads, **params)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=n_jobs)))


def hgb_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols) -> float:
    params = {
        "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_iter":          trial.suggest_int("max_iter", 50, 500),
        "max_leaf_nodes":    trial.suggest_int("max_leaf_nodes", 15, 255),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 50),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-8, 10.0, log=True),
        "class_weight":      trial.suggest_categorical("class_weight", ["balanced", None]),
    }
    model = build_hgb(params, n_classes, cat_cols)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=PR_AUC_SCORER, n_jobs=N_JOBS)))


def lgbm_space(class_weights=("balanced", None)) -> dict:
    """``lgbm_objective``'s plain search space as distributions, for a sampler that
    needs it up front (ConfOpt). A test checks the two agree."""
    return {
        "learning_rate":     optuna.distributions.FloatDistribution(1e-3, 0.3, log=True),
        "n_estimators":      optuna.distributions.IntDistribution(50, 500),
        "num_leaves":        optuna.distributions.IntDistribution(8, 256),
        "min_child_samples": optuna.distributions.IntDistribution(5, 100),
        "subsample":         optuna.distributions.FloatDistribution(0.4, 1.0),
        "colsample_bytree":  optuna.distributions.FloatDistribution(0.4, 1.0),
        "reg_alpha":         optuna.distributions.FloatDistribution(1e-8, 10.0, log=True),
        "reg_lambda":        optuna.distributions.FloatDistribution(1e-8, 10.0, log=True),
        "class_weight":      optuna.distributions.CategoricalDistribution(list(class_weights)),
    }


def lgbm_objective(trial, X_train, y_train, inner_cv, n_classes, cat_cols,
                   linear_tree=False, extra_trees=False, low_levels=None, dart=False,
                   scoring=PR_AUC_SCORER, max_trees=500, max_lr=0.3, class_weights=("balanced", None)) -> float:
    max_leaves = 128 if linear_tree else 256
    max_child  = 50  if linear_tree else 100
    params = {
        "learning_rate":    trial.suggest_float("learning_rate", 1e-3, max_lr, log=True),
        "n_estimators":     trial.suggest_int("n_estimators", 50, max_trees),
        "num_leaves":       trial.suggest_int("num_leaves", 8, max_leaves),
        "min_child_samples":trial.suggest_int("min_child_samples", 5, max_child),
        "subsample":        trial.suggest_float("subsample", 0.4, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "class_weight":     trial.suggest_categorical("class_weight", list(class_weights)),
    }
    if linear_tree:
        params["linear_lambda"] = trial.suggest_float("linear_lambda", 1e-4, 10.0, log=True)
    if dart:
        params["drop_rate"] = trial.suggest_float("drop_rate", 0.01, 0.5, log=True)
        params["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.5)
    model = build_lgbm(params, n_classes, cat_cols, linear_tree=linear_tree,
                       extra_trees=extra_trees, low_levels=low_levels, dart=dart, n_jobs=1)
    return float(np.mean(cross_val_score(model, X_train, y_train,
                                         cv=inner_cv, scoring=scoring, n_jobs=N_JOBS)))
