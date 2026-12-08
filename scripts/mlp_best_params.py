"""The MLP's chosen hyperparameters per outer fold, in the columns of results/best_params.csv
(mlp_calibration_plan.md, A4.5). export_best_params.py rewrites the whole tracked file from
every checkpoint on disk, so it is not used.

Usage: uv run python -m scripts.mlp_best_params
"""
import joblib
import pandas as pd

from benchmark.checkpoints import ckpt_path

OUTPUT = "results/mlp_best_params.csv"

rows = [dict(model="mlp", dataset=dataset, fold=fold, param=k, value=v)
        for dataset, entry in joblib.load(ckpt_path("mlp")).items()
        for fold, params in enumerate(entry["best_params"])
        for k, v in params.items()]
pd.DataFrame(rows).to_csv(OUTPUT, index=False)
print(f"Saved {OUTPUT}: {len(rows)} rows")
