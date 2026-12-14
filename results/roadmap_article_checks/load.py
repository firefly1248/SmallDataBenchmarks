# Shared loader for the roadmap-article checks: run the scripts from anywhere, they change into the repository root.
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from benchmark.results import scores, complete_cases
frame = scores(automl=True)
cc = sorted(complete_cases(frame).index)
piv = frame.pivot(index="dataset", columns="model", values="mean_prauc")
piv108 = piv.loc[cc]
meta = pd.read_csv("results/datasets.csv").set_index("dataset")
HERE = Path(__file__).resolve().parent
