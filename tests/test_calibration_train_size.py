import numpy as np

from scripts.calibration_train_size import stratified_order


def test_every_prefix_is_stratified_and_deterministic():
    y = np.array([0] * 900 + [1] * 100)
    order = stratified_order(y, np.random.default_rng(0))
    assert sorted(order) == list(range(1000))
    for n in (100, 500, 900):
        share = y[order[:n]].mean()
        assert abs(share - 0.1) < 0.02
    assert np.array_equal(order, stratified_order(y, np.random.default_rng(0)))


def test_report_with_full_rows_whose_size_differs_by_split():
    import pandas as pd

    from scripts.calibration_train_size import ARMS, VARIANTS, report

    rows = []
    for model in (m for models in ARMS.values() for m in models):
        for d in ("a", "b"):
            for size, n_a in (("500", 500), ("3000", 3000), ("full", 4162)):
                for q in range(4):
                    for v in ("raw",) + VARIANTS:
                        rows.append(dict(model=model, dataset=d, q=q, size=size, n_a=n_a + (size == "full") * (q > 1),
                                         c_min=1500, variant=v, ece=0.02, brier=0.2 - 0.01 * (v != "raw"),
                                         ece_c=0.021 if v == "raw" else float("nan")))
    text = "\n".join(report(pd.DataFrame(rows)))
    assert text.count("full") >= 2 * len(ARMS)
