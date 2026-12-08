"""Tests of calibration_strict_split_plan.md: splits, the honest-fit guard, controls, averaged variants,
the contrast helpers, the independent audit code."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from benchmark.calibration import brier_score, expected_calibration_error
from benchmark.metrics import pr_auc_score
from config import N_INNER_FOLDS, RANDOM_STATE
import scripts.calibration_strict_split as ss


def labels_of(n, n_classes, seed=0):
    return np.random.default_rng(seed).integers(0, n_classes, n)


def scores_of(y, n_classes, seed, sharp=2.0):
    """Class scores of a scorer that is right more often than not and overconfident."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(len(y), n_classes))
    logits[np.arange(len(y)), y] += 0.8
    e = np.exp(sharp * logits)
    return e / e.sum(axis=1, keepdims=True)


def synthetic_entry(n_classes=2, n_folds=4, c=160, test=100, a=300, seed=0):
    """One split's stored entry: per outer fold C and test class scores and labels, and A's."""
    rng = np.random.default_rng(seed)
    entry = {"C_idx": [], "C_scores": [], "C_labels": [], "test_scores": [], "A_labels": [], "A_scores": [], "time": 1.0}
    test_labels = []
    for f in range(n_folds):
        yc, yt, ya = (labels_of(n, n_classes, int(rng.integers(1_000_000))) for n in (c, test, a))
        entry["C_idx"].append(np.arange(c))
        entry["C_labels"].append(yc), entry["C_scores"].append(scores_of(yc, n_classes, f))
        entry["test_scores"].append(scores_of(yt, n_classes, 100 + f))
        entry["A_labels"].append(ya)
        entry["A_scores"].append(np.eye(n_classes)[ya] * 0.9 + 0.1 / n_classes)  # overfit: near-perfect on A
        test_labels.append(yt)
    return entry, test_labels


class TestSplits:
    def test_a_and_c_partition_the_training_part_and_every_row_is_c_once_per_block(self):
        y = labels_of(400, 3)
        for block in (0, 1, 2):
            splits = ss.split_indices(y, block)
            seen = np.concatenate([c for _, c in splits])
            assert sorted(seen) == list(range(400))
            for a, c in splits:
                assert not set(a) & set(c) and len(a) + len(c) == 400

    def test_is_deterministic_and_blocks_differ(self):
        y = labels_of(400, 3)
        assert all((a[1] == b[1]).all() for a, b in zip(ss.split_indices(y, 1), ss.split_indices(y, 1)))
        assert not all((a[1] == b[1]).all() for a, b in zip(ss.split_indices(y, 1), ss.split_indices(y, 2)))

    def test_block_zero_is_the_search_split_of_B4(self):
        y = labels_of(400, 3)
        inner = StratifiedKFold(N_INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        for (a, c), (a4, c4) in zip(ss.split_indices(y, 0), inner.split(np.zeros((400, 2)), y)):
            assert (a == a4).all() and (c == c4).all()

    def test_a_is_nine_sixteenths_and_c_three_sixteenths_of_the_dataset(self):
        n = 1600
        a, c = ss.split_indices(labels_of(n * 3 // 4, 2), 1)[0]
        assert len(a) == 9 * n // 16 and len(c) == 3 * n // 16


class TestCoverage:
    def test_flags_a_class_missing_from_a_or_c(self):
        y = np.r_[np.zeros(300), np.ones(300), [2]].astype(int)  # one row of class 2
        profile = ss.label_profile(y)
        assert not profile["covered_1"] and profile["min_class_c"] == 0

    def test_passes_when_every_class_has_enough_rows(self):
        profile = ss.label_profile(labels_of(800, 3))
        assert profile["covered_0"] and profile["covered_1"] and profile["covered_2"]
        assert profile["c_min"] == 150 and profile["n_classes"] == 3


class TestHonestFit:
    def test_each_calibrator_is_fitted_on_the_stored_c_scores_only(self, monkeypatch):
        entry, _ = synthetic_entry()
        seen = []
        real = dict(ss.FITS)
        monkeypatch.setattr(ss, "FITS", {n: (lambda p, y, n=n: (seen.append((n, p, y)), real[n](p, y))[1]) for n in real})
        ss.split_variants(entry, tuple(real))
        assert len(seen) == len(real) * 4
        for (name, p, y), (f, name2) in zip(seen, [(f, n) for n in real for f in range(4)]):
            assert name == name2 and np.array_equal(p, entry["C_scores"][f]) and np.array_equal(y, entry["C_labels"][f])

    def test_a_subset_is_fitted_on_exactly_those_rows(self, monkeypatch):
        entry, _ = synthetic_entry()
        seen = []
        monkeypatch.setitem(ss.FITS, "platt", lambda p, y: (seen.append((p, y)), ss.fit_platt(p, y))[1])
        idx = ss.draw(entry["C_labels"][0], 50, 1)
        ss.honest_fit("platt", entry["C_scores"][0], entry["C_labels"][0], idx)
        assert np.array_equal(seen[0][0], entry["C_scores"][0][idx]) and len(seen[0][1]) == 50

    def test_controls_use_the_exempt_path(self, monkeypatch):
        entry, test_labels = synthetic_entry()
        seen = []
        monkeypatch.setattr(ss, "honest_fit", lambda *a, **k: seen.append(a))
        ss._controls({"model": "m"}, entry, test_labels, 0)
        assert not seen


class TestControls:
    def rows(self, n_classes=2):
        entry, test_labels = synthetic_entry(n_classes)
        base = {"model": "m", "dataset": "d"}
        variants, _ = ss.split_variants(entry, ("isotonic",))
        honest = ss.evaluate(test_labels, variants["isotonic"], metrics=("brier",))["brier"]
        controls = {r["variant"]: r for r in ss._controls(base, entry, test_labels, 0)}
        return honest, controls

    def test_the_oracle_beats_honest_isotonic(self):
        honest, controls = self.rows()
        assert controls["oracle_isotonic"]["brier"] < honest

    def test_an_in_sample_calibrator_on_overfit_scores_is_worse_than_the_honest_one(self):
        honest, controls = self.rows()
        assert controls["insample_isotonic"]["brier"] > honest

    def test_the_oracle_row_carries_brier_only(self):
        _, controls = self.rows()
        assert set(controls["oracle_isotonic"]) - {"model", "dataset", "variant", "size", "draw", "split"} == {"brier"}


class TestAveragedVariants:
    def test_crossfit_is_the_mean_of_the_four_calibrated_test_scores(self):
        _, test_labels = synthetic_entry()
        per_q = {}
        for q in range(4):
            entry, _ = synthetic_entry(seed=q)
            entry["test_scores"] = [scores_of(l, 2, 10 * q + f) for f, l in enumerate(test_labels)]
            per_q[q], _ = ss.split_variants(entry, ("platt",))
        rows = {r["variant"]: r for r in ss._averaged_variants({"model": "m"}, per_q, test_labels, ("platt",))}
        mean = [np.mean([per_q[q]["platt"][f] for q in range(4)], axis=0) for f in range(4)]
        assert rows["crossfit_platt"]["brier"] == pytest.approx(ss.evaluate(test_labels, mean)["brier"])
        bag = [np.mean([per_q[q]["raw_A"][f] for q in range(4)], axis=0) for f in range(4)]
        assert rows["bagged_raw"]["ece"] == pytest.approx(ss.evaluate(test_labels, bag)["ece"])


class TestCellRows:
    @pytest.mark.parametrize("n_classes", [2, 3])
    def test_rows_of_a_block_one_cell(self, n_classes):
        entries, test_labels = {}, None
        for q in range(4):
            e, test_labels = synthetic_entry(n_classes, seed=q)
            e["test_scores"] = [scores_of(l, n_classes, 50 + 10 * q + f) for f, l in enumerate(test_labels)]
            entries[(1, q)] = e
        stored = {"labels": test_labels, "preds": [scores_of(l, n_classes, f) for f, l in enumerate(test_labels)]}
        rows, rel = ss.cell_rows("m", "d", 1, entries, stored, n_classes)
        df = pd.DataFrame(rows)
        assert {"raw_A", "isotonic", "venn_abers", "platt", "temperature", "beta", "raw_full", "bagged_raw",
                "crossfit_platt", "insample_isotonic", "oracle_isotonic"} <= set(df.variant)
        avg = df[(df.split == "avg") & (df["size"] == "full") & (df.variant == "platt")]
        q_rows = df[(df.split != "avg") & (df.variant == "platt")]
        assert avg.brier.iloc[0] == pytest.approx(q_rows.brier.mean())
        assert avg.sd_split.iloc[0] == pytest.approx(q_rows.brier.std(ddof=1))
        assert set(df[df["size"] != "full"]["size"]) == {"50", "100"} and (df["size"] != "full").any()
        assert len(rel) == 6 * 10 and df[df.variant == "venn_abers"]["size"].eq("full").all()
        assert ("brier_rel" in df and df.brier_rel.notna().any()) == (n_classes == 2)

    def test_block_zero_has_no_venn_abers_and_no_sweep(self):
        entries = {(0, q): synthetic_entry(seed=q)[0] for q in range(4)}
        test_labels = synthetic_entry(seed=0)[1]
        stored = {"labels": test_labels, "preds": [scores_of(l, 2, f) for f, l in enumerate(test_labels)]}
        rows, rel = ss.cell_rows("m", "d", 0, entries, stored, 2)
        df = pd.DataFrame(rows)
        assert "venn_abers" not in set(df.variant) and (df["size"] == "full").all() and not rel


class TestMetrics:
    def test_murphy_of_a_calibrated_forecast_has_no_reliability_term(self):
        rng = np.random.default_rng(0)
        p = rng.random(200_000)
        y = (rng.random(200_000) < p).astype(int)
        rel, res = ss.murphy(y, np.column_stack([1 - p, p]))
        assert rel < 5e-4 and res > 0.05

    def test_murphy_does_not_depend_on_the_order_of_tied_rows(self):
        p = np.repeat([0.2, 0.6], 50)
        y = np.r_[np.ones(10), np.zeros(40), np.ones(30), np.zeros(20)].astype(int)
        order = np.random.default_rng(1).permutation(100)
        a = ss.murphy(y, np.column_stack([1 - p, p]))
        b = ss.murphy(y[order], np.column_stack([1 - p, p])[order])
        assert a == pytest.approx(b)

    def test_evaluate_pools_the_folds_except_for_pr_auc(self):
        _, labels = synthetic_entry()
        probs = [scores_of(l, 2, f) for f, l in enumerate(labels)]
        out = ss.evaluate(labels, probs)
        assert out["brier"] == pytest.approx(brier_score(np.concatenate(labels), np.vstack(probs)))
        assert out["prauc"] == pytest.approx(np.mean([pr_auc_score(l, p) for l, p in zip(labels, probs)]))


class TestContrasts:
    def test_all_zero_is_p_one_and_level(self):
        t = ss.contrast_test(np.zeros(30))
        assert t["p"] == 1.0 and t["all_zero"] and t["level"] and t["mean"] == 0

    def test_a_constant_shift_is_not_level_and_is_significant(self):
        t = ss.contrast_test(-0.01 + 0.002 * np.random.default_rng(0).normal(size=60))
        assert not t["level"] and t["p"] < 1e-6 and t["hi"] < 0 and t["wins"] == 60

    def test_a_tight_interval_inside_the_margin_is_level(self):
        d = 0.0005 * np.random.default_rng(0).normal(size=80)
        assert ss.contrast_test(d)["level"]

    def test_the_bootstrap_is_reproducible(self):
        d = np.random.default_rng(3).normal(size=40)
        assert ss.contrast_test(d) == ss.contrast_test(d)

    def test_hodges_lehmann_of_known_values(self):
        assert ss.hodges_lehmann(np.array([1.0, 2.0, 3.0])) == 2.0
        assert ss.hodges_lehmann(np.array([0.0, 4.0])) == 2.0 or ss.hodges_lehmann(np.array([0.0, 4.0])) == 2

    def test_holm_adjusts_in_order_and_caps_at_one(self):
        tests = {"a": {"p": 0.01}, "b": {"p": 0.04}, "c": {"p": 0.5}}
        out = ss.holm_family(tests)
        assert out["a"]["holm"] == pytest.approx(0.03) and out["b"]["holm"] == pytest.approx(0.08)
        assert out["c"]["holm"] == pytest.approx(0.5)

    def test_the_ols_slope_on_log2_size_is_exact_on_a_line(self):
        sizes = (50, 100, 200, 400)
        assert ss.ols_slope(sizes, [0.1 - 0.02 * np.log2(s) for s in sizes]) == pytest.approx(-0.02)


class TestAuditCode:
    @pytest.mark.parametrize("n_classes", [2, 4])
    def test_independent_metrics_equal_the_package_ones(self, n_classes):
        rng = np.random.default_rng(n_classes)
        y = rng.integers(0, n_classes, 500)
        p = rng.dirichlet(np.ones(n_classes), 500)
        p[:50] = np.round(p[:50], 1) + 1e-9  # ties
        p /= p.sum(axis=1, keepdims=True)
        assert ss.own_ece(y, p) == pytest.approx(expected_calibration_error(y, p), abs=1e-12)
        assert ss.own_brier(y, p) == pytest.approx(brier_score(y, p), abs=1e-12)
        assert ss.own_prauc(y, p) == pytest.approx(pr_auc_score(y, p), abs=1e-9)


class TestReport:
    def synthetic(self, monkeypatch):
        monkeypatch.setattr(ss, "excluded", lambda: {})
        monkeypatch.setitem(ss.FITS, "venn_abers", ss.fit_isotonic)  # Venn-ABERS is slow; the report does not care
        pop = pd.DataFrame({"dataset": [f"b{i}" for i in range(4)] + [f"m{i}" for i in range(4)],
                            "n_classes": [2] * 4 + [3] * 4, "task": ["binary"] * 4 + ["multiclass"] * 4,
                            "c_min": [500] * 8, "min_class_c": [40] * 8,
                            "covered_0": True, "covered_1": True, "covered_2": True})
        rows, rel = [], []
        for model in ss.MODELS:
            for i, row in pop.iterrows():
                entries = {}
                for block in (0, 1, 2):
                    for q in range(4):
                        entries[(block, q)], _ = synthetic_entry(row.n_classes, c=450, test=60, a=100,
                                                                 seed=7 * i + 3 * block + q)
                _, labels = synthetic_entry(row.n_classes, c=450, test=60, a=100, seed=7 * i)
                for e in entries.values():
                    e["test_scores"] = [scores_of(l, row.n_classes, 9 + f) for f, l in enumerate(labels)]
                stored = {"labels": labels, "preds": [scores_of(l, row.n_classes, 4 + f) for f, l in enumerate(labels)]}
                for block in (0, 1, 2):
                    r, rl = ss.cell_rows(model, row.dataset, block, entries, stored, int(row.n_classes))
                    rows += r
                    rel += rl
        return pd.DataFrame(rows), pd.DataFrame(rel), pop

    def test_the_report_runs_on_synthetic_cells_and_names_every_family(self, monkeypatch):
        long, rel, pop = self.synthetic(monkeypatch)
        text = ss.report(long, rel, pop, "abc1234", "none")
        for needle in ("Family P (Holm over 8)", "Family K (Holm over 4)", "Family Q (Holm over 2)", "abc1234",
                       "Block 0 (contamination diagnostic)", "Reliability, block 1", "Controls, block 1"):
            assert needle in text
        assert text.count("Holm p") >= 8 + 4
