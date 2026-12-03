"""Контракт PSI/KL/JS: NaN-доля не подменяется средним признака.

Регрессии аудита 2026-12-01 (``outboxml.datadrift.compute_probs`` клал в
последний бин среднее признака → PSI=1288 на AMOUNT_REPAIR без дрейфа).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_ROOT = PROJECT_ROOT / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))

from pipeline import drift_metrics as dm  # noqa: E402

LN2 = float(np.log(2.0))


def _normal(n: int, mean: float, std: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, std, n)


class NumericDriftTests(unittest.TestCase):
    def test_identical_distribution_gives_zero(self):
        train = pd.DataFrame({"X": _normal(5000, 50_000, 12_000, 1)})
        prod = pd.DataFrame({"X": _normal(5000, 50_000, 12_000, 2)})
        out, types = dm.compute_metrics(train, prod)
        self.assertEqual(types["X"], "NUMERICAL")
        row = out.iloc[0]
        self.assertLess(row["PSI"], 0.05)
        self.assertLess(row["KL"], 0.05)
        self.assertLess(row["JS"], 0.05)

    def test_amount_shift_is_moderate_not_mean_scaled(self):
        # Регрессия: движок давал PSI≈1288 из-за вклада (μtr−μpr)·ln(μtr/μpr).
        train = pd.DataFrame({"AMOUNT": _normal(5000, 43_416, 12_000, 3)})
        prod = pd.DataFrame({"AMOUNT": _normal(5000, 51_215, 15_000, 4)})
        out, _ = dm.compute_metrics(train, prod)
        psi = float(out.iloc[0]["PSI"])
        self.assertGreater(psi, 0.05)
        self.assertLess(psi, 1.0)

    def test_psi_scale_invariant(self):
        base_train = _normal(3000, 100.0, 20.0, 5)
        base_prod = _normal(3000, 140.0, 25.0, 6)
        out_small, _ = dm.compute_metrics(
            pd.DataFrame({"X": base_train}), pd.DataFrame({"X": base_prod})
        )
        out_big, _ = dm.compute_metrics(
            pd.DataFrame({"X": base_train * 1000}),
            pd.DataFrame({"X": base_prod * 1000}),
        )
        self.assertAlmostEqual(
            float(out_small.iloc[0]["PSI"]),
            float(out_big.iloc[0]["PSI"]),
            places=9,
        )

    def test_nan_share_is_own_bin(self):
        values = _normal(4000, 10.0, 2.0, 7)
        train = pd.DataFrame({"X": values})
        prod_values = values.copy()
        prod_values[:2000] = np.nan
        prod = pd.DataFrame({"X": prod_values})
        out, _ = dm.compute_metrics(train, prod)
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)

    def test_prod_out_of_range_not_dropped(self):
        train = pd.DataFrame(
            {"X": np.random.default_rng(8).uniform(0, 1, 4000)}
        )
        prod = pd.DataFrame(
            {"X": np.random.default_rng(9).uniform(10, 11, 4000)}
        )
        out, _ = dm.compute_metrics(train, prod)
        psi = float(out.iloc[0]["PSI"])
        self.assertGreater(psi, 3.0)
        self.assertTrue(np.isfinite(psi))
        self.assertLessEqual(float(out.iloc[0]["JS"]), LN2 + 1e-12)

    def test_constant_and_all_nan_columns(self):
        train = pd.DataFrame(
            {
                "CONST": [5.0] * 100,
                "ALL_NAN": [np.nan] * 100,
            }
        )
        prod = pd.DataFrame(
            {
                "CONST": [5.0] * 100,
                "ALL_NAN": [np.nan] * 100,
            }
        )
        out, types = dm.compute_metrics(train, prod)
        self.assertTrue((out["PSI"].abs() < 1e-12).all())
        self.assertEqual(types["CONST"], "NUMERICAL")

    def test_all_nan_train_vs_filled_prod(self):
        train = pd.DataFrame({"X": [np.nan] * 100})
        prod = pd.DataFrame({"X": [1.0] * 100})
        out, _ = dm.compute_metrics(train, prod)
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)

    def test_constant_train_detects_new_values(self):
        train = pd.DataFrame({"X": [5.0] * 100})
        for value in (4.0, 6.0):
            with self.subTest(value=value):
                prod = pd.DataFrame({"X": [value] * 100})
                out, _ = dm.compute_metrics(train, prod)
                self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)
                self.assertLessEqual(float(out.iloc[0]["JS"]), LN2)

    def test_single_constant_observation_is_stable(self):
        frame = pd.DataFrame({"X": [0.0]})
        out, _ = dm.compute_metrics(frame, frame)
        self.assertAlmostEqual(float(out.iloc[0]["PSI"]), 0.0)


class CategoricalDriftTests(unittest.TestCase):
    def test_label_shift(self):
        train = pd.DataFrame({"F": ["A"] * 80 + ["B"] * 20})
        prod = pd.DataFrame({"F": ["A"] * 20 + ["B"] * 80})
        out, types = dm.compute_metrics(train, prod)
        self.assertEqual(types["F"], "CATEGORICAL")
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)

    def test_unseen_category_no_crash(self):
        train = pd.DataFrame({"F": ["A", "B"] * 50})
        prod = pd.DataFrame({"F": ["C"] * 100})
        out, _ = dm.compute_metrics(train, prod)
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)

    def test_numeric_codes_can_be_explicit_categorical(self):
        train = pd.DataFrame({"F": [0] * 80 + [1] * 20})
        prod = pd.DataFrame({"F": [0] * 20 + [1] * 80})
        out, types = dm.compute_metrics(
            train, prod, categorical_columns=("F",)
        )
        self.assertEqual(types["F"], "CATEGORICAL")
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.5)

    def test_interval_strings_do_not_crash(self):
        train = pd.DataFrame(
            {"AGE": ["(0.0, 45.0]"] * 50 + ["(45.0, 60.0]"] * 50}
        )
        prod = pd.DataFrame({"AGE": ["(0.0, 45.0]"] * 100})
        out, types = dm.compute_metrics(train, prod)
        self.assertEqual(types["AGE"], "CATEGORICAL")
        self.assertGreater(float(out.iloc[0]["PSI"]), 0.1)


class DivergencePropertiesTests(unittest.TestCase):
    def test_bounds_on_random_pairs(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            p = rng.dirichlet(np.ones(10))
            q = rng.dirichlet(np.ones(10))
            self.assertGreaterEqual(dm.kl(p, q), -1e-12)
            self.assertGreaterEqual(dm.psi(p, q), -1e-12)
            self.assertLessEqual(dm.js(p, q), LN2 + 1e-12)
            np.testing.assert_allclose(dm.js(p, q), dm.js(q, p), rtol=1e-12)

    def test_zero_and_nan_bins_are_finite(self):
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.5, 0.0, 0.5])
        self.assertTrue(np.isfinite(dm.psi(p, q)))
        self.assertTrue(np.isfinite(dm.kl(p, q)))
        self.assertTrue(np.isfinite(dm.js(p, q)))


class MetricsFrameTests(unittest.TestCase):
    def test_column_order_and_missing_columns(self):
        train = pd.DataFrame(
            {"A": [1.0] * 10, "B": [2.0] * 10, "C": [3.0] * 10}
        )
        prod = pd.DataFrame({"B": [2.0] * 10, "A": [1.0] * 10})
        out, _ = dm.compute_metrics(train, prod)
        self.assertEqual(list(out["col"]), ["A", "B"])
        self.assertEqual(list(out.columns), ["col", "PSI", "KL", "JS"])

    def test_empty_frames(self):
        out, types = dm.compute_metrics(
            pd.DataFrame({"A": []}), pd.DataFrame({"A": []})
        )
        self.assertEqual(types, {"A": "NUMERICAL"})
        self.assertEqual(len(out), 1)


class DecodedStatsTests(unittest.TestCase):
    def test_categorical_stats(self):
        out = pd.DataFrame(
            {"col": ["F"], "PSI": [0.5], "KL": [0.2], "JS": [0.1]}
        )
        base = pd.DataFrame({"F": ["A", "A", "B", None]})
        control = pd.DataFrame({"F": ["B", "C", None, None]})
        stats = dm.decoded_stats(
            out, base, control, categorical_columns=("F",), dif_len=100
        )
        row = stats.iloc[0]
        self.assertEqual(row["TYPE"], "CATEGORICAL")
        self.assertAlmostEqual(row["NaN_train"], 0.25)
        self.assertAlmostEqual(row["NaN_test"], 0.5)
        self.assertEqual(row["uniq_train"], 3)
        self.assertEqual(row["uniq_test"], 3)
        self.assertTrue(np.isnan(row["mean_train"]))
        self.assertIn("A", row["dif_train"])
        self.assertIn("C", row["dif_test"])

    def test_numeric_stats_and_truncation(self):
        out = pd.DataFrame(
            {"col": ["X"], "PSI": [0.1], "KL": [0.0], "JS": [0.0]}
        )
        base = pd.DataFrame({"X": [1.0, 2.0, np.nan]})
        control = pd.DataFrame({"X": [1.0, 3.0, 4.0]})
        stats = dm.decoded_stats(
            out, base, control, types={"X": "NUMERICAL"}, dif_len=8
        )
        row = stats.iloc[0]
        self.assertEqual(row["TYPE"], "NUMERICAL")
        self.assertAlmostEqual(row["mean_train"], 1.5)
        self.assertAlmostEqual(row["mean_test"], 8.0 / 3.0)
        self.assertLessEqual(len(row["dif_train"]), 8)

    def test_missing_column_keeps_row(self):
        out = pd.DataFrame(
            {"col": ["GONE"], "PSI": [np.nan], "KL": [np.nan], "JS": [np.nan]}
        )
        stats = dm.decoded_stats(
            out, pd.DataFrame({"X": [1.0]}), pd.DataFrame({"X": [1.0]})
        )
        self.assertEqual(len(stats), 1)
        self.assertTrue(pd.isna(stats.iloc[0]["TYPE"]))

    def test_empty_series_mode_is_none(self):
        out = pd.DataFrame(
            {"col": ["X"], "PSI": [0.0], "KL": [0.0], "JS": [0.0]}
        )
        stats = dm.decoded_stats(
            out, pd.DataFrame({"X": []}), pd.DataFrame({"X": []})
        )
        self.assertIsNone(stats.iloc[0]["mode_train"])


class IntervalPlaneTests(unittest.TestCase):
    def test_train_interval_vs_service_strings(self):
        bins = [0.0, 45.0, 60.0, 100.0]
        values = np.concatenate(
            [
                np.linspace(1, 44, 300),
                np.linspace(46, 59, 300),
                np.linspace(61, 99, 300),
            ]
        )
        train = pd.DataFrame({"AGE": pd.cut(values, bins=bins)})
        prod = pd.DataFrame(
            {"AGE": pd.Series(pd.cut(values, bins=bins)).astype(str)}
        )
        out, types = dm.compute_metrics(train, prod)
        self.assertEqual(types["AGE"], "CATEGORICAL")
        self.assertLess(float(out.iloc[0]["PSI"]), 0.05)

    def test_int_and_float_interval_strings_match(self):
        train = pd.DataFrame({"X": pd.Categorical(["(0, 45]", "(45, 60]"])})
        prod = pd.DataFrame({"X": ["(0.0, 45.0]", "(45.0, 60.0]"]})
        out, _ = dm.compute_metrics(train, prod)
        self.assertLess(float(out.iloc[0]["PSI"]), 0.05)


class StatsDisplayTests(unittest.TestCase):
    def test_diff_string_has_no_numpy_repr(self):
        base = pd.Series([0.9, 1.2], dtype="float32")
        control = pd.Series([0.9], dtype="float32")
        dif = dm._diff_str(base, control, 100)
        self.assertNotIn("np.", dif)
        self.assertIn("1.2", dif)
        self.assertNotIn("0.9", dif)

    def test_diff_string_int32(self):
        base = pd.Series([2022, 2023], dtype="int32")
        control = pd.Series([2024], dtype="int32")
        dif = dm._diff_str(base, control, 100)
        self.assertEqual(dif, "[2022, 2023]")

    def test_mode_returns_python_scalar(self):
        mode = dm._mode(pd.Series([0.9, 0.9, 1.2], dtype="float32"))
        self.assertIsInstance(mode, float)
        self.assertEqual(mode, 0.9)


if __name__ == "__main__":
    unittest.main()
