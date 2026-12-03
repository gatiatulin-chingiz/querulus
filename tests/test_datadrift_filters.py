"""Plain pandas regressions for drift maps, selection and prod filters."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

MONITORING_ROOT = Path(__file__).resolve().parents[1] / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

import pipeline.datadrift as datadrift  # noqa: E402
from pipeline.drift_metrics import decoded_stats  # noqa: E402


def _config(*features):
    return types.SimpleNamespace(features=list(features))


def _feature(name, replace=None, **kwargs):
    return types.SimpleNamespace(name=name, replace=replace, **kwargs)


class CategoryMapTests(unittest.TestCase):
    def test_shared_regression_map_is_suffixed_without_classifier_map(self):
        for replace in (None, {}, {"_TYPE_": "_NUM_"}, {"_TYPE_": "_CAT_"}):
            with self.subTest(replace=replace):
                clf = _config(_feature("X", replace))
                rg = _config(_feature("X", {"Allowed": 1}))
                maps = datadrift.build_category_label_maps(clf, rg)
                self.assertEqual(maps, {"X__rg": {1: "Allowed"}})
                decoded = datadrift.decode_category_columns(
                    pd.DataFrame({"X": [1], "X__rg": [1]}), maps
                )
                self.assertEqual(decoded["X"].tolist(), [1])
                self.assertEqual(decoded["X__rg"].tolist(), ["Allowed"])

    def test_unshared_regression_map_keeps_base_name(self):
        maps = datadrift.build_category_label_maps(
            _config(_feature(None, {"Ignored": 2})),
            _config(_feature("X", {"Allowed": 1})),
        )
        self.assertEqual(maps, {"X": {1: "Allowed"}})

    def test_shared_maps_remain_independent(self):
        maps = datadrift.build_category_label_maps(
            _config(_feature("X", {"Classifier": 1})),
            _config(_feature("X", {"Regression": 1})),
        )
        self.assertEqual(
            maps, {"X": {1: "Classifier"}, "X__rg": {1: "Regression"}}
        )


class FeatureFrameTests(unittest.TestCase):
    def test_repeated_requests_keep_first_order_and_ignore_missing(self):
        frame = pd.DataFrame({"X": [1], "Y": [2]})
        out = datadrift._feature_frame(
            frame, iter(["Y", "X", "Y", "missing", "X"])
        )
        pd.testing.assert_frame_equal(out, frame[["Y", "X"]])
        out.loc[0, "X"] = 99
        self.assertEqual(frame.loc[0, "X"], 1)

    def test_frame_and_request_duplicates_cannot_reappear(self):
        frame = pd.DataFrame([[1, 99, 2]], columns=["X", "X", "Y"])
        with self.assertLogs("datadrift", level="WARNING"):
            out = datadrift._feature_frame(frame, ["X", "X", "Y"])
        pd.testing.assert_frame_equal(out, pd.DataFrame({"X": [1], "Y": [2]}))

    def test_compute_uses_direct_decoded_stats_with_unique_features(self):
        train = pd.DataFrame({"X": [1, 1, 2]})
        prod = pd.DataFrame({"X": [1, 2, 2]})
        train_labels = pd.DataFrame({"X": ["Alpha", "Alpha", "Beta"]})
        prod_labels = pd.DataFrame({"X": ["Alpha", "Beta", "Beta"]})
        with mock.patch.object(
            datadrift, "decoded_stats", wraps=decoded_stats
        ) as stats:
            out = datadrift.compute_datadrift(
                train,
                prod,
                ["X", "X"],
                categorical_columns=["X"],
                train_labels=train_labels,
                prod_labels=prod_labels,
            )
        self.assertEqual(out["col"].tolist(), ["X"])
        self.assertEqual(out["TYPE"].tolist(), ["CATEGORICAL"])
        self.assertEqual(out["mode_train"].tolist(), ["Alpha"])
        self.assertEqual(out["mode_test"].tolist(), ["Beta"])
        stats.assert_called_once()
        self.assertFalse(hasattr(datadrift, "_decoded_stats"))


class ProdFilterTests(unittest.TestCase):
    def setUp(self):
        self.filials = mock.patch.object(datadrift, "FILIALS", (" Курский ",))
        self.filials.start()
        self.addCleanup(self.filials.stop)
        self.maps = {
            datadrift._FILIAL_COL: {5: " КУРСКИЙ ", 6: "ГАГАРИНСКИЙ"},
            datadrift._GIBDD_COL: {1: " ДА ", 0: "НЕТ"},
        }

    def test_mixed_gibdd_labels_and_codes_are_all_excluded(self):
        prod = pd.DataFrame(
            {
                datadrift._FILIAL_COL: ["Курский"] * 7,
                datadrift._GIBDD_COL: [" Да ", 1, "1", "Нет", 0, "0", None],
            }
        )
        out = datadrift.apply_prod_filter(prod, label_maps=self.maps)
        pd.testing.assert_frame_equal(out, prod.iloc[3:])

    def test_mixed_filial_labels_codes_and_unknowns(self):
        prod = pd.DataFrame(
            {
                datadrift._FILIAL_COL: [
                    " курСКий ",
                    5,
                    "5",
                    5.0,
                    "Гагаринский",
                    6,
                    999,
                    None,
                ],
                datadrift._GIBDD_COL: ["Нет"] * 8,
                "feature": [""] * 8,
            },
            index=range(10, 18),
        )
        original = prod.copy(deep=True)
        for filials in (("Курский",), (" Курский ",)):
            with self.subTest(filials=filials):
                with mock.patch.object(datadrift, "FILIALS", filials):
                    out = datadrift.apply_prod_filter(
                        prod, label_maps=self.maps
                    )
                pd.testing.assert_frame_equal(out, prod.iloc[:4])
                pd.testing.assert_frame_equal(prod, original)

    def test_zero_filial_matches_always_returns_empty(self):
        for values, maps in (
            (["Гагаринский", "Чужой"], None),
            ([999, "999", None, ""], None),
            ([6, "6", 999, None], self.maps),
        ):
            with self.subTest(values=values):
                prod = pd.DataFrame(
                    {
                        datadrift._FILIAL_COL: values,
                        datadrift._GIBDD_COL: ["Нет"] * len(values),
                    }
                )
                with self.assertLogs("datadrift", level="WARNING") as logs:
                    out = datadrift.apply_prod_filter(prod, label_maps=maps)
                pd.testing.assert_frame_equal(out, prod.iloc[:0])
                self.assertIn("zero matches", " ".join(logs.output))

    def test_regression_suffix_map_fallback(self):
        prod = pd.DataFrame(
            {
                datadrift._FILIAL_COL: [5, "5", 5],
                datadrift._GIBDD_COL: [1, "0", 0],
            }
        )
        maps = {f"{col}__rg": inv for col, inv in self.maps.items()}
        out = datadrift.apply_prod_filter(prod, label_maps=maps)
        pd.testing.assert_frame_equal(out, prod.iloc[1:])

    def test_missing_filter_columns_warn_without_fatal_validation(self):
        for prod, expected_missing in (
            (
                pd.DataFrame({"feature": [""]}),
                [
                    datadrift._GIBDD_COL,
                    datadrift._FILIAL_COL,
                ],
            ),
            (
                pd.DataFrame({datadrift._FILIAL_COL: ["Курский"]}),
                [
                    datadrift._GIBDD_COL,
                ],
            ),
            (
                pd.DataFrame({datadrift._GIBDD_COL: ["Нет"]}),
                [
                    datadrift._FILIAL_COL,
                ],
            ),
        ):
            with self.subTest(columns=list(prod.columns)):
                with self.assertLogs("datadrift", level="WARNING") as logs:
                    out = datadrift.apply_prod_filter(prod)
                pd.testing.assert_frame_equal(out, prod)
                for col in expected_missing:
                    self.assertIn(f"missing col={col}", " ".join(logs.output))

    def test_empty_whitelist_does_not_filter_filials(self):
        prod = pd.DataFrame(
            {
                datadrift._FILIAL_COL: [999],
                datadrift._GIBDD_COL: ["Нет"],
            }
        )
        with mock.patch.object(datadrift, "FILIALS", ()):
            out = datadrift.apply_prod_filter(prod)
        pd.testing.assert_frame_equal(out, prod)

    def test_empty_frame_is_unchanged(self):
        prod = pd.DataFrame(columns=["feature"])
        self.assertIs(datadrift.apply_prod_filter(prod), prod)


if __name__ == "__main__":
    unittest.main()
