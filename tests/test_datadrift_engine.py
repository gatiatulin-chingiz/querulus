"""Переключатель движка PSI/KL/JS: native (drift_metrics) vs mldataworker."""
from __future__ import annotations

import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_ROOT = PROJECT_ROOT / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

import pipeline.datadrift as datadrift  # noqa: E402
from pipeline.drift_metrics import compute_metrics  # noqa: E402
from pipeline.settings import _resolve_drift_engine  # noqa: E402


def _frame(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "num": [0.1 + 0.02 * i for i in range(n)],
            "cat": ["a" if i % 2 else "b" for i in range(n)],
        }
    )


def _ensure_mldataworker() -> bool:
    """Локально пакет называется outboxml — подмена только для тестов.

    Модуль-обёртка называется ``mldataworker``, иначе прод-защита импорта
    (``_import_mldataworker``) отвергает подмену.
    """
    try:
        datadrift._import_mldataworker()
        return True
    except RuntimeError:
        pass
    try:
        import outboxml.datadrift
        import outboxml.monitoring_result
    except ImportError:
        return False
    pkg = types.ModuleType("mldataworker")
    pkg.__path__ = []  # type: ignore[attr-defined]
    sys.modules.setdefault("mldataworker", pkg)
    sys.modules.setdefault("mldataworker.datadrift", outboxml.datadrift)
    sys.modules.setdefault("mldataworker.monitoring_result", outboxml.monitoring_result)
    return True


class NativeEngineTests(unittest.TestCase):
    def test_native_is_default(self):
        x_train, x_prod = _frame(), _frame()
        got, types = datadrift._drift_metrics(
            x_train, x_prod, categorical_columns=("cat",)
        )
        exp, exp_types = compute_metrics(
            x_train, x_prod, n_bins=100, categorical_columns=("cat",)
        )
        pd.testing.assert_frame_equal(got, exp)
        self.assertEqual(types, exp_types)


class MldataworkerEngineTests(unittest.TestCase):
    def setUp(self):
        if not _ensure_mldataworker():
            self.skipTest("mldataworker not installed")

    def test_uses_report_when_available(self):
        class StubDrift:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def report(self, x_train, x_prod):
                rows = {
                    c: {"PSI": 0.5, "KL": 0.1, "JS": 0.05} for c in x_train.columns
                }
                return pd.DataFrame(rows).T

        with mock.patch.object(datadrift, "_import_mldataworker", return_value=StubDrift):
            got, types = datadrift._drift_metrics(
                _frame(), _frame(), categorical_columns=("cat",), engine="mldataworker"
            )
        self.assertEqual(list(got["col"]), ["num", "cat"])
        self.assertEqual(got["PSI"].tolist(), [0.5, 0.5])
        self.assertEqual(types, {"num": "NUMERICAL", "cat": "CATEGORICAL"})

    def test_metrics_with_unseen_category(self):
        x_train = _frame()
        x_prod = _frame()
        x_prod.loc[0, "cat"] = "brand_new"
        x_prod.loc[1, "num"] = float("nan")
        got, types = datadrift._drift_metrics(
            x_train, x_prod, categorical_columns=("cat",), engine="mldataworker"
        )
        self.assertEqual(list(got["col"]), ["num", "cat"])
        for metric in ("PSI", "KL", "JS"):
            self.assertIn(metric, got.columns)
            self.assertTrue(got[metric].notna().all())
        self.assertEqual(types, {"num": "NUMERICAL", "cat": "CATEGORICAL"})

    def test_compute_datadrift_passes_engine(self):
        x_train = _frame()
        x_prod = _frame()
        out = datadrift.compute_datadrift(
            x_train,
            x_prod,
            ["num", "cat"],
            categorical_columns=["cat"],
            engine="mldataworker",
        )
        self.assertEqual(set(out["col"]), {"num", "cat"})
        self.assertEqual(
            dict(zip(out["col"], out["TYPE"])),
            {"num": "NUMERICAL", "cat": "CATEGORICAL"},
        )
        self.assertTrue(out["PSI"].notna().all())

    def test_engines_differ_on_shifted_distribution(self):
        x_train = _frame()
        x_prod = _frame()
        x_prod["num"] = x_prod["num"] + 5.0
        common = dict(categorical_columns=("cat",))
        native, _ = datadrift._drift_metrics(x_train, x_prod, **common)
        other, _ = datadrift._drift_metrics(
            x_train, x_prod, engine="mldataworker", **common
        )
        native_psi = float(native.loc[native["col"] == "num", "PSI"].iloc[0])
        other_psi = float(other.loc[other["col"] == "num", "PSI"].iloc[0])
        self.assertNotAlmostEqual(native_psi, other_psi, places=6)


class MldataworkerImportGuardTests(unittest.TestCase):
    def test_rejects_outboxml_alias(self):
        fake_pkg = types.ModuleType("outboxml")
        fake_drift = types.ModuleType("mldataworker.datadrift")
        fake_drift.DataDrift = object
        with mock.patch.dict(
            sys.modules,
            {"mldataworker": fake_pkg, "mldataworker.datadrift": fake_drift},
        ):
            with self.assertRaisesRegex(RuntimeError, "подменён"):
                datadrift._import_mldataworker()


class DriftUnpickleAliasTests(unittest.TestCase):
    def test_maps_mldataworker_to_outboxml(self):
        try:
            from outboxml.core.pydantic_models import ModelConfig
        except ImportError:
            self.skipTest("outboxml not installed")
        up = datadrift._DriftConfigUnpickler(io.BytesIO(b""))
        self.assertIs(
            up.find_class("mldataworker.core.pydantic_models", "ModelConfig"),
            ModelConfig,
        )

    def test_stubs_are_not_aliased(self):
        up = datadrift._DriftConfigUnpickler(io.BytesIO(b""))
        stub = up.find_class("mldataworker.models", "SomeModel")
        self.assertEqual(stub.__name__, "SomeModel")


class SettingsEngineTests(unittest.TestCase):
    def test_default_mldataworker(self):
        env = {k: v for k, v in os.environ.items() if k != "DRIFT_ENGINE"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(_resolve_drift_engine(), "mldataworker")

    def test_env_values(self):
        for raw, expected in (
            ("native", "native"),
            ("mldataworker", "mldataworker"),
            ("MLDataWorker", "mldataworker"),
        ):
            with mock.patch.dict(os.environ, {"DRIFT_ENGINE": raw}):
                self.assertEqual(_resolve_drift_engine(), expected)

    def test_unknown_raises(self):
        for raw in ("foo", "outboxml"):
            with mock.patch.dict(os.environ, {"DRIFT_ENGINE": raw}):
                with self.assertRaises(ValueError):
                    _resolve_drift_engine()


if __name__ == "__main__":
    unittest.main()
