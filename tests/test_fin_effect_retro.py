"""Источник ретро финэффекта: train dataset из Hive, не Hive-таблица модели.

Контур 2026-12-02: ретро бралось из ``models.querulus_ansamble_*`` (drift), где
нет ``TARGET_FREQ_AMOUNT`` → все недельные срезы падали KeyError.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_ROOT = PROJECT_ROOT / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from pipeline.fin_effect import (  # noqa: E402
    FIN_EFFECT_RETRO_HIVE,
    _main_hive_table,
    _retro_hive_sql,
)


class RetroHiveSourceTests(unittest.TestCase):
    def test_default_is_train_dataset(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("FIN_EFFECT_RETRO_HIVE", None)
            self.assertEqual(_main_hive_table(), FIN_EFFECT_RETRO_HIVE)
        self.assertEqual(FIN_EFFECT_RETRO_HIVE, "models.querulus_train_dataset")

    def test_env_override_wins(self):
        with mock.patch.dict(os.environ, {"FIN_EFFECT_RETRO_HIVE": "models.custom"}):
            self.assertEqual(_main_hive_table(), "models.custom")

    def test_sql_reads_last_data_date_partition(self):
        sql = _retro_hive_sql("models.querulus_train_dataset")
        self.assertIn("SELECT * FROM models.querulus_train_dataset", sql)
        self.assertIn("MAX(data_date)", sql)


if __name__ == "__main__":
    unittest.main()
