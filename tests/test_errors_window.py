"""Errors: since выводится из Motor/source (инкрементально)."""

from __future__ import annotations

import sys
import types
import unittest
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_ROOT = PROJECT_ROOT / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from pipeline.errors import _resolve_since  # noqa: E402

TODAY = date(2026, 12, 2)


class ResolveSinceTests(unittest.TestCase):
    def test_last_run_wins_over_source_min(self):
        since = _resolve_since(
            source_min=date(2024, 5, 1),
            last_run=date(2026, 11, 30),
            overlap_days=14,
            today=TODAY,
        )
        self.assertEqual(since, date(2026, 11, 16))

    def test_source_min_used_without_stored_rows(self):
        since = _resolve_since(
            source_min=date(2024, 5, 1),
            last_run=None,
            overlap_days=14,
            today=TODAY,
        )
        self.assertEqual(since, date(2024, 5, 1))

    def test_no_source_uses_last_run_minus_overlap(self):
        since = _resolve_since(
            source_min=None,
            last_run=date(2026, 11, 30),
            overlap_days=14,
            today=TODAY,
        )
        self.assertEqual(since, date(2026, 11, 30) - timedelta(days=14))

    def test_no_source_no_table_uses_today_minus_overlap(self):
        since = _resolve_since(
            source_min=None,
            last_run=None,
            overlap_days=14,
            today=TODAY,
        )
        self.assertEqual(since, TODAY - timedelta(days=14))

    def test_negative_overlap_clamped_to_zero(self):
        since = _resolve_since(
            source_min=None,
            last_run=None,
            overlap_days=-5,
            today=TODAY,
        )
        self.assertEqual(since, TODAY)


if __name__ == "__main__":
    unittest.main()
