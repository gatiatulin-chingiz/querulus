"""Error aggregation uses storage keys and writes completed days only."""

from __future__ import annotations

import sys
import types
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

MONITORING_ROOT = Path(__file__).resolve().parents[1] / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from pipeline import errors  # noqa: E402
from pipeline.config import DEFAULT_ERRORS_LOOKBACK_DAYS  # noqa: E402

GUARD_COLS = [
    "run_date",
    "stem",
    "slot",
    "model_version",
    "error_fingerprint",
]
DISPLAY_COLS = ["model_label", "model_kind", "error_head"]
TODAY = date(2026, 12, 2)


class AggregationTests(unittest.TestCase):
    def test_normalized_addresses_share_one_storage_key(self):
        raw = pd.DataFrame(
            {
                "checked_at": [date(2026, 12, 1)] * 2,
                "error_text": [
                    "RuntimeError: object at 0xBBBB",
                    "RuntimeError: object at 0xAAAA",
                ],
                "stem": ["querulus_cf"] * 2,
                "slot": ["main"] * 2,
                "model_version": ["v1"] * 2,
                "model_label": ["Label B", "Label A"],
                "model_kind": ["kind-b", "kind-a"],
            }
        )
        texts = raw["error_text"]
        self.assertEqual(
            errors.traceback_fingerprint(texts[0]),
            errors.traceback_fingerprint(texts[1]),
        )
        self.assertNotEqual(
            errors.traceback_head(texts[0]),
            errors.traceback_head(texts[1]),
        )

        daily = errors.aggregate_errors(raw)

        self.assertEqual(len(daily), 1)
        self.assertFalse(daily.duplicated(GUARD_COLS).any())
        self.assertEqual(daily.loc[0, "count"], 2)
        self.assertEqual(daily.loc[0, "model_label"], "Label A")
        self.assertEqual(daily.loc[0, "model_kind"], "kind-a")
        self.assertEqual(daily.loc[0, "error_head"], texts[1])
        pd.testing.assert_frame_equal(
            daily, errors.aggregate_errors(raw.iloc[::-1])
        )

    def test_equal_heads_keep_deterministic_display_fields(self):
        raw = pd.DataFrame(
            {
                "checked_at": [date(2026, 12, 1)] * 2,
                "error_text": ["RuntimeError: failed"] * 2,
                "stem": ["querulus_cf"] * 2,
                "slot": ["main"] * 2,
                "model_version": ["v1"] * 2,
                "model_label": ["Label B", "Label A"],
                "model_kind": ["kind-b", "kind-a"],
            }
        )
        daily = errors.aggregate_errors(raw)
        self.assertEqual(daily.loc[0, "model_label"], "Label A")
        self.assertEqual(daily.loc[0, "count"], 2)
        pd.testing.assert_frame_equal(
            daily, errors.aggregate_errors(raw.iloc[::-1])
        )

    def test_model_versions_remain_separate(self):
        raw = pd.DataFrame(
            {
                "checked_at": [date(2026, 12, 1)] * 4,
                "error_text": ["RuntimeError: object at 0xAAAA"] * 4,
                "model_kind": ["Сутяжность"] * 4,
                "model_version": ["v1", "v2", "v1", "v2"],
            }
        )

        daily = errors.aggregate_errors(raw)

        self.assertEqual(len(daily), 2)
        self.assertFalse(daily.duplicated(GUARD_COLS).any())
        self.assertEqual(daily["error_fingerprint"].nunique(), 1)
        self.assertEqual(
            daily.set_index("model_version")["count"].to_dict(),
            {"v1": 2, "v2": 2},
        )

    def test_invalid_dates_are_dropped_and_logged(self):
        raw = pd.DataFrame(
            {
                "checked_at": [
                    datetime(2026, 12, 1, 15),
                    "not-a-date",
                    None,
                    pd.NaT,
                    "9999-12-01",
                ],
                "error_text": ["ValueError: invalid input"] * 5,
                "model_kind": ["Сутяжность"] * 5,
                "model_version": ["v1"] * 5,
            }
        )

        with self.assertLogs(errors.logger, level="WARNING") as captured:
            daily = errors.aggregate_errors(raw)

        self.assertEqual(daily["run_date"].tolist(), [date(2026, 12, 1)])
        self.assertEqual(daily["count"].tolist(), [1])
        self.assertFalse(daily["run_date"].isna().any())
        self.assertIn("invalid checked_at", captured.output[0])
        self.assertIn("rows=5->1", captured.output[0])
        self.assertIn("shape=(1, 4)", captured.output[0])

    def test_empty_canonical_and_russian_frames(self):
        schemas = [
            ["checked_at", "error_text", "model_kind", "model_version"],
            ["run_date", "error_text", "model_kind"],
            ["ДатаПроверки", "ОписаниеОшибки", "ВидМодели", "ВерсияМодели"],
        ]
        for columns in schemas:
            with self.subTest(columns=columns):
                daily = errors.aggregate_errors(pd.DataFrame(columns=columns))
                self.assertTrue(daily.empty)
                self.assertEqual(
                    set(daily.columns),
                    set(GUARD_COLS + DISPLAY_COLS + ["count"]),
                )
                self.assertTrue(pd.api.types.is_integer_dtype(daily["count"]))

    def test_all_invalid_dates_return_empty_frame(self):
        raw = pd.DataFrame(
            {
                "checked_at": [None, "not-a-date"],
                "error_text": ["ValueError: invalid input"] * 2,
                "model_kind": ["Сутяжность"] * 2,
            }
        )
        with self.assertLogs(errors.logger, level="WARNING") as captured:
            daily = errors.aggregate_errors(raw)
        self.assertTrue(daily.empty)
        self.assertIn("rows=2->0", captured.output[0])
        self.assertIn("shape=(0, 3)", captured.output[0])


class CompletedDaysTests(unittest.TestCase):
    def test_main_filters_today_and_future_without_shortening_history(self):
        source_min = date(2024, 5, 1)
        last_run = TODAY - timedelta(days=2)
        raw = pd.DataFrame(
            {
                "checked_at": [
                    source_min,
                    TODAY - timedelta(days=1),
                    TODAY,
                    TODAY + timedelta(days=1),
                ],
                "error_text": ["RuntimeError: failed"] * 4,
                "model_kind": ["Сутяжность"] * 4,
            }
        )
        settings = types.SimpleNamespace(
            schema="agrafana",
            table_errors="Querulus_errors",
            grafana_sqlalchemy_url="mock://unused",
            errors_lookback_days=DEFAULT_ERRORS_LOOKBACK_DAYS,
        )
        engine = mock.sentinel.engine
        cases = [
            (
                source_min,
                last_run,
                last_run - timedelta(days=DEFAULT_ERRORS_LOOKBACK_DAYS),
            ),
            (
                None,
                last_run,
                last_run - timedelta(days=DEFAULT_ERRORS_LOOKBACK_DAYS),
            ),
            (source_min, None, source_min),
            (
                None,
                None,
                TODAY - timedelta(days=DEFAULT_ERRORS_LOOKBACK_DAYS),
            ),
        ]
        for minimum, stored, expected_since in cases:
            with (
                self.subTest(source_min=minimum, last_run=stored),
                mock.patch.object(
                    errors, "load_settings", return_value=settings
                ),
                mock.patch.object(errors, "get_engine", return_value=engine),
                mock.patch.object(
                    errors, "_source_min_check_date", return_value=minimum
                ),
                mock.patch.object(
                    errors, "_last_stored_run_date", return_value=stored
                ),
                mock.patch.object(
                    errors, "load_errors_frame", return_value=raw
                ) as load,
                mock.patch.object(errors, "datetime") as clock,
                mock.patch.object(
                    errors, "write_append_guarded", return_value=2
                ) as write,
            ):
                clock.now.return_value = datetime(2026, 12, 2, 12)

                self.assertEqual(errors.main(), 0)

                load.assert_called_once_with(settings, since=expected_since)
                write.assert_called_once()
                daily = write.call_args.args[0]
                self.assertEqual(
                    daily["run_date"].tolist(),
                    [source_min, TODAY - timedelta(days=1)],
                )
                self.assertEqual(daily["count"].tolist(), [1, 1])
                self.assertEqual(
                    write.call_args.kwargs,
                    {
                        "engine": engine,
                        "table": settings.table_errors,
                        "schema": settings.schema,
                        "guard_cols": GUARD_COLS,
                    },
                )


if __name__ == "__main__":
    unittest.main()
