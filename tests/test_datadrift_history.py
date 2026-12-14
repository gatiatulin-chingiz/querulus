"""Дневная история дрифта: скользящие окна логов по ``time_stamp``."""

from __future__ import annotations

import json
import sys
import types
import unittest
from datetime import date, datetime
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
from pipeline.datadrift import (  # noqa: E402
    _key_date,
    _log_dates,
    _model_launch_dates,
    _window_slices,
)


def _raw(rows: list[tuple[int, object]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "process_id": [pid for pid, _ in rows],
            "time_stamp": [ts for _, ts in rows],
        }
    )


class LogDatesTests(unittest.TestCase):
    def test_parses_strings_and_datetimes(self):
        raw = _raw(
            [
                (1, "2026-04-09 10:00:00"),
                (2, datetime(2026, 4, 10, 23, 59)),
                (3, None),
            ]
        )
        dates = _log_dates(raw)
        self.assertEqual(dates.iloc[0], date(2026, 4, 9))
        self.assertEqual(dates.iloc[1], date(2026, 4, 10))
        self.assertTrue(pd.isna(dates.iloc[2]))

    def test_missing_column_gives_empty(self):
        raw = pd.DataFrame({"process_id": [1, 2]})
        self.assertTrue(_log_dates(raw).empty)

    def test_key_date_normalizes_db_types(self):
        self.assertEqual(_key_date(date(2026, 4, 9)), "2026-04-09")
        self.assertEqual(_key_date(datetime(2026, 4, 9, 15, 30)), "2026-04-09")
        self.assertEqual(_key_date("2026-04-09"), "2026-04-09")


class ExistingKeysTests(unittest.TestCase):
    def test_missing_table_gives_empty(self):
        with mock.patch.object(
            datadrift.pd, "read_sql", side_effect=RuntimeError("no table")
        ):
            keys = datadrift._existing_drift_keys(
                object(), mock.Mock(schema="agrafana", table_drift="t")
            )
        self.assertEqual(keys, set())

    def test_normalizes_db_dates(self):
        frame = pd.DataFrame(
            {
                "date": [date(2026, 4, 9), datetime(2026, 4, 10, 0, 0)],
                "model_name": ["m_clf", "m_rg"],
                "track": ["input", "input"],
            }
        )
        with mock.patch.object(datadrift.pd, "read_sql", return_value=frame):
            keys = datadrift._existing_drift_keys(
                object(), mock.Mock(schema="agrafana", table_drift="t")
            )
        self.assertEqual(
            keys,
            {
                ("2026-04-09", "m_clf", "input"),
                ("2026-04-10", "m_rg", "input"),
            },
        )


class WindowSlicesTests(unittest.TestCase):
    def setUp(self):
        self.raw = _raw(
            [
                (1, "2026-04-09 10:00"),
                (2, "2026-04-10 10:00"),
                (3, "2026-04-10 18:00"),
                (4, "2026-04-11 10:00"),
                (5, "2026-04-12 10:00"),
            ]
        )
        self.dates = _log_dates(self.raw)
        self.today = date(2026, 4, 12)

    def test_points_skip_today_and_use_rolling_window(self):
        slices = _window_slices(
            self.raw,
            self.dates,
            existing=set(),
            track="input",
            model_names=("m_clf", "m_rg"),
            today=self.today,
        )
        self.assertEqual(
            [d for d, _ in slices],
            [date(2026, 4, 9), date(2026, 4, 10), date(2026, 4, 11)],
        )
        # окно копит предыдущие дни: 1, 1+2, 1+2+1
        self.assertEqual([len(df) for _, df in slices], [1, 3, 4])

    def test_window_covers_previous_13_days_only(self):
        raw = _raw(
            [
                (1, "2026-03-05 10:00"),  # 15 дней до 03-20 → вне окна
                (2, "2026-03-06 10:00"),  # 14 дней до 03-20 → вне окна
                (3, "2026-03-07 10:00"),  # 13 дней до 03-20 → в окне
                (4, "2026-03-20 10:00"),
            ]
        )
        dates = _log_dates(raw)
        slices = dict(
            _window_slices(
                raw,
                dates,
                existing=set(),
                track="input",
                model_names=("m",),
                today=date(2026, 3, 21),
            )
        )
        self.assertEqual(len(slices[date(2026, 3, 20)]), 2)  # 03-07 и 03-20
        self.assertEqual(len(slices[date(2026, 3, 7)]), 3)  # 03-05..03-07

    def test_fully_covered_day_skipped(self):
        existing = {
            ("2026-04-09", "m_clf", "input"),
            ("2026-04-09", "m_rg", "input"),
        }
        slices = _window_slices(
            self.raw,
            self.dates,
            existing=existing,
            track="input",
            model_names=("m_clf", "m_rg"),
            today=self.today,
        )
        self.assertNotIn(date(2026, 4, 9), [d for d, _ in slices])

    def test_partially_covered_day_included(self):
        existing = {("2026-04-09", "m_clf", "input")}
        slices = _window_slices(
            self.raw,
            self.dates,
            existing=existing,
            track="input",
            model_names=("m_clf", "m_rg"),
            today=self.today,
        )
        self.assertIn(date(2026, 4, 9), [d for d, _ in slices])

    def test_other_track_does_not_cover(self):
        existing = {
            ("2026-04-09", "m_clf", "model_output"),
            ("2026-04-09", "m_rg", "model_output"),
        }
        slices = _window_slices(
            self.raw,
            self.dates,
            existing=existing,
            track="input",
            model_names=("m_clf", "m_rg"),
            today=self.today,
        )
        self.assertIn(date(2026, 4, 9), [d for d, _ in slices])

    def test_no_dates_gives_empty(self):
        self.assertEqual(
            _window_slices(
                self.raw,
                pd.Series([], dtype="object"),
                existing=set(),
                track="input",
                model_names=("m",),
                today=self.today,
            ),
            [],
        )

    def test_min_date_drops_earlier_history(self):
        slices = _window_slices(
            self.raw,
            self.dates,
            existing=set(),
            track="input",
            model_names=("m",),
            today=self.today,
            min_date=date(2026, 4, 10),
        )
        self.assertEqual(
            [d for d, _ in slices],
            [date(2026, 4, 10), date(2026, 4, 11)],
        )
        # окно первой точки не захватывает 04-09
        self.assertEqual([len(df) for _, df in slices], [2, 3])

    def test_min_date_after_last_day_gives_empty(self):
        self.assertEqual(
            _window_slices(
                self.raw,
                self.dates,
                existing=set(),
                track="input",
                model_names=("m",),
                today=self.today,
                min_date=date(2026, 5, 1),
            ),
            [],
        )


class ModelLaunchDatesTests(unittest.TestCase):
    def _route_logs(self, raw: pd.DataFrame) -> list:
        return [
            (
                {"kind": "model", "track": "model_output"},
                raw,
                _log_dates(raw),
            )
        ]

    def test_first_day_per_slot_ignores_other_models(self):
        raw = pd.DataFrame(
            {
                "process_id": [1, 2, 3],
                "time_stamp": [
                    "2026-04-09 10:00",
                    "2026-04-10 10:00",
                    "2026-04-11 10:00",
                ],
                "json_file": [
                    json.dumps(
                        {
                            "main_response": {
                                "usage_model": "m_old",
                                "df": {"output": [{"x": 1}]},
                            }
                        }
                    ),
                    json.dumps(
                        {
                            "main_response": {
                                "usage_model": "m1",
                                "df": {"output": [{"x": 1}]},
                            }
                        }
                    ),
                    json.dumps(
                        {
                            "second_response": {
                                "df": {"output_outboxml": [{"y": 2}]}
                            }
                        }
                    ),
                ],
            }
        )
        launch = _model_launch_dates(
            self._route_logs(raw),
            [
                {"slot": "main", "stem": "m1"},
                {"slot": "second", "stem": "m2"},
            ],
        )
        self.assertEqual(
            launch,
            {"m1": date(2026, 4, 10), "m2": date(2026, 4, 11)},
        )

    def test_model_missing_from_logs_has_no_key(self):
        raw = pd.DataFrame(
            {
                "process_id": [1],
                "time_stamp": ["2026-04-09 10:00"],
                "json_file": [
                    json.dumps(
                        {
                            "main_response": {
                                "usage_model": "m_old",
                                "df": {"output": [{"x": 1}]},
                            }
                        }
                    )
                ],
            }
        )
        launch = _model_launch_dates(
            self._route_logs(raw), [{"slot": "main", "stem": "m1"}]
        )
        self.assertEqual(launch, {})

    def test_known_launch_wins_only_when_not_later_than_logs(self):
        raw = pd.DataFrame(
            {
                "process_id": [1],
                "time_stamp": ["2026-04-10 10:00"],
                "json_file": [
                    json.dumps(
                        {
                            "main_response": {
                                "usage_model": "m1",
                                "df": {"output": [{"x": 1}]},
                            }
                        }
                    )
                ],
            }
        )
        route_logs = self._route_logs(raw)
        states = [{"slot": "main", "stem": "m1"}]
        self.assertEqual(
            _model_launch_dates(
                route_logs,
                states,
                known_launch={"m1": date(2026, 4, 1)},
            ),
            {"m1": date(2026, 4, 1)},
        )
        self.assertEqual(
            _model_launch_dates(
                route_logs,
                states,
                known_launch={"m1": date(2026, 4, 20)},
            ),
            {"m1": date(2026, 4, 10)},
        )


class IncrementalWindowTests(unittest.TestCase):
    def setUp(self):
        self.states = [{"stem": "m", "clf_name": "m_clf", "rg_name": "m_rg"}]

    def test_route_fetch_since_full_history_for_new_model(self):
        existing = {("2026-05-10", "m_clf", "input")}
        self.assertIsNone(
            datadrift._route_fetch_since(
                {"track": "input"}, self.states, existing
            )
        )

    def test_route_fetch_since_uses_earliest_last_date_minus_window(self):
        existing = {
            ("2026-05-10", "m_clf", "input"),
            ("2026-05-05", "m_rg", "input"),
            ("2026-01-01", "m_clf", "model_output"),
            ("2026-01-01", "m_rg", "model_output"),
        }
        since = datadrift._route_fetch_since(
            {"track": "input"}, self.states, existing
        )
        self.assertEqual(since, datetime(2026, 4, 22, 0, 0))

    def test_existing_launch_dates_take_min_across_names_and_tracks(self):
        existing = {
            ("2026-05-10", "m_clf", "input"),
            ("2026-04-01", "m_rg", "model_output"),
            ("2026-01-01", "other", "input"),
        }
        self.assertEqual(
            datadrift._existing_launch_dates(self.states, existing),
            {"m": date(2026, 4, 1)},
        )


class QueryLogSinceTests(unittest.TestCase):
    def test_since_is_bound_to_oracle_query(self):
        from pipeline import db

        frame = pd.DataFrame(
            {
                "PROCESS_ID": [1],
                "TIME_STAMP": ["2026-05-10 10:00"],
                "JSON_FILE": ["{}"],
            }
        )
        since = datetime(2026, 4, 22, 0, 0)
        with (
            mock.patch.object(
                db,
                "get_uu_json_log_table",
                return_value="rtdm.spr_uu_json_log",
            ),
            mock.patch.object(
                db.pd, "read_sql_query", return_value=frame
            ) as read,
            mock.patch.object(db, "_read_lobs", side_effect=lambda df: df),
        ):
            out = db.query_spr_uu_json_log(
                mock.sentinel.conn,
                system_from="A",
                system_to="B",
                since=since,
            )
        query = read.call_args.args[0]
        self.assertIn("AND time_stamp >= :since", query)
        self.assertEqual(
            read.call_args.kwargs["params"],
            {"system_from": "A", "system_to": "B", "since": since},
        )
        self.assertEqual(
            list(out.columns), ["process_id", "time_stamp", "json_file"]
        )


if __name__ == "__main__":
    unittest.main()
