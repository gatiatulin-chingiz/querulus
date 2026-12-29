"""Проверка живости ручейка: недельный сплит control/model и его вывод."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for directory in (PROJECT_ROOT / "monitoring", PROJECT_ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
if "pyodbc" not in sys.modules and importlib.util.find_spec("pyodbc") is None:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from pipeline import (  # noqa: E402 — monitoring path bootstrap
    fin_effect,
    stream_check,
)


def _row(
    incident,
    result,
    date,
    filial="Владимирский",
):
    """Строка витрины в зерне проверки: только 4 нужные колонки."""
    return {
        "НомерИнцидент": incident,
        "Филиал": filial,
        "ДатаЗаявления": pd.to_datetime(date, errors="coerce"),
        "РезультатПроверки": result,
    }


def _frame(*rows):
    return pd.DataFrame(list(rows))


def _settings(**overrides):
    base = dict(
        fin_effect_monitoring_path="",
        schema="agrafana",
        table_fin_effect="Querulus_FinEffect",
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


class StreamSplitTests(unittest.TestCase):
    def test_split_counts_weeks_and_filials(self):
        """Неделя — понедельник ISO по дате заявления; филиалы раздельно."""
        df = _frame(
            _row("0001", -100, "2026-12-22"),  # неделя 2026-12-21
            _row("0002", 1, "2026-12-21"),
            _row("0003", 0, "2026-12-27"),
            _row("0004", -100, "2026-12-28", "Омский"),
            _row("0005", None, "2026-12-29", "Омский"),
        )
        out = stream_check.build_stream_split_frame(df, weeks=8)

        self.assertEqual(
            sorted({str(value) for value in out["week_start"]}),
            ["2026-12-21", "2026-12-28"],
        )
        network = out.loc[out["filial"].eq("(все)")].sort_values("week_start")
        self.assertEqual(network["n_incidents"].tolist(), [3, 2])
        self.assertEqual(network["n_model"].tolist(), [2, 0])
        self.assertEqual(network["n_control"].tolist(), [1, 1])
        self.assertAlmostEqual(float(network["coverage"].iloc[0]), 2 / 3)
        # Инцидент без метки — в инцидентах, но вне знаменателя доли.
        self.assertAlmostEqual(float(network["coverage"].iloc[1]), 0.0)

        omsk = out.loc[out["filial"].eq("Омский")].sort_values("week_start")
        self.assertEqual(
            omsk["week_start"].tolist(),
            [pd.Timestamp("2026-12-28").date()],
        )
        self.assertEqual(omsk["n_model"].tolist(), [0])
        self.assertEqual(omsk["n_control"].tolist(), [1])

        self.assertEqual(set(out["slot"]), {stream_check.STREAM_SLOT})
        self.assertEqual(set(out["stem"]), {fin_effect.FIN_EFFECT_STEM})
        self.assertEqual(
            set(out["formula_version"]), {stream_check.STREAM_FORMULA}
        )
        self.assertEqual(set(out["model_label"]), {stream_check.STREAM_LABEL})
        self.assertEqual(list(out.columns), list(fin_effect.WIDE_COLS))
        for column in ("itt", "net", "annual_window_yult", "gap_pp"):
            self.assertTrue(out[column].isna().all(), column)

    def test_incident_with_both_arms_leaves_the_denominator(self):
        """−100 и 0/1 на одном инциденте — нарушена рука, в сплит не идёт."""
        df = _frame(
            _row("0001", -100, "2026-12-22"),
            _row("0001", 1, "2026-12-23"),
            _row("0002", 1, "2026-12-24"),
        )
        out = stream_check.build_stream_split_frame(df, weeks=4)
        network = out.loc[out["filial"].eq("(все)")]

        self.assertEqual(network["n_incidents"].tolist(), [2])
        self.assertEqual(network["n_model"].tolist(), [1])
        self.assertEqual(network["n_control"].tolist(), [0])
        # Смешанный инцидент + чистый model: деления нет → coverage = 1.0.
        self.assertAlmostEqual(float(network["coverage"].iloc[0]), 1.0)

    def test_unreadable_dates_are_dropped_with_a_warning(self):
        df = _frame(
            _row("0001", -100, "не дата"),
            _row("0002", 1, "2026-12-21"),
        )
        with self.assertLogs("stream_check", level="WARNING") as logs:
            out = stream_check.build_stream_split_frame(df, weeks=4)

        self.assertEqual(len(out), 2)  # сеть + филиал на одну неделю
        self.assertIn("вне недель", "\n".join(logs.output))

    def test_weeks_window_keeps_only_recent_history(self):
        mondays = [
            pd.Timestamp("2026-11-16") + pd.Timedelta(weeks=offset)
            for offset in range(6)
        ]
        df = _frame(
            *[
                _row(f"{number:04d}", -100 if number % 2 else 1, day)
                for number, day in enumerate(mondays, start=1)
            ]
        )
        out = stream_check.build_stream_split_frame(df, weeks=3)

        weeks = sorted({str(value) for value in out["week_start"]})
        self.assertEqual(
            weeks,
            ["2026-12-07", "2026-12-14", "2026-12-21"],
        )

    def test_invalid_window_depth_raises(self):
        with self.assertRaises(ValueError):
            stream_check.build_stream_split_frame(
                _frame(_row("0001", 1, "2026-12-21")), weeks=0
            )

    def test_empty_vitrina_returns_empty_wide_frame(self):
        out = stream_check.build_stream_split_frame(
            pd.DataFrame(columns=list(stream_check._STREAM_COLUMNS))
        )
        self.assertTrue(out.empty)
        self.assertEqual(list(out.columns), list(fin_effect.WIDE_COLS))


class StreamLoaderTests(unittest.TestCase):
    def test_sql_select_is_limited_by_date_and_contract_columns(self):
        seen = {}

        def fake_read_sql(sql, conn, params=None):
            seen["sql"] = sql
            seen["params"] = params
            return _frame(_row("0001", 1, "2026-12-21"))

        conn = mock.Mock()
        with (
            mock.patch.object(
                stream_check, "connect_oisuu", return_value=conn
            ),
            mock.patch.object(pd, "read_sql", side_effect=fake_read_sql),
        ):
            out = stream_check._load_stream_vitrina(
                _settings(), since="2026-04-20"
            )

        self.assertEqual(len(out), 1)
        conn.close.assert_called_once()
        for column in stream_check._STREAM_COLUMNS:
            self.assertIn(f"[{column}]", seen["sql"])
        self.assertIn(stream_check._VITRINA, seen["sql"])
        self.assertIn(f"WHERE [{stream_check._DATE_COL}] >= ?", seen["sql"])
        self.assertEqual(seen["params"], ["2026-04-20"])

    def test_missing_contract_column_fails_loudly(self):
        broken = _frame(_row("0001", 1, "2026-12-21")).drop(
            columns=[stream_check._RESULT_COL]
        )
        conn = mock.Mock()
        with (
            mock.patch.object(
                stream_check, "connect_oisuu", return_value=conn
            ),
            mock.patch.object(pd, "read_sql", return_value=broken),
            self.assertRaisesRegex(RuntimeError, "без колонок"),
        ):
            stream_check._load_stream_vitrina(_settings(), since="2026-04-20")
        conn.close.assert_called_once()

    def test_local_copy_is_used_when_configured(self):
        with mock.patch.object(
            stream_check,
            "_read_vitrina_table",
            return_value=_frame(_row("0001", -100, "2026-12-21")),
        ) as reader:
            out = stream_check._load_stream_vitrina(
                _settings(fin_effect_monitoring_path="C:/tmp/vitrina.parquet"),
                since="2026-04-20",
            )

        reader.assert_called_once_with(Path("C:/tmp/vitrina.parquet"))
        self.assertEqual(len(out), 1)


class StreamHealthLogTests(unittest.TestCase):
    def test_dead_network_week_and_stalled_filials_are_warned(self):
        df = _frame(
            _row("0001", 1, "2026-12-21"),
            _row("0002", 0, "2026-12-22", "Омский"),
            _row("0003", -100, "2026-12-14"),  # контрольная неделя была живой
        )
        frame = stream_check.build_stream_split_frame(df, weeks=6)
        with self.assertLogs("stream_check", level="INFO") as logs:
            stream_check.log_stream_health(frame, stale_days=400)
        output = "\n".join(logs.output)

        self.assertIn("WARNING", output)
        self.assertIn("STREAM DEAD", output)
        self.assertIn("stream check summary", output)
        self.assertIn("Владимирский", output)
        self.assertIn("Омский", output)

    def test_dead_weeks_over_the_window_are_listed(self):
        mondays = [
            pd.Timestamp("2026-12-07") + pd.Timedelta(weeks=offset)
            for offset in range(3)
        ]
        df = _frame(
            _row("0001", -100, "2026-11-16"),
            *[_row(f"{n:04d}", 1, day) for n, day in enumerate(mondays, 2)],
        )
        frame = stream_check.build_stream_split_frame(df, weeks=8)
        with self.assertLogs("stream_check", level="WARNING") as logs:
            stream_check.log_stream_health(frame, stale_days=400)
        output = "\n".join(logs.output)

        self.assertIn("сеть за окно", output)
        self.assertIn("недель без control: 3 из 4", output)

    def test_healthy_split_logs_no_warning(self):
        df = _frame(
            _row("0001", 1, "2026-12-21"),
            _row("0002", -100, "2026-12-22"),
            _row("0003", -100, "2026-12-23", "Омский"),
            _row("0004", 0, "2026-12-24", "Омский"),
        )
        frame = stream_check.build_stream_split_frame(df, weeks=6)
        with self.assertLogs("stream_check", level="INFO") as logs:
            stream_check.log_stream_health(frame, stale_days=400)
        output = "\n".join(logs.output)

        self.assertNotIn("STREAM DEAD", output)
        self.assertNotIn("STREAM LOW", output)
        self.assertIn("stream check summary", output)

    def test_all_flow_into_control_is_dead(self):
        df = _frame(
            _row("0001", -100, "2026-12-21"), _row("0002", -100, "2026-12-22")
        )
        frame = stream_check.build_stream_split_frame(df, weeks=6)
        with self.assertLogs("stream_check", level="WARNING") as logs:
            stream_check.log_stream_health(frame, stale_days=400)

        self.assertIn("весь поток уходит в control", "\n".join(logs.output))

    def test_low_control_share_is_warned(self):
        rows = [_row(f"{n:04d}", 1, "2026-12-21") for n in range(30)]
        rows.append(_row("9000", -100, "2026-12-22"))
        frame = stream_check.build_stream_split_frame(_frame(*rows), weeks=6)
        with self.assertLogs("stream_check", level="WARNING") as logs:
            stream_check.log_stream_health(
                frame, min_control_share=0.05, stale_days=400
            )

        self.assertIn("STREAM LOW", "\n".join(logs.output))

    def test_stale_vitrina_is_warned(self):
        frame = stream_check.build_stream_split_frame(
            _frame(
                _row("0001", 1, "2026-01-05"), _row("0002", -100, "2026-01-06")
            ),
            weeks=6,
        )
        with self.assertLogs("stream_check", level="WARNING") as logs:
            stream_check.log_stream_health(frame, stale_days=21)

        self.assertIn("STREAM STALE", "\n".join(logs.output))

    def test_empty_split_is_warned_without_crashing(self):
        with self.assertLogs("stream_check", level="WARNING") as logs:
            stream_check.log_stream_health(
                pd.DataFrame(columns=list(fin_effect.WIDE_COLS))
            )

        self.assertIn("сплит пуст", "\n".join(logs.output))


class StreamThresholdsTests(unittest.TestCase):
    def setUp(self):
        for name in (
            stream_check._WEEKS_ENV,
            stream_check._MIN_SHARE_ENV,
            stream_check._STALE_ENV,
        ):
            os.environ.pop(name, None)

    def test_defaults_without_env(self):
        self.assertEqual(
            stream_check.read_stream_thresholds(),
            {
                "weeks": stream_check._WEEKS_DEFAULT,
                "min_control_share": stream_check._MIN_SHARE_DEFAULT,
                "stale_days": stream_check._STALE_DEFAULT,
            },
        )

    def test_blank_env_falls_back_to_default(self):
        with mock.patch.dict(os.environ, {stream_check._WEEKS_ENV: "  "}):
            self.assertEqual(
                stream_check.read_stream_thresholds()["weeks"],
                stream_check._WEEKS_DEFAULT,
            )

    def test_env_overrides_are_applied(self):
        with mock.patch.dict(
            os.environ,
            {
                stream_check._WEEKS_ENV: "5",
                stream_check._MIN_SHARE_ENV: "0.2",
                stream_check._STALE_ENV: "30",
            },
        ):
            self.assertEqual(
                stream_check.read_stream_thresholds(),
                {"weeks": 5, "min_control_share": 0.2, "stale_days": 30},
            )

    def test_bad_thresholds_raise(self):
        for env in (
            {stream_check._WEEKS_ENV: "abc"},
            {stream_check._WEEKS_ENV: "0"},
            {stream_check._WEEKS_ENV: "2.5"},
            {stream_check._MIN_SHARE_ENV: "половина"},
            {stream_check._STALE_ENV: "-1"},
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertRaises(
                    ValueError, stream_check.read_stream_thresholds
                )


class StreamRunTests(unittest.TestCase):
    def setUp(self):
        for name in (
            stream_check._WEEKS_ENV,
            stream_check._MIN_SHARE_ENV,
            stream_check._STALE_ENV,
        ):
            os.environ.pop(name, None)

    def test_run_writes_stream_slot_with_replace_keys(self):
        vitrina = _frame(
            _row("0001", 1, "2026-12-21"),
            _row("0002", -100, "2026-12-22"),
        )
        with (
            mock.patch.object(
                stream_check, "_load_stream_vitrina", return_value=vitrina
            ),
            mock.patch.object(
                stream_check, "write_replace_weeks", return_value=3
            ) as writer,
        ):
            rows = stream_check.run_stream_check(
                _settings(), engine=object(), since="2026-04-20"
            )

        self.assertEqual(rows, 3)
        kwargs = writer.call_args.kwargs
        self.assertEqual(kwargs["key_cols"], ["stem", "slot", "filial"])
        self.assertEqual(kwargs["week_col"], "week_start")
        self.assertEqual(kwargs["table"], "Querulus_FinEffect")
        self.assertEqual(kwargs["schema"], "agrafana")
        written = writer.call_args.args[0]
        self.assertEqual(set(written["slot"]), {stream_check.STREAM_SLOT})
        self.assertIn("(все)", set(written["filial"]))

    def test_injected_vitrina_skips_the_source_read(self):
        vitrina = _frame(
            _row("0001", 1, "2026-12-21"), _row("0002", -100, "2026-12-22")
        )
        with (
            mock.patch.object(
                stream_check,
                "_load_stream_vitrina",
                side_effect=AssertionError("источник не читаем"),
            ),
            mock.patch.object(
                stream_check, "write_replace_weeks", return_value=2
            ) as writer,
        ):
            rows = stream_check.run_stream_check(
                _settings(),
                engine=object(),
                since="2026-04-20",
                vitrina=vitrina,
            )

        self.assertEqual(rows, 2)
        self.assertEqual(len(writer.call_args.args[0]), 2)

    def test_env_window_depth_reaches_the_frame(self):
        mondays = [
            pd.Timestamp("2026-12-07") + pd.Timedelta(weeks=offset)
            for offset in range(4)
        ]
        vitrina = _frame(
            *[
                _row(f"{n:04d}", -100 if n % 2 else 1, day)
                for n, day in enumerate(mondays, start=1)
            ]
        )
        with (
            mock.patch.dict(os.environ, {stream_check._WEEKS_ENV: "2"}),
            mock.patch.object(
                stream_check, "_load_stream_vitrina", return_value=vitrina
            ),
            mock.patch.object(
                stream_check, "write_replace_weeks", return_value=0
            ) as writer,
        ):
            stream_check.run_stream_check(
                _settings(), engine=object(), since="2026-04-20"
            )

        written = writer.call_args.args[0]
        self.assertEqual(
            sorted({str(value) for value in written["week_start"]}),
            ["2026-12-21", "2026-12-28"],
        )

    def test_dry_run_skips_motor_write(self):
        vitrina = _frame(_row("0001", -100, "2026-12-21"))
        with (
            mock.patch.object(
                stream_check, "_load_stream_vitrina", return_value=vitrina
            ),
            mock.patch.object(stream_check, "write_replace_weeks") as writer,
        ):
            rows = stream_check.run_stream_check(
                _settings(), engine=None, since="2026-04-20", write=False
            )

        writer.assert_not_called()
        self.assertEqual(rows, 2)  # сеть + филиал

    def test_empty_vitrina_writes_nothing(self):
        with (
            mock.patch.object(
                stream_check,
                "_load_stream_vitrina",
                return_value=pd.DataFrame(
                    columns=list(stream_check._STREAM_COLUMNS)
                ),
            ),
            mock.patch.object(stream_check, "write_replace_weeks") as writer,
            self.assertLogs("stream_check", level="WARNING"),
        ):
            rows = stream_check.run_stream_check(
                _settings(), engine=object(), since="2026-04-20"
            )

        writer.assert_not_called()
        self.assertEqual(rows, 0)


class FinEffectIsolationTests(unittest.TestCase):
    def test_guarded_call_swallows_stream_failures(self):
        """Упавшая проверка не должна уносить с собой расчёт финэффекта."""
        config = types.SimpleNamespace(pilot_start="2026-04-20")
        boom = RuntimeError("boom")
        with (
            mock.patch.object(
                stream_check, "run_stream_check", side_effect=boom
            ),
            self.assertLogs("fin_effect", level="ERROR") as logs,
        ):
            fin_effect._run_stream_check_guarded(
                _settings(), engine=object(), config=config
            )
        self.assertIn("расчёт финэффекта не тронут", "\n".join(logs.output))

    def test_guarded_call_passes_pilot_start_and_engine(self):
        config = types.SimpleNamespace(pilot_start="2026-04-20")
        engine = object()
        with mock.patch.object(stream_check, "run_stream_check") as runner:
            fin_effect._run_stream_check_guarded(
                _settings(), engine=engine, config=config
            )

        runner.assert_called_once_with(
            mock.ANY, engine=engine, since="2026-04-20"
        )


if __name__ == "__main__":
    unittest.main()
