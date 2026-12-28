"""Synthetic weekly parity, incident coverage and failure-path regressions."""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import tempfile
import types
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for directory in (PROJECT_ROOT / "monitoring", PROJECT_ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
if "pyodbc" not in sys.modules and importlib.util.find_spec("pyodbc") is None:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from pipeline import fin_effect as pipeline  # noqa: E402
from querulus.fin_effect import excel_monitoring as calculation  # noqa: E402
from querulus.fin_effect import monitoring_snapshots as snapshots  # noqa: E402


def _row(incident, loss, result, date="2026-04-20", filial="Владимирский"):
    return {
        "НомерИнцидент": incident,
        "Убыток": loss,
        "Филиал": filial,
        "ФормаВозмещения": "Денежная",
        "УбытокСтатус": "Первичный",
        "ТипОбъектаАвтотранспорт": 1,
        "РезультатПроверки": result,
        "СуммаПлатежа": 1000.0 + int(loss) * 37,
        "СуммаКВыплате": 1000.0 + int(loss) * 37,
        "СуммаОсновногоДолгаЗаявлено": 10000.0,
        "Сумма рекомендованная к доплате по модулю": 200.0,
        "Иные затраты": 50.0,
        "Выплата по модели": 0,
        "Заключено соглашение": 1,
        "ВызовМодельСутяжность": 1,
        "Дата вызова модели сутяжности": date,
        "ДатаЗаявления": date,
        "ДатаУрегулирования": date,
        "Cумма выплаты по претензии": 100.0 if result == -100 else 0.0,
        "Сумма выплат по ФУ": 0.0,
        "Сумма выплаты по суду": 0.0,
        "ЕМР+20": 0,
        "ПереплатаЕМР+(безКВ)": 0.0,
        "Выплата из лимитов директоров филиалов": 0,
        "СогласованнаяСуммаКВ": 0.0,
    }


def _monitoring():
    return pd.DataFrame(
        [
            _row("0001", "000001", -100),
            _row("0002", "000002", 1),
            _row("0002", "000003", 1),
        ]
    )


def _retro():
    rows = []
    for month in range(1, 13):
        for filial, multiplier in (("Владимирский", 1), ("Другой", 2)):
            rows.append(
                {
                    "FILIAL": filial,
                    "PAYMENT_ORDER_DATE_TIME": f"2024-{month:02d}-15",
                    "TARGET_FREQ_AMOUNT": 3000.0 * multiplier
                    if month % 3
                    else 0,
                    "RECOVEREDMAINDEBT_LAST_INST_SUM": 10000.0,
                    "Сумма_взыскано_по_ФУ": 100.0 if month % 2 else 0,
                    "Суммы_взыскано_по_иску": 100.0 if month % 4 == 0 else 0,
                }
            )
    # Outside the explicit lookback window: catches accidental date changes.
    for year in (2020, 2025):
        for filial in ("Владимирский", "Другой"):
            rows.append(
                {
                    **rows[0],
                    "FILIAL": filial,
                    "PAYMENT_ORDER_DATE_TIME": f"{year}-06-15",
                    "TARGET_FREQ_AMOUNT": 900000.0,
                }
            )
    return pd.DataFrame(rows)


def _parity_monitoring():
    rows = []
    for branch, filial in enumerate(("Владимирский", "Омский")):
        control = f"{branch + 1:06d}"
        rows.append(_row(control, control, -100, "2026-04-27", filial))
        for batch, date in enumerate(("2026-05-04", "2026-05-11")):
            for result in (0, 1):
                base = 10 + branch * 20 + batch * 4 + result * 2
                incident = f"{base:06d}"
                for loss_index in range(2):
                    loss = f"{base + loss_index:06d}"
                    row = _row(incident, loss, result, date, filial)
                    if loss_index:
                        row["РезультатПроверки"] = np.nan
                    rows.append(row)
    rows.append(rows[-1].copy())  # duplicate loss must not enter coverage
    excluded = _row("000099", "000099", 1, "2026-04-20")
    excluded["ФормаВозмещения"] = "Списанный"
    rows.append(excluded)
    return pd.DataFrame(rows)


def _uncached_public(monitoring, retro, *, priors, **kwargs):
    # Reference: original public calls recompute priors for every eligible
    # subset; no calculations or result fields are stubbed out.
    return calculation.estimate_monitoring_effect(monitoring, retro, **kwargs)


def _job(monitoring=None, retro=None, as_of="2026-04-26"):
    return pipeline.FinEffectJob(
        monitoring_df=_monitoring() if monitoring is None else monitoring,
        retro_df=_retro() if retro is None else retro,
        stem="test",
        model_label="Synthetic",
        pilot_start="2026-04-20",
        as_of=as_of,
    )


class WeeklyFinEffectTests(unittest.TestCase):
    def test_weekly_main_counts_agreement_on_any_eligible_loss(self):
        monitoring = pd.DataFrame(
            [
                _row("0001", "000001", -100),
                _row("0002", "000002", 1),
                _row("0002", "000003", 1),
                _row("0002", "000004", 1),
            ]
        )
        monitoring["Заключено соглашение"] = 0
        monitoring.loc[1, "ФормаВозмещения"] = "Соглашение"

        prepared, _, _ = calculation._prepare_monitoring_contract(
            monitoring, t_calc="2026-04-26"
        )
        model = prepared.loc[prepared["_group"].eq("model")].iloc[0]
        self.assertEqual(model["ФормаВозмещения"], "Соглашение")
        self.assertTrue(model["_agreement"])

        result = pipeline.compute_fin_effect_snapshot(
            _job(monitoring=monitoring)
        )
        wide = pipeline.build_wide_frame(result)
        self.assertEqual(set(wide["slot"]), {"main"})
        network = wide.loc[wide["filial"].eq("(все)")].iloc[0]
        self.assertEqual(network["n_control"], 1)
        self.assertEqual(network["n_model"], 1)
        self.assertEqual(network["agreement_share_control"], 0.0)
        self.assertEqual(network["agreement_share_model"], 100.0)
        self.assertEqual(network["agreement_share_lift_pp"], 100.0)

    def test_local_synthetic_builder_imports_and_produces_inputs(self):
        sys.path.insert(0, str(PROJECT_ROOT / "monitoring/local/synthetic"))
        self.addCleanup(sys.path.pop, 0)
        import run_fin_effect

        monitoring, retro = run_fin_effect.build_synthetic_frames(
            n_monitoring=20, n_retro=30
        )
        self.assertEqual(len(monitoring), 20)
        self.assertEqual(len(retro), 30)
        self.assertIn("TARGET_FREQ_AMOUNT", retro)

    def assert_dataclass_equal(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        for field in fields(actual):
            with self.subTest(field=field.name):
                left, right = (
                    getattr(actual, field.name),
                    getattr(expected, field.name),
                )
                if isinstance(left, pd.DataFrame):
                    pd.testing.assert_frame_equal(
                        left, right, check_exact=True, obj=field.name
                    )
                else:
                    self.assertEqual(left, right)

    def test_every_weekly_field_matches_uncached_public_calls(self):
        for retro_as_of in (None, "2025-02-28"):
            with self.subTest(retro_as_of=retro_as_of):
                monitoring, retro = _parity_monitoring(), _retro()
                original_monitoring, original_retro = (
                    monitoring.copy(),
                    retro.copy(),
                )
                kwargs = {
                    "pilot_start": "2026-04-20",
                    "as_of": "2026-05-20",
                    "residual_share": 0.13,
                    "discount_rate": 0.08,
                    "lookback_years": 1.25,
                    "retro_as_of": retro_as_of,
                    "bootstrap_iterations": 0,
                    "bootstrap_compliance_iterations": 0,
                    "bootstrap_n_jobs": 1,
                    "min_rows": 2,
                }
                with (
                    mock.patch.object(
                        snapshots,
                        "compute_terminal_priors",
                        wraps=calculation.compute_terminal_priors,
                    ) as priors,
                    mock.patch.object(
                        snapshots,
                        "_estimate_monitoring_effect",
                        wraps=calculation._estimate_monitoring_effect,
                    ) as estimate,
                ):
                    cached = snapshots.run_weekly_monitoring_series(
                        monitoring, retro, **kwargs
                    )
                priors.assert_called_once_with(
                    retro,
                    pilot_filials=calculation.PILOT_FILIALS,
                    lookback_years=1.25,
                    as_of=retro_as_of,
                )
                passed = [
                    call.kwargs["priors"] for call in estimate.call_args_list
                ]
                self.assertTrue(all(value is passed[0] for value in passed))
                with mock.patch.object(
                    snapshots,
                    "_estimate_monitoring_effect",
                    side_effect=_uncached_public,
                ) as public_calls:
                    uncached = snapshots.run_weekly_monitoring_series(
                        monitoring, retro, **kwargs
                    )
                self.assertEqual(public_calls.call_count, estimate.call_count)
                self.assert_dataclass_equal(cached, uncached)
                self.assertEqual(
                    cached.weekly["status"].tolist(),
                    ["skipped_small_n", "error", "ok", "ok", "ok"],
                )
                self.assertEqual(
                    cached.weekly.loc[
                        cached.weekly["status"].eq("ok"), "n_rows"
                    ].tolist(),
                    [6, 10, 10],
                )
                for name in (
                    "filial_deltas",
                    "group_deltas",
                    "loss_drivers",
                    "path_shares_weekly",
                    "filial_effects_weekly",
                    "instruments_attention_weekly",
                ):
                    self.assertFalse(getattr(cached, name).empty, name)
                self.assertTrue(cached.weekly["yult_ci_low"].isna().all())
                pd.testing.assert_frame_equal(monitoring, original_monitoring)
                pd.testing.assert_frame_equal(retro, original_retro)

    def test_public_signature_and_all_calculation_fields_are_preserved(self):
        signature = inspect.signature(calculation.estimate_monitoring_effect)
        self.assertNotIn("priors", signature.parameters)
        self.assertEqual(
            signature.parameters["retro_as_of"].default, "2025-06-30"
        )
        self.assertEqual(
            signature.parameters["bootstrap_iterations"].default, 1000
        )
        kwargs = {
            "t_calc": "2026-04-26",
            "bootstrap_iterations": 0,
            "bootstrap_compliance_iterations": 0,
            "bootstrap_n_jobs": 1,
        }
        monitoring = _monitoring()
        model_one = monitoring["РезультатПроверки"].eq(1)
        monitoring.loc[model_one, "Иные затраты"] = 0.0
        public = calculation.estimate_monitoring_effect(
            monitoring, _retro(), **kwargs
        )
        priors = calculation.compute_terminal_priors(
            _retro(), pilot_filials=calculation.PILOT_FILIALS
        )
        private = calculation._estimate_monitoring_effect(
            monitoring, _retro(), priors=priors, **kwargs
        )
        self.assert_dataclass_equal(public, private)
        self.assertTrue(public.bootstrap_samples.empty)
        self.assertTrue(public.bootstrap_compliance_samples.empty)
        # Hypothetical execution remains distinct from actual paid amounts.
        model = public.frame.loc[public.frame["_group"].eq("model")].iloc[0]
        self.assertEqual(model["_forced_extra"], 200)
        self.assertEqual(model["_paid_base"], model["_paid_to_date"] + 200)

    def test_empty_or_small_weeks_do_not_compute_priors(self):
        for empty in (True, False):
            with self.subTest(empty=empty):
                monitoring = _monitoring().iloc[:0] if empty else _monitoring()
                with (
                    mock.patch.object(
                        snapshots, "compute_terminal_priors"
                    ) as priors,
                    mock.patch.object(
                        snapshots, "_estimate_monitoring_effect"
                    ) as estimate,
                    self.assertLogs(snapshots.__name__, level="INFO") as logs,
                ):
                    series = snapshots.run_weekly_monitoring_series(
                        monitoring,
                        pd.DataFrame(),
                        pilot_start="2026-04-20",
                        as_of="2026-05-10",
                        min_rows=50,
                    )
                priors.assert_not_called()
                estimate.assert_not_called()
                self.assertTrue(
                    series.weekly["status"].eq("skipped_small_n").all()
                )
                self.assertTrue(series.filial_effects_weekly.empty)
                text = "\n".join(logs.output)
                self.assertEqual(text.count("weekly start"), 3)
                self.assertEqual(text.count("weekly done"), 3)
                self.assertIn("duration=", text)
                self.assertIn(" -> None", text)

    def test_invariant_priors_error_is_computed_once_and_reported_per_week(
        self,
    ):
        retro = _retro().drop(columns="TARGET_FREQ_AMOUNT")
        with (
            mock.patch.object(
                snapshots,
                "compute_terminal_priors",
                wraps=calculation.compute_terminal_priors,
            ) as priors,
            mock.patch.object(
                snapshots, "_estimate_monitoring_effect"
            ) as estimate,
            self.assertLogs(snapshots.__name__, level="INFO") as logs,
        ):
            series = snapshots.run_weekly_monitoring_series(
                _monitoring(),
                retro,
                pilot_start="2026-04-20",
                as_of="2026-05-10",
                min_rows=1,
            )
        self.assertEqual(priors.call_count, 1)
        estimate.assert_not_called()
        self.assertTrue(series.weekly["status"].eq("error").all())
        self.assertTrue(
            series.weekly["reason"].str.contains("TARGET_FREQ_AMOUNT").all()
        )
        self.assertTrue(series.filial_effects_weekly.empty)
        self.assertTrue(series.path_shares_weekly.empty)
        text = "\n".join(logs.output)
        self.assertEqual(text.count("weekly done"), 3)
        self.assertIn("status=error", text)
        self.assertIn("shape=(3,", text)

    def test_missing_application_date_logs_failed_weeks_without_priors(self):
        with (
            mock.patch.object(snapshots, "compute_terminal_priors") as priors,
            self.assertLogs(snapshots.__name__, level="INFO") as logs,
        ):
            series = snapshots.run_weekly_monitoring_series(
                _monitoring().drop(columns="ДатаЗаявления"),
                _retro(),
                pilot_start="2026-04-20",
                as_of="2026-04-26",
                min_rows=1,
            )
        priors.assert_not_called()
        self.assertEqual(series.weekly.iloc[0]["status"], "error")
        text = "\n".join(logs.output)
        self.assertIn("weekly start", text)
        self.assertIn("weekly done", text)

    def test_priors_are_local_to_each_series(self):
        with mock.patch.object(
            snapshots,
            "compute_terminal_priors",
            wraps=calculation.compute_terminal_priors,
        ) as priors:
            for _ in range(2):
                snapshots.run_weekly_monitoring_series(
                    _monitoring(),
                    _retro(),
                    pilot_start="2026-04-20",
                    as_of="2026-04-26",
                    min_rows=1,
                )
        self.assertEqual(priors.call_count, 2)

    def test_coverage_counts_incidents_not_losses_and_preserves_wide_contract(
        self,
    ):
        with self.assertLogs(snapshots.__name__, level="INFO") as logs:
            result = pipeline.compute_fin_effect_snapshot(_job())
        wide = pipeline.build_wide_frame(result)
        self.assertEqual(list(wide.columns), pipeline.WIDE_COLS)
        self.assertFalse(
            wide.duplicated(["week_start", "stem", "slot", "filial"]).any()
        )
        for _, row in wide.iterrows():
            self.assertEqual(row["n_incidents"], 2)
            self.assertEqual(row["n_model"], 1)
            self.assertEqual(row["n_control"], 1)
            self.assertEqual(row["coverage"], 0.5)
            self.assertEqual(row["model_label"], "Synthetic")
            self.assertEqual(
                row["week_start"], pd.Timestamp("2026-04-26").date()
            )
            self.assertEqual(row["formula_version"], snapshots.FORMULA_VERSION)
        overall = wide.loc[wide["filial"].eq(pipeline.FILIAL_ALL)].iloc[0]
        filial = wide.loc[wide["filial"].ne(pipeline.FILIAL_ALL)].iloc[0]
        self.assertEqual(filial["itt"], overall["itt"])
        self.assertEqual(overall["net"], overall["itt"] * overall["n_model"])
        self.assertTrue(filial[list(pipeline._ANNUAL_COLS)].isna().all())
        text = "\n".join(logs.output)
        self.assertIn("shape=(3,", text)
        self.assertIn(" -> (2,", text)

    def test_snapshot_recomputes_full_window_on_as_of_date(self):
        result = pipeline.compute_fin_effect_snapshot(
            _job(monitoring=_parity_monitoring(), as_of="2026-05-20")
        )
        wide = pipeline.build_wide_frame(result)
        self.assertEqual(
            set(wide["week_start"]),
            {pd.Timestamp("2026-05-20").date()},
        )
        overall = wide.loc[wide["filial"].eq(pipeline.FILIAL_ALL)].iloc[0]
        self.assertEqual(overall["n_incidents"], 10)

    def test_run_config_uses_shared_retro_window(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = pipeline._read_run_config()
        self.assertEqual(config.retro_as_of, calculation.RETRO_AS_OF_DEFAULT)
        with mock.patch.dict(
            os.environ,
            {"FIN_EFFECT_RETRO_AS_OF": "2025-02-28"},
            clear=True,
        ):
            config = pipeline._read_run_config()
        self.assertEqual(config.retro_as_of, "2025-02-28")

    def test_pipeline_snapshot_uses_shared_retro_window(self):
        with (
            mock.patch.object(
                snapshots,
                "compute_terminal_priors",
                wraps=calculation.compute_terminal_priors,
            ) as priors,
            mock.patch.object(
                snapshots,
                "_estimate_monitoring_effect",
                wraps=calculation._estimate_monitoring_effect,
            ) as estimate,
        ):
            result = pipeline.compute_fin_effect_snapshot(_job())
        self.assertEqual(
            priors.call_args.kwargs,
            {
                "pilot_filials": calculation.PILOT_FILIALS,
                "lookback_years": 2.0,
                "as_of": calculation.RETRO_AS_OF_DEFAULT,
            },
        )
        self.assertEqual(estimate.call_count, 1)
        self.assertEqual(
            estimate.call_args.kwargs["t_calc"],
            pd.Timestamp("2026-04-26"),
        )
        self.assertEqual(
            set(result.snapshot["week_start"]),
            {pd.Timestamp("2026-04-26").date()},
        )

    def test_main_writes_single_snapshot_for_as_of_without_weekly_slicing(
        self,
    ):
        settings = types.SimpleNamespace(
            schema="agrafana",
            table_fin_effect="test",
            grafana_sqlalchemy_url="unused",
        )
        config = pipeline.FinEffectRunConfig(
            stems=("test",),
            labels=(),
            pilot_start="2026-04-20",
            as_of="2026-05-10",
            retro_as_of=calculation.RETRO_AS_OF_DEFAULT,
        )
        job = _job(monitoring=_parity_monitoring(), as_of="2026-05-10")
        engine = mock.sentinel.engine
        with (
            mock.patch.object(
                pipeline, "load_settings", return_value=settings
            ),
            mock.patch.object(
                pipeline, "_read_run_config", return_value=config
            ),
            mock.patch.object(
                pipeline, "load_fin_effect_jobs", return_value=[job]
            ) as jobs,
            mock.patch.object(
                pipeline, "get_engine", return_value=engine
            ) as get_engine,
            mock.patch.object(
                pipeline, "write_replace_weeks", return_value=6
            ) as write,
        ):
            self.assertEqual(pipeline.main(), 0)
        jobs.assert_called_once_with(settings, config=config)
        get_engine.assert_called_once_with("unused")
        write.assert_called_once()
        wide = write.call_args.args[0]
        self.assertEqual(
            set(wide["week_start"]),
            {pd.Timestamp("2026-05-10").date()},
        )
        overall = wide.loc[wide["filial"].eq(pipeline.FILIAL_ALL)].iloc[0]
        self.assertEqual(overall["n_incidents"], 6)
        self.assertEqual(
            write.call_args.kwargs,
            {
                "engine": engine,
                "table": settings.table_fin_effect,
                "schema": settings.schema,
                "key_cols": ["stem", "slot", "filial"],
                "week_col": "week_start",
            },
        )

    def test_build_wide_rejects_unsuccessful_financial_placeholders(self):
        valid = pipeline.compute_fin_effect_snapshot(_job())
        for kind in ("empty", "itt", "net", "status", "nullable"):
            with self.subTest(kind=kind):
                snapshot = valid.snapshot.copy()
                if kind == "empty":
                    snapshot = snapshot.iloc[:0]
                elif kind == "status":
                    snapshot["status"] = "error"
                elif kind == "nullable":
                    snapshot["itt"] = pd.Series([pd.NA], dtype="Float64")
                else:
                    snapshot[kind] = np.nan
                with self.assertRaisesRegex(
                    RuntimeError, "no ok|unsuccessful|placeholder"
                ):
                    pipeline.build_wide_frame(
                        replace(valid, snapshot=snapshot)
                    )

    def test_failed_main_never_writes_and_corrected_rerun_builds_valid_rows(
        self,
    ):
        job = _job(
            retro=_retro().drop(columns="TARGET_FREQ_AMOUNT"),
            as_of="2026-05-10",
        )
        settings = types.SimpleNamespace(
            schema="agrafana",
            table_fin_effect="test",
            grafana_sqlalchemy_url="unused",
        )
        config = pipeline.FinEffectRunConfig(
            stems=("test",),
            labels=(),
            pilot_start="2026-04-20",
            as_of="2026-05-10",
            retro_as_of=calculation.RETRO_AS_OF_DEFAULT,
        )
        engine = mock.sentinel.engine
        real_compute = pipeline.compute_fin_effect_snapshot
        with (
            mock.patch.object(
                pipeline, "load_settings", return_value=settings
            ),
            mock.patch.object(
                pipeline, "_read_run_config", return_value=config
            ),
            mock.patch.object(
                pipeline, "load_fin_effect_jobs", return_value=[job]
            ) as jobs,
            mock.patch.object(
                pipeline,
                "compute_fin_effect_snapshot",
                side_effect=lambda job, **kwargs: real_compute(job, **kwargs),
            ),
            mock.patch.object(
                pipeline, "get_engine", return_value=engine
            ) as get_engine,
            mock.patch.object(pipeline, "connect_oisuu") as connect,
            mock.patch.object(
                pipeline, "write_replace_weeks", return_value=2
            ) as write,
        ):
            with self.assertRaisesRegex(RuntimeError, "no ok rows"):
                pipeline.main()
            connect.assert_not_called()
            write.assert_not_called()
            jobs.return_value = [replace(job, retro_df=_retro())]
            self.assertEqual(pipeline.main(), 0)
        self.assertEqual(get_engine.call_count, 2)
        connect.assert_not_called()
        write.assert_called_once()
        wide = write.call_args.args[0]
        self.assertEqual(len(wide), 2)
        self.assertTrue(wide["n_incidents"].eq(2).all())
        self.assertTrue(wide["coverage"].eq(0.5).all())
        self.assertEqual(
            set(wide["week_start"]),
            {pd.Timestamp("2026-05-10").date()},
        )
        self.assertTrue(
            wide.loc[wide["filial"].eq(pipeline.FILIAL_ALL), "itt"]
            .notna()
            .all()
        )
        self.assertEqual(
            write.call_args.kwargs,
            {
                "engine": engine,
                "table": settings.table_fin_effect,
                "schema": settings.schema,
                "key_cols": ["stem", "slot", "filial"],
                "week_col": "week_start",
            },
        )

    def test_vitrina_read_projects_columns_and_filters_pilot_start(self):
        settings = types.SimpleNamespace(fin_effect_monitoring_path="")
        conn = mock.Mock()
        frame = pd.DataFrame(columns=["ДатаЗаявления"])
        with (
            mock.patch.object(pipeline, "connect_oisuu", return_value=conn),
            mock.patch.object(
                pipeline.pd, "read_sql", return_value=frame
            ) as read,
        ):
            out = pipeline._load_monitoring_vitrina(
                settings, pilot_start="2026-04-20"
            )
        self.assertIsInstance(out, pd.DataFrame)
        self.assertIn("ДатаЗаявления", out.columns)
        conn.close.assert_called_once()
        sql, con = read.call_args.args
        self.assertIs(con, conn)
        self.assertEqual(read.call_args.kwargs["params"], ["2026-04-20"])
        self.assertNotIn("SELECT *", sql)
        self.assertIn("FROM [OISUU_report].[dbo].[ВитринаСутяжность]", sql)
        self.assertIn("WHERE [ДатаЗаявления] >= ?", sql)
        for column in pipeline._VITRINA_COLUMNS:
            self.assertIn(f"[{column}]", sql)

    def test_week_ends_subset_limits_series(self):
        ends = snapshots.weekly_week_ends(
            pilot_start="2026-04-20", as_of="2026-05-10"
        )
        self.assertEqual(
            [value.date().isoformat() for value in ends],
            ["2026-04-26", "2026-05-03", "2026-05-10"],
        )
        with self.assertLogs(snapshots.__name__, level="INFO") as logs:
            series = snapshots.run_weekly_monitoring_series(
                _monitoring(),
                _retro(),
                pilot_start="2026-04-20",
                as_of="2026-05-10",
                min_rows=1,
                week_ends=["2026-05-10"],
            )
        self.assertEqual(series.weekly["week_end"].tolist(), ["2026-05-10"])
        text = "\n".join(logs.output)
        self.assertEqual(text.count("weekly start"), 1)
        self.assertEqual(text.count("weekly done"), 1)

    def test_locale_money_is_summed_before_collapse_without_normalizing_flags(
        self,
    ):
        for space in (" ", "\u00a0"):
            with self.subTest(space=repr(space)):
                monitoring = _monitoring()
                money_columns = [
                    "СуммаПлатежа",
                    "СуммаКВыплате",
                    "СуммаОсновногоДолгаЗаявлено",
                    "Иные затраты",
                    "ПереплатаЕМР+(безКВ)",
                    "СогласованнаяСуммаКВ",
                    "Cумма выплаты по претензии",
                    "Сумма выплат по ФУ",
                    "Сумма выплаты по суду",
                ]
                for column in money_columns:
                    monitoring[column] = [
                        "0,00",
                        f"1{space}000,00",
                        f"2{space}000,00",
                    ]
                monitoring["Сумма рекомендованная к доплате по модулю"] = [
                    "0,00",
                    f"1{space}000,00",
                    f"2{space}000,00",
                ]
                monitoring["СуммаПСРВИнциденте"] = [
                    "0,00",
                    "3 000,00",
                    "3 000,00",
                ]
                monitoring["Категория"] = "1 000,00"
                monitoring["Выплата по модели"] = ["0", "1", "1"]
                original = monitoring.copy()
                with mock.patch.object(
                    calculation,
                    "collapse_monitoring_to_incident",
                    wraps=calculation.collapse_monitoring_to_incident,
                ) as collapse:
                    prepared, _, _ = calculation._prepare_monitoring_contract(
                        monitoring, t_calc="2026-04-26"
                    )
                before = collapse.call_args.args[0]
                for column in (
                    "НомерИнцидент",
                    "Убыток",
                    "Категория",
                    "РезультатПроверки",
                ):
                    pd.testing.assert_series_equal(
                        before[column], original[column]
                    )
                model = prepared.loc[prepared["_group"].eq("model")].iloc[0]
                for column in money_columns:
                    self.assertEqual(model[column], 3000, column)
                # Рекомендованная сумма не суммируется: берётся из первого
                # вызванного убытка (000002).
                self.assertEqual(
                    model["Сумма рекомендованная к доплате по модулю"],
                    f"1{space}000,00",
                )
                self.assertEqual(
                    model["СуммаПСРВИнциденте"], 3000
                )  # max, not sum
                self.assertEqual(model["_paid_to_date"], 3000)
                # Флаги соглашения схлопываются по max, не суммой.
                self.assertEqual(model["Заключено соглашение"], 1.0)
                self.assertEqual(model["_incident"], "0002")
                self.assertEqual(model["_loss"], "000002; 000003")
                self.assertEqual(model["Категория"], "1 000,00")
                pd.testing.assert_frame_equal(monitoring, original)

    def test_same_number_rule_excludes_and_prioritizes_incidents(self):
        first = _row("100", "099", 0, "2026-04-20")
        same = _row("100", "100", 1, "2026-04-25")
        orphan = _row("200", "201", -100, "2026-04-20")
        prepared, contract, warnings = (
            calculation._prepare_monitoring_contract(
                pd.DataFrame([first, same, orphan]), t_calc="2026-04-26"
            )
        )
        self.assertEqual(prepared["_incident"].tolist(), ["100"])
        self.assertEqual(prepared["_result"].tolist(), [1])
        self.assertEqual(contract["n_incidents_without_same_number_loss"], "1")
        self.assertTrue(
            any("без убытка с тем же номером" in w for w in warnings), warnings
        )

    def test_unsettled_losses_are_excluded_from_monitoring(self):
        settled = _row("100", "100", 1, "2026-04-20")
        unsettled = _row("200", "200", 1, "2026-04-21")
        unsettled["ДатаУрегулирования"] = None
        blank = _row("300", "300", -100, "2026-04-22")
        blank["ДатаУрегулирования"] = ""
        with self.assertLogs(
            "querulus.fin_effect.excel_monitoring", level="INFO"
        ) as logs:
            prepared, contract, warnings = (
                calculation._prepare_monitoring_contract(
                    pd.DataFrame([settled, unsettled, blank]),
                    t_calc="2026-04-26",
                )
            )
        self.assertEqual(prepared["_incident"].tolist(), ["100"])
        self.assertEqual(contract["n_unsettled_losses_excluded"], "2")
        self.assertEqual(contract["settlement_date"], "ДатаУрегулирования")
        self.assertTrue(
            any("неурегулированн" in w for w in warnings), warnings
        )
        self.assertTrue(
            any("rows 3 → 1" in record for record in logs.output),
            logs.output,
        )

    def test_missing_settlement_column_keeps_rows_with_warning(self):
        monitoring = _monitoring().drop(columns=["ДатаУрегулирования"])
        prepared, contract, warnings = (
            calculation._prepare_monitoring_contract(
                monitoring, t_calc="2026-04-26"
            )
        )
        self.assertEqual(len(prepared), 2)
        self.assertEqual(contract["n_unsettled_losses_excluded"], "0")
        self.assertTrue(
            any("ДатаУрегулирования" in w for w in warnings), warnings
        )

    def test_pretension_flag_uses_pretension_amount_not_source_flags(self):
        monitoring = _monitoring()
        monitoring["ЕстьПретензияВИнциденте"] = [1, 0, 0]
        monitoring["Претензия"] = [1, 0, 0]
        monitoring["КолВоПретензий"] = [3, 0, 0]
        monitoring["Обращение к ФУ"] = [1, 1, 1]
        monitoring["Обращение к суду"] = [1, 0, 0]
        monitoring["Cумма выплаты по претензии"] = [0.0, 500.0, 500.0]
        monitoring["Cумма выплат по ФУ"] = [700.0, 0.0, 0.0]
        monitoring["Cумма выплаты по суду"] = [0.0, 0.0, 0.0]
        prepared, _, _ = calculation._prepare_monitoring_contract(
            monitoring, t_calc="2026-04-26"
        )
        control = prepared.loc[prepared["_group"].eq("control")].iloc[0]
        model = prepared.loc[prepared["_group"].eq("model")].iloc[0]
        self.assertFalse(control["_path_pretension"])
        self.assertTrue(model["_path_pretension"])
        self.assertEqual(control["_psr_pretension"], 0.0)
        self.assertEqual(model["_psr_pretension"], 1000.0)
        # ФУ/суд — только по суммам: флаги витрины не создают путь.
        self.assertTrue(control["_path_fu"])
        self.assertFalse(model["_path_fu"])
        self.assertFalse(control["_path_court"])
        self.assertFalse(model["_path_court"])
        # «КолВоПретензий» = 3 при нулевой сумме — счёт по-прежнему нулевой.
        self.assertEqual(control["_n_pretensions"], 0)

    def test_pretension_stage_agreement_does_not_make_incident_agreement(self):
        primary = _row("100", "100", 0, "2026-04-20")
        primary["ФормаВозмещения"] = "Денежная"
        primary["Заключено соглашение"] = 0
        pretension = _row("100", "101", 0, "2026-04-21")
        pretension["УбытокСтатус"] = "Претензионный"
        pretension["ФормаВозмещения"] = "Соглашение"
        pretension["Заключено соглашение"] = 1
        prepared, _, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, pretension]), t_calc="2026-04-26"
        )
        incident = prepared.iloc[0]
        self.assertEqual(incident["_incident"], "100")
        self.assertEqual(incident["ФормаВозмещения"], "Денежная")
        self.assertEqual(incident["Заключено соглашение"], 0.0)
        self.assertFalse(incident["_agreement"])

    def test_same_number_filter_runs_before_base_filters(self):
        # Первичный убыток 500 отсекается фильтром формы возмещения («Отказ»),
        # значит инцидент не участвует, даже если другой убыток проходит.
        broken = {
            **_row("500", "500", 1, "2026-04-20"),
            "ФормаВозмещения": "Отказ",
        }
        # Вторичный убыток того же инцидента базовые фильтры проходит, но
        # первичный (с тем же номером) отсечён — инцидент не участвует.
        broken_extra = {
            **_row("500", "501", 1, "2026-04-21"),
            "УбытокСтатус": "Претензионный",
        }
        healthy = _row("502", "502", -100, "2026-04-20")
        prepared, contract, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([broken, broken_extra, healthy]), t_calc="2026-04-26"
        )
        self.assertEqual(prepared["_incident"].tolist(), ["502"])
        self.assertEqual(contract["n_incidents_without_same_number_loss"], "0")
        self.assertEqual(
            contract["n_incidents_primary_lost_by_structural_filters"], "0"
        )
        self.assertEqual(
            contract["n_incidents_primary_lost_by_form_filter"], "1"
        )

    def test_psr_keeps_amounts_from_losses_cut_by_refund_form(self):
        # Σ ПСР считается до фильтра формы возмещения: выплата по претензии с
        # неразрешённой формой остаётся фактом инцидента.
        primary = _row("700", "700", 1, "2026-04-20")
        pretension = {
            **_row("700", "701", 1, "2026-04-21"),
            "УбытокСтатус": "Претензионный",
            "ФормаВозмещения": "Отказ",
            "Cумма выплаты по претензии": 400.0,
        }
        prepared, contract, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, pretension]), t_calc="2026-04-26"
        )
        self.assertEqual(prepared["_incident"].tolist(), ["700"])
        self.assertEqual(
            contract["n_incidents_primary_lost_by_form_filter"], "0"
        )
        self.assertEqual(float(prepared["_psr_pretension"].sum()), 400.0)
        self.assertEqual(int(prepared["_n_pretensions"].sum()), 1)

    def test_psr_excludes_amounts_from_losses_cut_by_structure(self):
        # Структурные фильтры (филиал, ТипОбъекта, осмотр) стоят до Σ ПСР:
        # убыток, отсечённый ими, в фактический ПСР инцидента не входит.
        primary = _row("710", "710", 1, "2026-04-20")
        by_filial = {
            **_row("710", "711", 1, "2026-04-21"),
            "УбытокСтатус": "Претензионный",
            "Филиал": "Архангельский",
            "Cумма выплаты по претензии": 500.0,
        }
        by_object = {
            **_row("710", "712", 1, "2026-04-22"),
            "УбытокСтатус": "Претензионный",
            "ТипОбъектаАвтотранспорт": 0,
            "Cумма выплаты по претензии": 300.0,
        }
        prepared, _, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, by_filial, by_object]), t_calc="2026-04-26"
        )
        self.assertEqual(prepared["_incident"].tolist(), ["710"])
        self.assertEqual(float(prepared["_psr_pretension"].sum()), 0.0)
        self.assertEqual(int(prepared["_n_pretensions"].sum()), 0)

    def test_extra_costs_without_payment_are_excluded(self):
        bad = {
            **_row("600", "600", 1, "2026-04-20"),
            "Иные затраты": 500.0,
            "СуммаПлатежа": 0.0,
        }
        healthy = _row("601", "601", -100, "2026-04-20")
        prepared, contract, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([bad, healthy]), t_calc="2026-04-26"
        )
        self.assertEqual(prepared["_incident"].tolist(), ["601"])
        self.assertEqual(contract["n_bad_payout_losses_excluded"], "1")

    def test_unpaid_extra_costs_on_pretension_row_are_excluded_too(self):
        # На шаге 1 «Иные затраты» остаются только у статуса «Первичный»,
        # поэтому аномалию ищем по исходным строкам, а не по агрегату.
        primary = _row("610", "610", 1, "2026-04-20")
        claim = {
            **_row("610", "611", 1, "2026-04-22"),
            "УбытокСтатус": "Претензионный",
            "Иные затраты": 5000.0,
            "СуммаПлатежа": 0.0,
            "Cумма выплаты по претензии": 0.0,
        }
        prepared, contract, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, claim]), t_calc="2026-04-26"
        )
        self.assertEqual(contract["n_bad_payout_losses_excluded"], "1")
        self.assertEqual(prepared["_loss_ids"].tolist(), ["610"])

    def test_agreement_on_secondary_primary_status_loss_is_not_counted(self):
        primary = {
            **_row("700", "700", 0, "2026-04-20"),
            "Заключено соглашение": 0,
        }
        secondary = {
            **_row("700", "701", 0, "2026-04-21"),
            "ФормаВозмещения": "Соглашение",
        }
        prepared, _, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, secondary]), t_calc="2026-04-26"
        )
        incident = prepared.iloc[0]
        self.assertFalse(incident["_agreement"])
        self.assertEqual(incident["ФормаВозмещения"], "Денежная")

    def test_psr_kept_for_losses_cut_by_base_filters(self):
        primary = _row("800", "800", 1, "2026-04-20")
        court = {
            **_row("800", "801", 1, "2026-04-25"),
            "УбытокСтатус": "Судебный",
            "ФормаВозмещения": "Судебная ФУ",
            "Сумма выплат по ФУ": 25000.0,
        }
        prepared, _, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame([primary, court]), t_calc="2026-04-26"
        )
        incident = prepared.iloc[0]
        self.assertEqual(incident["_psr_fu"], 25000.0)
        self.assertEqual(incident["_observed_psr"], 25000.0)
        self.assertTrue(incident["_path_fu"])

    def test_pretension_count_aggregated_from_amounts(self):
        claims = [
            {
                **_row("900", "900", -100, "2026-04-20"),
                "Cумма выплаты по претензии": 0.0,
            },
            {
                **_row("900", "901", -100, "2026-04-22"),
                "УбытокСтатус": "Претензионный",
                "Cумма выплаты по претензии": 300.0,
            },
            {
                **_row("900", "902", -100, "2026-04-23"),
                "УбытокСтатус": "Претензионный",
                "Cумма выплаты по претензии": 120.0,
            },
        ]
        prepared, _, _ = calculation._prepare_monitoring_contract(
            pd.DataFrame(claims), t_calc="2026-04-26"
        )
        incident = prepared.iloc[0]
        self.assertEqual(incident["_n_pretensions"], 2)
        self.assertEqual(incident["_psr_pretension"], 420.0)
        self.assertTrue(incident["_path_pretension"])

    def test_file_and_sql_vitrina_paths_are_identical(self):
        base = _row("100", "100", 1, "2026-04-20")
        old = {
            **base,
            "НомерИнцидент": "101",
            "Убыток": "101",
            "ДатаЗаявления": "2026-04-19",
        }
        raw = pd.DataFrame(
            [
                {col: base.get(col, 0) for col in pipeline._VITRINA_COLUMNS},
                {col: old.get(col, 0) for col in pipeline._VITRINA_COLUMNS},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ВитринаСутяжность.csv"
            raw.to_csv(path, index=False, sep=";", encoding="utf-8-sig")
            sql_frame = pipeline._read_vitrina_table(path)
            file_settings = types.SimpleNamespace(
                fin_effect_monitoring_path=str(path)
            )
            sql_settings = types.SimpleNamespace(fin_effect_monitoring_path="")
            file_out = pipeline._load_monitoring_vitrina(
                file_settings, pilot_start="2026-04-20"
            )
            with (
                mock.patch.object(
                    pipeline, "connect_oisuu", return_value=mock.Mock()
                ),
                mock.patch.object(
                    pipeline.pd, "read_sql", return_value=sql_frame
                ),
            ):
                sql_out = pipeline._load_monitoring_vitrina(
                    sql_settings, pilot_start="2026-04-20"
                )
        pd.testing.assert_frame_equal(file_out, sql_out)
        self.assertEqual(len(file_out), 1)
        self.assertIn("СуммаВыплатыПоФУВИнциденте", file_out.columns)
        for flag in (
            "ЕстьОбращениеКФУВИнциденте",
            "ЕстьОбращениеКСудуВИнциденте",
        ):
            self.assertNotIn(flag, file_out.columns)

    def test_vitrina_excludes_outage_window_from_both_arms(self):
        frame = pd.DataFrame(
            [
                _row("0001", "000001", -100, pd.Timestamp("2026-11-24")),
                _row("0002", "000002", 1, pd.Timestamp("2026-11-24")),
                _row("0003", "000003", -100, pd.Timestamp("2026-11-25")),
                _row("0004", "000004", 1, pd.Timestamp("2026-12-10")),
                _row("0005", "000005", 0, pd.Timestamp("2026-12-27 15:00")),
                _row("0006", "000006", 1, pd.Timestamp("2026-12-28")),
                _row("0007", "000007", 1, pd.Timestamp("2026-11-20")),
            ]
        )
        with self.assertLogs("fin_effect", level="INFO") as logs:
            out = pipeline._finalize_monitoring_vitrina(
                frame,
                source="test",
                start="2026-04-20",
                exclude_ranges=(("2026-11-25", "2026-12-27"),),
            )
        self.assertEqual(
            sorted(out["НомерИнцидент"]),
            ["0001", "0002", "0006", "0007"],
        )
        text = "\n".join(logs.output)
        self.assertIn("fin_effect monitoring exclusion || source=test", text)
        self.assertIn("rows 7 → 4", text)
        self.assertIn("2026-11-25..2026-12-27:-3", text)

    def test_empty_exclude_ranges_keep_every_outage_row(self):
        frame = pd.DataFrame(
            [
                _row("0003", "000003", -100, "2026-12-10"),
                _row("0004", "000004", 1, "2026-12-11"),
            ]
        )
        out = pipeline._finalize_monitoring_vitrina(
            frame, source="test", start="2026-04-20", exclude_ranges=()
        )
        self.assertEqual(len(out), 2)

    def test_exclude_ranges_env_overrides_default_and_can_be_disabled(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            config = pipeline._read_run_config()
        self.assertEqual(
            config.exclude_ranges, pipeline.VITRINA_EXCLUDE_RANGES
        )
        self.assertEqual(
            config.exclude_ranges, (("2026-11-25", "2026-12-27"),)
        )
        with mock.patch.dict(
            os.environ,
            {
                pipeline._EXCLUDE_RANGES_ENV: (
                    " 2026-11-25..2026-12-27 , 2027-01-01..2027-01-05 "
                )
            },
            clear=True,
        ):
            self.assertEqual(
                pipeline._read_run_config().exclude_ranges,
                (("2026-11-25", "2026-12-27"), ("2027-01-01", "2027-01-05")),
            )
        with mock.patch.dict(
            os.environ, {pipeline._EXCLUDE_RANGES_ENV: ""}, clear=True
        ):
            self.assertEqual(pipeline._read_run_config().exclude_ranges, ())
        for raw in (
            "2026-11-25",
            "25.11.2026..2026-12-27",
            "2026-12-27..2026-11-25",
        ):
            with (
                mock.patch.dict(
                    os.environ,
                    {pipeline._EXCLUDE_RANGES_ENV: raw},
                    clear=True,
                ),
                self.subTest(raw=raw),
                self.assertRaises(ValueError),
            ):
                pipeline._read_run_config()

    def test_load_jobs_apply_exclude_ranges_to_vitrina(self):
        settings = types.SimpleNamespace(fin_effect_monitoring_path="")
        config = pipeline.FinEffectRunConfig(
            stems=("prod",),
            labels=(),
            pilot_start="2026-04-20",
            as_of=None,
            retro_as_of=calculation.RETRO_AS_OF_DEFAULT,
            exclude_ranges=(("2026-11-25", "2026-12-27"),),
        )
        frame = pd.DataFrame(
            [
                _row("0001", "000001", 1, "2026-11-24"),
                _row("0002", "000002", 1, "2026-12-01"),
            ]
        )
        with (
            mock.patch.object(pipeline, "_load_retro", return_value=_retro()),
            mock.patch.object(
                pipeline, "connect_oisuu", return_value=mock.Mock()
            ),
            mock.patch.object(pipeline.pd, "read_sql", return_value=frame),
        ):
            jobs = pipeline.load_fin_effect_jobs(settings, config=config)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(
            jobs[0].monitoring_df["НомерИнцидент"].tolist(), ["0001"]
        )

    def test_source_and_vendor_calculations_are_byte_identical(self):
        vendor = (
            PROJECT_ROOT
            / "monitoring"
            / "pipeline"
            / "querulus"
            / "fin_effect"
        )
        source = PROJECT_ROOT / "src" / "querulus" / "fin_effect"
        for name in (
            "excel_explore.py",
            "excel_monitoring.py",
            "excel_synthetic.py",
            "monitoring_analytics.py",
            "monitoring_report.py",
            "monitoring_snapshots.py",
        ):
            self.assertEqual(
                (source / name).read_bytes(), (vendor / name).read_bytes()
            )
        self.assertNotIn(
            "_LAZY_EXPORTS",
            (vendor / "__init__.py").read_text(encoding="utf-8"),
        )
        self.assertIn(
            "_LAZY_EXPORTS",
            (source / "__init__.py").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
