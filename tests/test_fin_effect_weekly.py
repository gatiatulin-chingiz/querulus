"""Synthetic weekly parity, incident coverage and failure-path regressions."""

from __future__ import annotations

import importlib.util
import inspect
import sys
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
        rows.append(
            _row(f"c{branch}", f"{branch + 1:06d}", -100, "2026-04-27", filial)
        )
        for batch, date in enumerate(("2026-05-04", "2026-05-11")):
            for result in (0, 1):
                incident = f"m{branch}-{batch}-{result}"
                for loss_index in range(2):
                    loss = (
                        10 + branch * 20 + batch * 4 + result * 2 + loss_index
                    )
                    row = _row(incident, f"{loss:06d}", result, date, filial)
                    if loss_index:
                        row["РезультатПроверки"] = np.nan
                    rows.append(row)
    rows.append(rows[-1].copy())  # duplicate loss must not enter coverage
    excluded = _row("excluded", "000099", 1, "2026-04-20")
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

        result = pipeline.compute_fin_effect_weekly(
            _job(monitoring=monitoring), min_rows=2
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
        public = calculation.estimate_monitoring_effect(
            _monitoring(), _retro(), **kwargs
        )
        priors = calculation.compute_terminal_priors(
            _retro(), pilot_filials=calculation.PILOT_FILIALS
        )
        private = calculation._estimate_monitoring_effect(
            _monitoring(), _retro(), priors=priors, **kwargs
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
            result = pipeline.compute_fin_effect_weekly(_job(), min_rows=1)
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

    def test_failed_weeks_are_absent_from_all_wide_rows(self):
        result = pipeline.compute_fin_effect_weekly(
            _job(monitoring=_parity_monitoring(), as_of="2026-05-20"),
            min_rows=2,
        )
        wide = pipeline.build_wide_frame(result)
        self.assertEqual(
            set(wide["week_start"]),
            {
                pd.Timestamp(value).date()
                for value in ("2026-05-10", "2026-05-17", "2026-05-20")
            },
        )

    def test_all_small_main_never_writes(self):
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
            retro_as_of=None,
        )
        engine = mock.sentinel.engine
        with (
            mock.patch.object(
                pipeline, "load_settings", return_value=settings
            ),
            mock.patch.object(
                pipeline, "_read_run_config", return_value=config
            ),
            mock.patch.object(
                pipeline,
                "load_fin_effect_jobs",
                return_value=[_job(as_of="2026-05-10")],
            ),
            mock.patch.object(
                pipeline, "get_engine", return_value=engine
            ) as get_engine,
            mock.patch.object(
                pipeline, "_existing_fin_weeks", return_value=set()
            ),
            mock.patch.object(pipeline, "write_append_guarded") as write,
            self.assertRaisesRegex(RuntimeError, "no ok rows"),
        ):
            pipeline.main()
        get_engine.assert_called_once_with("unused")
        write.assert_not_called()

    def test_build_wide_rejects_unsuccessful_financial_placeholders(self):
        valid = pipeline.compute_fin_effect_weekly(_job(), min_rows=1)
        for kind in ("empty", "itt", "net", "status", "nullable"):
            with self.subTest(kind=kind):
                weekly = valid.weekly.copy()
                if kind == "empty":
                    weekly = weekly.iloc[:0]
                elif kind == "status":
                    weekly["status"] = "error"
                elif kind == "nullable":
                    weekly["itt"] = pd.Series([pd.NA], dtype="Float64")
                else:
                    weekly[kind] = np.nan
                with self.assertRaisesRegex(
                    RuntimeError, "no ok|unsuccessful|placeholder"
                ):
                    pipeline.build_wide_frame(replace(valid, weekly=weekly))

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
            retro_as_of=None,
        )
        engine = mock.sentinel.engine
        real_compute = pipeline.compute_fin_effect_weekly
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
                "compute_fin_effect_weekly",
                side_effect=lambda job, **kwargs: real_compute(
                    job, min_rows=1, **kwargs
                ),
            ),
            mock.patch.object(
                pipeline, "get_engine", return_value=engine
            ) as get_engine,
            mock.patch.object(
                pipeline, "_existing_fin_weeks", return_value=set()
            ),
            mock.patch.object(pipeline, "connect_oisuu") as connect,
            mock.patch.object(
                pipeline, "write_append_guarded", return_value=6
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
        self.assertEqual(len(wide), 6)
        self.assertTrue(wide["n_incidents"].eq(2).all())
        self.assertTrue(wide["coverage"].eq(0.5).all())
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
                "guard_cols": ["week_start", "stem", "slot", "filial"],
            },
        )

    def test_frozen_weeks_skip_load_and_write(self):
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
            retro_as_of=None,
        )
        existing = {
            ("2026-04-26", "test", "main"),
            ("2026-05-03", "test", "main"),
            ("2026-05-10", "test", "main"),
        }
        with (
            mock.patch.object(
                pipeline, "load_settings", return_value=settings
            ),
            mock.patch.object(
                pipeline, "_read_run_config", return_value=config
            ),
            mock.patch.object(
                pipeline, "get_engine", return_value=mock.sentinel.engine
            ),
            mock.patch.object(
                pipeline, "_existing_fin_weeks", return_value=existing
            ),
            mock.patch.object(pipeline, "load_fin_effect_jobs") as jobs,
            mock.patch.object(pipeline, "write_append_guarded") as write,
        ):
            self.assertEqual(pipeline.main(), 0)
        jobs.assert_not_called()
        write.assert_not_called()

    def test_only_missing_weeks_computed_and_appended(self):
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
            retro_as_of=None,
        )
        existing = {("2026-04-26", "test", "main")}
        engine = mock.sentinel.engine
        real_compute = pipeline.compute_fin_effect_weekly
        computed_weeks = []

        def compute(job, **kwargs):
            computed_weeks.append(kwargs.get("week_ends"))
            return real_compute(job, min_rows=1, **kwargs)

        with (
            mock.patch.object(
                pipeline, "load_settings", return_value=settings
            ),
            mock.patch.object(
                pipeline, "_read_run_config", return_value=config
            ),
            mock.patch.object(pipeline, "get_engine", return_value=engine),
            mock.patch.object(
                pipeline, "_existing_fin_weeks", return_value=existing
            ),
            mock.patch.object(
                pipeline,
                "load_fin_effect_jobs",
                return_value=[_job(as_of="2026-05-10")],
            ),
            mock.patch.object(
                pipeline, "compute_fin_effect_weekly", side_effect=compute
            ),
            mock.patch.object(
                pipeline, "write_append_guarded", return_value=4
            ) as write,
        ):
            self.assertEqual(pipeline.main(), 0)
        self.assertEqual(
            computed_weeks,
            [
                [
                    pd.Timestamp("2026-05-03"),
                    pd.Timestamp("2026-05-10"),
                ]
            ],
        )
        wide = write.call_args.args[0]
        self.assertEqual(
            set(wide["week_start"]),
            {
                pd.Timestamp("2026-05-03").date(),
                pd.Timestamp("2026-05-10").date(),
            },
        )
        self.assertEqual(
            write.call_args.kwargs["guard_cols"],
            ["week_start", "stem", "slot", "filial"],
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
                # Флаги схлопываются по max, не суммой.
                self.assertEqual(model["Выплата по модели"], 1.0)
                self.assertEqual(model["Заключено соглашение"], 1.0)
                self.assertEqual(model["_incident"], "0002")
                self.assertEqual(model["_loss"], "000002; 000003")
                self.assertEqual(model["Категория"], "1 000,00")
                pd.testing.assert_frame_equal(monitoring, original)

    def test_source_and_vendor_calculations_are_byte_identical(self):
        vendor = (
            PROJECT_ROOT
            / "monitoring"
            / "pipeline"
            / "querulus"
            / "fin_effect"
        )
        source = PROJECT_ROOT / "src" / "querulus" / "fin_effect"
        for name in ("excel_monitoring.py", "monitoring_snapshots.py"):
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
