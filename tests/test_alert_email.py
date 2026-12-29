"""Regression tests for the drift digest; SMTP and SQL are mocked only."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from email import policy
from email.parser import Parser
from pathlib import Path
from unittest import mock

import pandas as pd

MONITORING_ROOT = Path(__file__).resolve().parents[1] / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))

from pipeline import alert_email  # noqa: E402 — monitoring path bootstrap
from pipeline import settings as pipeline_settings  # noqa: E402


class AlertEmailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = alert_email._EmailEnvConfig(
            email_smtp_server="smtp.example.invalid",
            email_port=2525,
            email_sender="sender@example.invalid",
            email_login="test-login",
            email_pass="test-password",
            email_receivers=[
                "first@example.invalid",
                "second@example.invalid",
            ],
            results_path=self.tmp.name,
        )
        self.mail = alert_email.QuerulusDriftAlertMail(self.config)
        self.html_path = Path(self.tmp.name) / "email.html"
        smtp_patch = mock.patch.object(alert_email.smtplib, "SMTP")
        self.smtp = smtp_patch.start()
        self.addCleanup(smtp_patch.stop)
        engine_patch = mock.patch.object(
            alert_email,
            "get_engine",
            side_effect=AssertionError("Real database access is disabled"),
        )
        self.engine = engine_patch.start()
        self.addCleanup(engine_patch.stop)

    def _dry_html(self, drift):
        self.mail.send_report(drift, psi_threshold=0.2, dry_run=True)
        return self.html_path.read_text(encoding="utf-8")

    def test_empty_drift_reports_missing_metrics(self):
        for drift in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"col": ["feature"]}),
        ):
            with self.subTest(drift=drift):
                html = self._dry_html(drift)
                self.assertIn("метрики датадрифта отсутствуют", html)
                self.assertNotIn("признаков с PSI выше порога нет", html)
                self.assertNotIn("<table", html)
        self.smtp.assert_not_called()

    def test_no_threshold_exceedances_has_distinct_message(self):
        html = self._dry_html(pd.DataFrame({"PSI": [0.1, 0.2]}))
        self.assertIn("признаков с PSI выше порога нет", html)
        self.assertNotIn("метрики датадрифта отсутствуют", html)
        self.assertNotIn("<table", html)
        self.smtp.assert_not_called()

    def test_prepare_preserves_threshold_sorting_columns_and_labels(self):
        drift = pd.DataFrame(
            {
                "model_name": ["querulus"] * 5,
                "stem": ["ansamble_v1"] * 5,
                "date": ["2026-06-01"] * 5,
                "track": ["cf"] * 5,
                "col": ["low", "boundary", "medium", "high", "invalid"],
                "PSI": ["0.1", "0.2", "0.3", "0.9", "invalid"],
                "KL": [0.01] * 5,
                "NaN_train": [0.02] * 5,
                "NaN_test": [0.03] * 5,
                "mode_train": ["a"] * 5,
                "mode_test": ["b"] * 5,
                "mean_train": [1.0] * 5,
                "mean_test": [2.0] * 5,
                "dif_train": ["['a', 'b']"] * 5,
                "dif_test": ["['zz']"] * 5,
                "ignored": ["extra"] * 5,
            }
        )
        drift = drift[drift.columns[::-1]]
        original = drift.copy(deep=True)
        table = self.mail._prepare_drift_df(drift, psi_threshold=0.2)
        self.assertEqual(table["col"].tolist(), ["high", "medium"])
        self.assertEqual(table["PSI"].tolist(), [0.9, 0.3])
        self.assertEqual(
            table.columns.tolist(),
            [
                "model_name",
                "stem",
                "date",
                "track",
                "col",
                "PSI",
                "KL",
                "NaN_dataset",
                "NaN_prod",
                "mode_dataset",
                "mode_prod",
                "mean_dataset",
                "mean_prod",
                "diff_dataset",
                "diff_prod",
            ],
        )
        self.assertEqual(table["mode_dataset"].tolist(), ["a", "a"])
        self.assertEqual(table["mode_prod"].tolist(), ["b", "b"])
        self.assertEqual(table["diff_dataset"].tolist(), ["['a', 'b']"] * 2)
        self.assertEqual(table["diff_prod"].tolist(), ["['zz']"] * 2)
        pd.testing.assert_frame_equal(drift, original)

    def test_prepare_handles_missing_and_non_numeric_psi(self):
        for drift in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"col": ["feature"]}),
            pd.DataFrame({"PSI": [None, "invalid", 0.2]}),
        ):
            with self.subTest(drift=drift):
                table = self.mail._prepare_drift_df(drift, psi_threshold=0.2)
                self.assertTrue(table.empty)

    def test_dry_run_writes_utf8_and_escapes_date_and_table_text(self):
        run_date = "<script>alert(\"date\")</script> & 'run'"
        cell_text = "<b>фича & текст</b>"
        html = self._dry_html(
            pd.DataFrame(
                {"date": [run_date], "col": [cell_text], "PSI": [0.5]}
            )
        )
        self.assertIn("Еженедельный отчёт", html)
        self.assertIn('meta charset="utf-8"', html)
        self.assertIn(
            "&lt;script&gt;alert(&quot;date&quot;)&lt;/script&gt;", html
        )
        self.assertIn("&amp; &#x27;run&#x27;", html)
        self.assertIn("&lt;b&gt;фича &amp; текст&lt;/b&gt;", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn(cell_text, html)
        self.assertIn("PSI &gt; 0.2", html)
        self.assertIn("<table", html)
        self.assertTrue(html.endswith("</body></html>"))
        self.assertIn(
            "Еженедельный отчёт".encode(), self.html_path.read_bytes()
        )
        self.smtp.assert_not_called()
        self.engine.assert_not_called()

    def test_repeated_dry_runs_do_not_accumulate_body(self):
        drift = pd.DataFrame({"col": ["previous-feature"], "PSI": [0.5]})
        first = self._dry_html(drift)
        self.assertEqual(self._dry_html(drift), first)
        html = self._dry_html(pd.DataFrame())
        self.assertNotIn("previous-feature", html)
        self.assertEqual(html.count("Еженедельный отчёт"), 1)
        self.assertEqual(html.count("С уважением"), 1)
        self.assertEqual(html.count("<html>"), 1)
        self.smtp.assert_not_called()

    def test_smtp_is_mocked_and_each_send_has_fresh_mime_body(self):
        drift = pd.DataFrame({"col": ["фича"], "PSI": [0.5]})
        expected_html = self._dry_html(drift)
        server = self.smtp.return_value.__enter__.return_value
        with mock.patch.object(
            alert_email.ssl,
            "_create_unverified_context",
            return_value=mock.sentinel.tls_context,
        ) as tls_context:
            for _ in range(2):
                self.mail.send_report(drift, psi_threshold=0.2)
        self.assertEqual(tls_context.call_count, 2)
        self.assertEqual(
            self.smtp.call_args_list,
            [mock.call(host=self.config.email_smtp_server, port=2525)] * 2,
        )
        self.assertEqual(
            server.starttls.call_args_list,
            [mock.call(context=mock.sentinel.tls_context)] * 2,
        )
        self.assertEqual(
            server.login.call_args_list,
            [mock.call("test-login", "test-password")] * 2,
        )
        self.assertEqual(server.sendmail.call_count, 2)
        for call in server.sendmail.call_args_list:
            sender, receivers, raw = call.args
            self.assertEqual(sender, self.config.email_sender)
            self.assertEqual(receivers, self.config.email_receivers)
            msg = Parser(policy=policy.default).parsestr(raw)
            self.assertEqual(msg["Subject"], "Querulus Monitoring (weekly)")
            self.assertEqual(msg["From"], self.config.email_sender)
            self.assertEqual(
                dict(msg.raw_items())["To"],
                "; ".join(self.config.email_receivers),
            )
            for header in ("Subject", "From", "To"):
                self.assertEqual(len(msg.get_all(header)), 1)
            parts = list(msg.iter_parts())
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[0].get_content_type(), "text/html")
            self.assertEqual(parts[0].get_content_charset(), "utf-8")
            html = parts[0].get_payload(decode=True).decode("utf-8")
            self.assertEqual(html, expected_html)
            self.assertEqual(html.count("С уважением"), 1)
            attachment = parts[1]
            self.assertEqual(
                attachment.get_content_type(),
                "application/vnd.openxmlformats-officedocument"
                ".spreadsheetml.sheet",
            )
            self.assertEqual(
                attachment.get_filename(),
                f"Querulus_DataDrift_{pd.Timestamp.today():%Y-%m-%d}.xlsx",
            )
            self.assertEqual(
                attachment["Content-Disposition"].split(";")[0].strip(),
                "attachment",
            )
            self.assertTrue(
                attachment.get_payload(decode=True).startswith(b"PK")
            )
        self.assertEqual(self._dry_html(drift), expected_html)
        self.engine.assert_not_called()

    def test_dry_run_attaches_xlsx_with_the_mail_table(self):
        drift = pd.DataFrame(
            {
                "model_name": ["clf"] * 3,
                "stem": ["stem_v1"] * 3,
                "date": ["2026-12-21"] * 3,
                "track": ["input"] * 3,
                "col": ["REGION", "AMOUNT_REPAIR", "BELOW"],
                "PSI": [0.9, 0.4, 0.1],
                "KL": [0.3, 0.1, 0.0],
                "NaN_train": [0.0, 0.02, 0.0],
                "NaN_test": [0.02, 0.05, 0.0],
                "mode_train": ["a", "70000", "z"],
                "mode_test": ["b", "120000", "z"],
                "mean_train": [1.0, 81000.0, 3.0],
                "mean_test": [2.0, 96000.0, 3.0],
                "dif_train": ["['a', 'b']", "[]", "[]"],
                "dif_test": ["['zz']", "['9000']", "[]"],
            }
        )
        expected = self.mail._prepare_drift_df(drift, psi_threshold=0.2)
        self.assertEqual(len(expected), 2)
        path = Path(self.tmp.name) / "Querulus_DataDrift_2026-12-21.xlsx"
        html = self._dry_html(drift)
        self.assertTrue(path.exists())
        self.assertIn("Те же строки во вложении", html)
        self.assertIn(path.name, html)
        attached = pd.read_excel(path, sheet_name="DataDrift")
        pd.testing.assert_frame_equal(
            attached.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )
        self.smtp.assert_not_called()

    def test_no_xlsx_when_drift_table_is_empty(self):
        for drift in (
            pd.DataFrame(),
            pd.DataFrame({"date": ["2026-12-21"], "PSI": [0.1]}),
        ):
            with self.subTest(drift=len(drift)):
                html = self._dry_html(drift)
                self.assertNotIn("во вложении", html)
                self.assertEqual(list(Path(self.tmp.name).glob("*.xlsx")), [])

    def test_xlsx_name_uses_run_date_and_survives_unparsable_date(self):
        stamp = alert_email.QuerulusDriftAlertMail._date_stamp

        self.assertEqual(stamp("2026-12-21 00:00:00"), "2026-12-21")
        self.assertEqual(stamp(""), f"{pd.Timestamp.today():%Y-%m-%d}")
        self.assertRegex(
            stamp("<script>alert(1)</script>"), r"^\d{4}-\d{2}-\d{2}$"
        )

    def test_main_loads_settings_once_before_reading_dry_run(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            email_receivers=("recipient@example.invalid",),
            psi_threshold=0.2,
            alert_stems=("main-stem",),
            alert_model_names=(),
            alert_tracks=("input",),
        )

        def load_from_dotenv():
            os.environ["ALERT_DRY_RUN"] = "yes"
            os.environ["ALERT_RESULTS_DIR"] = self.tmp.name
            return settings

        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(
                alert_email, "load_settings", side_effect=load_from_dotenv
            ) as load,
            mock.patch.object(
                alert_email, "_fetch_latest_drift", return_value=pd.DataFrame()
            ) as fetch,
            mock.patch.object(
                alert_email,
                "_fetch_latest_fin",
                return_value=pd.DataFrame(),
            ) as fetch_fin,
            mock.patch.object(
                alert_email,
                "_load_email_config",
                wraps=alert_email._load_email_config,
            ) as config,
            mock.patch.object(
                alert_email,
                "QuerulusDriftAlertMail",
                wraps=alert_email.QuerulusDriftAlertMail,
            ) as mail_cls,
        ):
            self.assertEqual(alert_email.main(), 0)
        load.assert_called_once_with()
        fetch.assert_called_once_with(settings)
        fetch_fin.assert_called_once_with(settings)
        config.assert_called_once_with(settings)
        scope_kwargs = {
            key: value
            for key, value in mail_cls.call_args.kwargs.items()
            if key != "config"
        }
        self.assertEqual(
            scope_kwargs,
            {
                "alert_stems": ("main-stem",),
                "alert_model_names": (),
                "alert_tracks": ("input",),
            },
        )
        self.assertIn(
            "метрики датадрифта отсутствуют",
            self.html_path.read_text(encoding="utf-8"),
        )
        self.smtp.assert_not_called()
        self.engine.assert_not_called()

    def test_main_survives_fin_fetch_failure(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            email_receivers=("recipient@example.invalid",),
            psi_threshold=0.2,
            alert_stems=(),
            alert_model_names=(),
            alert_tracks=(),
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "ALERT_DRY_RUN": "1",
                    "ALERT_RESULTS_DIR": self.tmp.name,
                },
                clear=True,
            ),
            mock.patch.object(
                alert_email, "load_settings", return_value=settings
            ),
            mock.patch.object(
                alert_email, "_fetch_latest_drift", return_value=pd.DataFrame()
            ),
            mock.patch.object(
                alert_email,
                "_fetch_latest_fin",
                side_effect=RuntimeError("no fin table"),
            ),
        ):
            self.assertEqual(alert_email.main(), 0)
        html = self.html_path.read_text(encoding="utf-8")
        self.assertIn("метрики датадрифта отсутствуют", html)
        self.assertIn("Финэффект отсутствует", html)
        self.smtp.assert_not_called()
        self.engine.assert_not_called()

    def test_fetch_uses_supplied_settings_and_mocked_sql(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            grafana_sqlalchemy_url="mocked-db-url",
            schema="agrafana",
            table_drift="Querulus_DataDrift",
        )
        drift = pd.DataFrame({"date": ["2026-06-01"], "PSI": [0.5]})
        engine = mock.MagicMock()
        conn = engine.connect.return_value.__enter__.return_value
        self.engine.side_effect = None
        self.engine.return_value = engine
        with (
            mock.patch.object(
                alert_email,
                "load_settings",
                side_effect=AssertionError("Settings must not be reloaded"),
            ) as load,
            mock.patch.object(
                alert_email.pd, "read_sql", return_value=drift
            ) as read,
        ):
            result = alert_email._fetch_latest_drift(settings)
        self.assertIs(result, drift)
        load.assert_not_called()
        self.engine.assert_called_once_with("mocked-db-url")
        engine.connect.assert_called_once_with()
        read.assert_called_once()
        sql, actual_conn = read.call_args.args
        self.assertIs(actual_conn, conn)
        self.assertEqual(str(sql).count("[agrafana].[Querulus_DataDrift]"), 2)
        self.assertIn("SELECT MAX([date])", str(sql))

    def _scoped_mail(self, **scope):
        return alert_email.QuerulusDriftAlertMail(self.config, **scope)

    def test_restrict_scope_uses_intersection_of_active_lists(self):
        drift = pd.DataFrame(
            {
                "stem": ["a", "a", "b", "b"],
                "model_name": ["m1", "m2", "m1", "m2"],
                "track": ["input", "output", "input", "output"],
                "PSI": [0.1, 0.2, 0.3, 0.4],
            }
        )
        mail = self._scoped_mail(
            alert_stems=("a",),
            alert_model_names=("m2",),
            alert_tracks=("input",),
        )
        self.assertTrue(mail._restrict_scope(drift).empty)
        mail = self._scoped_mail(alert_stems=("a",), alert_tracks=("input",))
        scoped = mail._restrict_scope(drift)
        self.assertEqual(scoped["model_name"].tolist(), ["m1"])
        self.assertEqual(scoped["PSI"].tolist(), [0.1])
        self.assertEqual(len(drift), 4)

    def test_restrict_scope_without_scope_or_column_drops_alerts(self):
        drift = pd.DataFrame({"col": ["feature"], "PSI": [0.5]})
        mail = self._scoped_mail()
        self.assertIs(mail._restrict_scope(drift), drift)
        mail = self._scoped_mail(alert_tracks=("input",))
        self.assertTrue(mail._restrict_scope(drift).empty)
        self.smtp.assert_not_called()

    def test_send_report_scope_override_message_and_fin_block(self):
        drift = pd.DataFrame(
            {
                "stem": ["other"],
                "track": ["input"],
                "col": ["feature"],
                "PSI": [0.9],
            }
        )
        fin = pd.DataFrame(
            {
                "week_start": ["2026-06-01", "2026-06-01"],
                "stem": ["s", "s"],
                "slot": ["main", "main"],
                "model_label": ["M", "M"],
                "filial": ["(все)", "Ярославский"],
                "n_incidents": [100, 10],
                "n_model": [40, 4],
                "coverage": [0.4, 0.4],
                "itt": [1.234, 1.234],
                "net": [1.25, 1.25],
                "agreement_share_lift_pp": [0.68, 0.68],
            }
        )
        mail = self._scoped_mail(alert_stems=("allowed",))
        mail.send_report(drift, fin_df=fin, psi_threshold=0.2, dry_run=True)
        html = self.html_path.read_text(encoding="utf-8")
        self.assertIn("По заданному scope (stem=allowed)", html)
        self.assertIn("строк для алерта нет", html)
        self.assertIn("В последнем прогоне: stem=other.", html)
        self.assertNotIn("feature", html)
        self.assertIn("Финэффект, последняя неделя", html)
        self.assertLess(
            html.index("gap = model − control"),
            html.index("Произведён расчёт датадрифта"),
        )
        self.assertIn("0.68", html)
        self.assertIn("2026-06-01", html)
        self.assertNotIn("Ярославский", html)

    def test_prepare_fin_effect_keeps_latest_week_aggregate_and_gap_sign(self):
        fin = pd.DataFrame(
            {
                "week_start": ["2026-05-25", "2026-06-01", "2026-06-01"],
                "stem": ["s"] * 3,
                "slot": ["main"] * 3,
                "model_label": ["M"] * 3,
                "filial": ["(все)", "Ярославский", "(все)"],
                "n_incidents": ["100", 20, 80],
                "n_model": [40, 5, 35],
                "coverage": [0.4, 0.25, 0.4375],
                "itt": [1.234, 2.0, 1.0],
                "net": [1.25, 2.5, 1.0],
                "agreement_share_lift_pp": [9.99, 7.77, 0.684],
                "pretension_share_lift_pp": [9.99, 5.55, -2.014],
                "fu_share_lift_pp": [9.99, 1.11, 0.24],
                "court_share_lift_pp": [9.99, 0.55, 0.0],
                "ignored": ["x"] * 3,
            }
        )
        original = fin.copy(deep=True)
        table = self.mail._prepare_fin_effect_df(fin)
        self.assertEqual(
            table["week_start"].tolist(),
            [pd.Timestamp("2026-06-01").date()],
        )
        self.assertNotIn("filial", table.columns)
        self.assertEqual(table["agreement_gap_pp"].tolist(), [0.68])
        self.assertEqual(table["pretension_gap_pp"].tolist(), [-2.01])
        self.assertEqual(table["fu_gap_pp"].tolist(), [0.24])
        self.assertEqual(table["court_gap_pp"].tolist(), [0.0])
        self.assertEqual(table["coverage"].tolist(), [0.44])
        self.assertEqual(table["itt"].tolist(), [1.0])
        self.assertEqual(table["n_incidents"].tolist(), [80])
        self.assertEqual(table.columns.tolist(), alert_email._FIN_TABLE_COLS)
        pd.testing.assert_frame_equal(fin, original)

    def test_fin_effect_latest_network_main_is_not_averaged(self):
        fin = pd.DataFrame(
            [
                ("2026-06-01", "a", "main", "(все)", 100, 0.68),
                ("2026-06-01", "b", "main", "(все)", 250, -1.24),
                ("2026-06-08", "a", "shadow", "(все)", 999, 9.99),
                ("2026-06-08", "a", "main", "Ярославский", 555, 5.55),
            ],
            columns=[
                "week_start",
                "stem",
                "slot",
                "filial",
                "itt",
                "agreement_share_lift_pp",
            ],
        )
        table = self.mail._prepare_fin_effect_df(fin)
        self.assertEqual(table["stem"].tolist(), ["a", "b"])
        self.assertEqual(table["slot"].tolist(), ["main", "main"])
        self.assertEqual(table["itt"].tolist(), [100, 250])
        self.assertEqual(table["agreement_gap_pp"].tolist(), [0.68, -1.24])

    def test_prepare_fin_effect_handles_empty_and_missing_columns(self):
        for fin in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"week_start": ["2026-06-01"]}),
            pd.DataFrame(
                {
                    "week_start": ["2026-06-01"],
                    "slot": ["main"],
                    "filial": ["Ярославский"],
                }
            ),
            pd.DataFrame(
                {
                    "week_start": ["invalid"],
                    "slot": ["main"],
                    "filial": ["(все)"],
                }
            ),
        ):
            with self.subTest(fin=fin):
                self.assertTrue(self.mail._prepare_fin_effect_df(fin).empty)
        table = self.mail._prepare_fin_effect_df(
            pd.DataFrame(
                {
                    "week_start": ["2026-06-01"],
                    "slot": ["main"],
                    "filial": ["(все)"],
                }
            )
        )
        self.assertEqual(len(table), 1)
        self.assertTrue(table["agreement_gap_pp"].isna().all())
        self.assertNotIn("filial", table.columns)

    def test_fetch_latest_fin_uses_supplied_settings_and_mocked_sql(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            grafana_sqlalchemy_url="mocked-db-url",
            schema="agrafana",
            table_fin_effect="Querulus_FinEffect",
        )
        fin = pd.DataFrame({"week_start": ["2026-06-01"]})
        engine = mock.MagicMock()
        conn = engine.connect.return_value.__enter__.return_value
        self.engine.side_effect = None
        self.engine.return_value = engine
        with (
            mock.patch.object(
                alert_email,
                "load_settings",
                side_effect=AssertionError("Settings must not be reloaded"),
            ),
            mock.patch.object(
                alert_email.pd, "read_sql", return_value=fin
            ) as read,
        ):
            result = alert_email._fetch_latest_fin(settings)
        self.assertIs(result, fin)
        self.engine.assert_called_once_with("mocked-db-url")
        read.assert_called_once()
        sql, actual_conn = read.call_args.args
        self.assertIs(actual_conn, conn)
        self.assertIn("FROM [agrafana].[Querulus_FinEffect]", str(sql))
        self.assertIn("[slot] = N'main' AND [filial] = N'(все)'", str(sql))
        self.assertIn("SELECT MAX([week_start]) FROM main_network", str(sql))

    def test_single_string_scope_default_becomes_tuple(self):
        self.assertEqual(
            pipeline_settings._as_tuple("model_output"), ("model_output",)
        )
        self.assertEqual(pipeline_settings._as_tuple(("a", "b")), ("a", "b"))
        self.assertEqual(pipeline_settings._as_tuple(()), ())

    def test_config_keeps_credential_validation_and_smtp_defaults(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            email_receivers=("recipient@example.invalid",),
        )
        with (
            mock.patch.dict(
                os.environ, {"ALERT_RESULTS_DIR": self.tmp.name}, clear=True
            ),
            mock.patch.object(
                alert_email,
                "load_settings",
                side_effect=AssertionError("Settings must not be reloaded"),
            ) as load,
        ):
            with self.assertRaisesRegex(
                ValueError, "Set EMAIL_LOGIN and EMAIL_PASSWORD"
            ):
                alert_email._load_email_config(settings)
            os.environ["ALERT_DRY_RUN"] = "1"
            config = alert_email._load_email_config(settings)
            self.assertEqual(config.email_smtp_server, "internalsmtp.vsk.ru")
            self.assertEqual(config.email_port, 2525)
            self.assertEqual(
                config.email_sender, "artificial.intelligence@vsk.ru"
            )
            self.assertEqual(
                config.email_receivers, ["recipient@example.invalid"]
            )
            self.assertEqual(config.results_path, self.tmp.name)
            settings.email_receivers = ()
            with self.assertRaisesRegex(ValueError, "email_receivers empty"):
                alert_email._load_email_config(settings)
        load.assert_not_called()

    @staticmethod
    def _stream_rows():
        """Сетка slot='stream': неделя живая, последняя — без control."""
        return pd.DataFrame(
            {
                "slot": ["stream"] * 6,
                "week_start": ["2026-12-14"] * 3 + ["2026-12-21"] * 3,
                "filial": ["(все)", "Владимирский", "Омский"] * 2,
                "n_incidents": [10, 6, 4, 8, 8, 0],
                "n_model": [4, 3, 1, 8, 8, 0],
                "n_control": [6, 3, 3, 0, 0, 0],
            }
        )

    def _dry_html_with_stream(self, stream):
        self.mail.send_report(
            pd.DataFrame(),
            stream_df=stream,
            psi_threshold=0.2,
            dry_run=True,
        )
        return self.html_path.read_text(encoding="utf-8")

    def test_prepare_stream_weeks_desc_and_filials_weakest_first(self):
        weeks_table, grouped = self.mail._prepare_stream_dfs(
            self._stream_rows(), weeks=8
        )

        self.assertEqual(
            [str(value) for value in weeks_table["неделя"]],
            ["2026-12-21", "2026-12-14"],
        )
        self.assertEqual(
            weeks_table["статус"].tolist(),
            [alert_email._STREAM_DEAD, ""],
        )
        self.assertEqual(weeks_table["доля control, %"].tolist(), [0.0, 60.0])
        self.assertEqual(
            grouped["филиал"].tolist(), ["Владимирский", "Омский"]
        )
        self.assertEqual(grouped["доля control, %"].tolist(), [21.4, 75.0])
        self.assertEqual(grouped["недель не делился"].tolist(), [1, 0])
        self.assertEqual(grouped["инцидентов"].tolist(), [14, 4])

    def test_prepare_stream_drops_other_slots_and_old_weeks(self):
        rows = self._stream_rows()
        rows.loc[0, "slot"] = "main"

        weeks_table, grouped = self.mail._prepare_stream_dfs(rows, weeks=1)

        self.assertEqual(len(weeks_table), 1)  # только 2026-12-21
        # Филиал без деления (доля NaN) идёт выше слабых с нулевой долей.
        self.assertEqual(
            grouped["филиал"].tolist(), ["Омский", "Владимирский"]
        )
        self.assertEqual(grouped["инцидентов"].tolist(), [0, 8])
        self.assertTrue(pd.isna(grouped["доля control, %"].iloc[0]))
        for broken in (
            None,
            pd.DataFrame(),
            pd.DataFrame({"week_start": ["2026-12-21"]}),
            pd.DataFrame(
                {
                    "slot": ["stream"],
                    "week_start": ["не дата"],
                    "filial": ["(все)"],
                    "n_model": [1],
                    "n_control": [0],
                }
            ),
            pd.DataFrame(
                {
                    "slot": ["main"],
                    "week_start": ["2026-12-21"],
                    "filial": ["(все)"],
                    "n_model": [1],
                    "n_control": [0],
                }
            ),
        ):
            with self.subTest(rows=broken):
                weeks_table, grouped = self.mail._prepare_stream_dfs(
                    broken, weeks=4
                )
                self.assertTrue(weeks_table.empty)
                self.assertTrue(grouped.empty)

    def test_stream_block_warns_when_control_arm_is_empty(self):
        html = self._dry_html_with_stream(self._stream_rows())

        self.assertIn("Ручеёк — деление потока", html)
        self.assertIn("в control не ушёл ни один инцидент", html)
        self.assertIn("2026-12-21", html)
        self.assertIn("до исключения аварийных окон", html)

    def test_stream_block_reports_healthy_week(self):
        rows = self._stream_rows()
        rows.loc[[3, 4], "n_model"] = 5
        rows.loc[[3, 4], "n_control"] = 3
        rows.loc[5, "n_model"] = 0
        rows.loc[5, "n_control"] = 2
        rows.loc[5, "n_incidents"] = 2

        html = self._dry_html_with_stream(rows)

        self.assertIn("За неделю 2026-12-21 в control ушло", html)
        self.assertNotIn("в control не ушёл ни один инцидент", html)

    def test_stream_block_without_rows_explains_the_gap(self):
        html = self._dry_html_with_stream(pd.DataFrame())

        self.assertIn("Данных о делении потока нет", html)
        self.assertIn("Ручеёк — деление потока", html)

    def test_stream_weeks_env_default_bounds_and_rejects_junk(self):
        with mock.patch.dict(os.environ, clear=True):
            self.assertEqual(
                alert_email._stream_weeks_from_env(),
                alert_email._STREAM_WEEKS_DEFAULT,
            )
        for env, expected in (
            ({"STREAM_ALERT_WEEKS": "3"}, 3),
            ({"STREAM_ALERT_WEEKS": " 5 "}, 5),
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertEqual(
                    alert_email._stream_weeks_from_env(), expected
                )
        for env in (
            {"STREAM_ALERT_WEEKS": "abc"},
            {"STREAM_ALERT_WEEKS": "0"},
            {"STREAM_ALERT_WEEKS": "-4"},
        ):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                self.assertRaises(
                    ValueError, alert_email._stream_weeks_from_env
                )

    def test_fetch_stream_split_filters_slot_and_windows_weeks(self):
        settings = mock.Mock(
            spec=alert_email.Settings,
            grafana_sqlalchemy_url="mocked-db-url",
            schema="agrafana",
            table_fin_effect="Querulus_FinEffect",
        )
        rows = self._stream_rows()
        engine = mock.MagicMock()
        conn = engine.connect.return_value.__enter__.return_value
        self.engine.side_effect = None
        self.engine.return_value = engine
        with mock.patch.object(
            alert_email.pd, "read_sql", return_value=rows
        ) as read:
            result = alert_email._fetch_stream_split(settings, weeks=8)

        self.assertIs(result, rows)
        self.engine.assert_called_once_with("mocked-db-url")
        sql, actual_conn = read.call_args.args
        self.assertIs(actual_conn, conn)
        self.assertIn("FROM [agrafana].[Querulus_FinEffect]", str(sql))
        self.assertIn("[slot] = N'stream'", str(sql))
        self.assertIn("DATEADD(WEEK, :weeks_back, latest.max_week)", str(sql))
        self.assertEqual(read.call_args.kwargs["params"], {"weeks_back": -7})

    def test_main_survives_stream_config_and_fetch_failure(self):
        for env, expect_fetch in (
            ({"STREAM_ALERT_WEEKS": "abc"}, False),
            ({}, True),
        ):
            with self.subTest(env=env):
                self._assert_stream_fetch_degrades(env, expect_fetch)

    def _assert_stream_fetch_degrades(self, env, expect_fetch):
        settings = mock.Mock(
            spec=alert_email.Settings,
            email_receivers=("recipient@example.invalid",),
            psi_threshold=0.2,
            alert_stems=(),
            alert_model_names=(),
            alert_tracks=(),
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "ALERT_DRY_RUN": "1",
                    "ALERT_RESULTS_DIR": self.tmp.name,
                    **env,
                },
                clear=True,
            ),
            mock.patch.object(
                alert_email, "load_settings", return_value=settings
            ),
            mock.patch.object(
                alert_email,
                "_fetch_latest_drift",
                return_value=pd.DataFrame(),
            ),
            mock.patch.object(
                alert_email,
                "_fetch_latest_fin",
                return_value=pd.DataFrame(),
            ),
            mock.patch.object(
                alert_email,
                "_fetch_stream_split",
                side_effect=RuntimeError("no stream rows"),
            ) as fetch,
        ):
            self.assertEqual(alert_email.main(), 0)
        html = self.html_path.read_text(encoding="utf-8")
        self.assertIn("Данных о делении потока нет", html)
        self.assertIn("метрики датадрифта отсутствуют", html)
        if expect_fetch:
            self.assertEqual(
                fetch.call_args.kwargs["weeks"],
                alert_email._STREAM_WEEKS_DEFAULT,
            )
        else:
            fetch.assert_not_called()
        self.engine.assert_not_called()


if __name__ == "__main__":
    unittest.main()
