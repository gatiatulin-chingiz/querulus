"""Weekly email alert from Querulus_DataDrift and Querulus_FinEffect.

Reads already-written metrics (no recalculation). Дайджест: живой ли ручеёк
(недельное деление потока на control −100 и model 0/1 по филиалам), последний
``date`` дрифта (PSI выше порога) и последняя неделя финэффекта с gap
control−model по соглашениям, претензиям, ФУ и судам. Таблица дрифта
дополнительно прикладывается файлом Excel (те же строки и колонки).

Блок ручейка берёт строки ``slot = N'stream'`` той же Querulus_FinEffect —
их пишет шаг fin_effect (``pipeline.stream_check``).

Скоуп дрифта — ``DEFAULT_ALERT_STEMS`` / ``DEFAULT_ALERT_MODEL_NAMES`` /
``DEFAULT_ALERT_TRACKS`` в ``pipeline.config`` (env ``ALERT_*``); пусто —
без ограничения.

Секреты SMTP — из Airflow Connection (EMAIL_LOGIN / EMAIL_PASSWORD).
Получатели — дефолты в ``pipeline.config`` / ``settings`` (env перекрывает).

SMTP через stdlib + pretty_html_table (без библиотечного ``core.email`` —
он тянет polars/plots, а библиотека на контуре ставится ``--no-deps``).

  ALERT_DRY_RUN=1 — build mail + save HTML + xlsx, skip SMTP
  ALERT_RESULTS_DIR — каталог для email.html и вложения
  STREAM_ALERT_WEEKS — сколько недель ручейка показывать (8)
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
import sys
import tempfile
from dataclasses import dataclass
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from pretty_html_table import build_table
from sqlalchemy import text

_PIPELINE_ROOT = Path(__file__).resolve().parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))
import _bootstrap_path  # noqa: E402, F401 — monorepo + standalone GitLab clone

from pipeline.settings import Settings, load_settings  # noqa: E402 — bootstrap
from pipeline.write_sql import get_engine  # noqa: E402 — bootstrap

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("alert_email")

# SMTP (контур задаёт через DAG env; локально — pipeline/.env)
EMAIL_SMTP_SERVER = "internalsmtp.vsk.ru"
EMAIL_PORT = 2525
EMAIL_SENDER = "artificial.intelligence@vsk.ru"

_TABLE_COLS = [
    "model_name",
    "stem",
    "date",
    "track",
    "col",
    "PSI",
    "KL",
    "NaN_train",
    "NaN_test",
    "mode_train",
    "mode_test",
    "mean_train",
    "mean_test",
    "dif_train",
    "dif_test",
]

# Вложение Excel: тот же дрифт-отчёт, что в теле письма.
_XLSX_SHEET = "DataDrift"
_XLSX_NAME_PREFIX = "Querulus_DataDrift_"
_XLSX_MAX_COL_WIDTH = 60
_XLSX_SUBTYPE = "vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Контракт wide-таблицы fin_effect: агрегат по всей сети.
_FILIAL_ALL = "(все)"
_FIN_GAP_PREFIXES = ("agreement", "pretension", "fu", "court")
_FIN_TABLE_COLS = [
    "week_start",
    "stem",
    "slot",
    "model_label",
    "n_incidents",
    "n_model",
    "coverage",
    "itt",
    "net",
    *(f"{prefix}_gap_pp" for prefix in _FIN_GAP_PREFIXES),
]


# Блок ручейка: строки slot='stream' той же таблицы финэффекта.
_STREAM_SLOT = "stream"
_STREAM_WEEKS_ENV = "STREAM_ALERT_WEEKS"
_STREAM_WEEKS_DEFAULT = 8
_STREAM_DEAD = "не делится"
_STREAM_NO_MARKS = "нет меток"

# Колонки недельной таблицы (сеть) и сводки по филиалам.
_STREAM_WEEK_COLS = [
    "неделя",
    "инцидентов",
    "model (0/1)",
    "control (−100)",
    "доля control, %",
    "статус",
]
_STREAM_FILIAL_COLS = [
    "филиал",
    "инцидентов",
    "model (0/1)",
    "control (−100)",
    "доля control, %",
    "недель не делился",
]


@dataclass
class _EmailEnvConfig:
    """SMTP + получатели (как ожидал библиотечный Mail)."""

    email_smtp_server: str
    email_port: int
    email_sender: str
    email_login: str
    email_pass: str
    email_receivers: list[str]
    results_path: str


class QuerulusDriftAlertMail:
    """Weekly DataDrift + FinEffect digest for Querulus."""

    def __init__(
        self,
        config: _EmailEnvConfig,
        *,
        alert_stems: tuple[str, ...] = (),
        alert_model_names: tuple[str, ...] = (),
        alert_tracks: tuple[str, ...] = (),
    ) -> None:
        self.config = config
        self.alert_stems = alert_stems
        self.alert_model_names = alert_model_names
        self.alert_tracks = alert_tracks

    def send_report(
        self,
        drift_df: pd.DataFrame,
        *,
        fin_df: pd.DataFrame | None = None,
        stream_df: pd.DataFrame | None = None,
        stream_weeks: int = _STREAM_WEEKS_DEFAULT,
        psi_threshold: float,
        dry_run: bool = False,
    ) -> None:
        body = [
            (
                '<html><head><meta charset="utf-8"><style>'
                "p,font{font-family:sans-serif,'Times New Roman',Times,serif;}"
                "</style></head><body>"
            ),
            (
                "<font>Еженедельный отчёт по мониторингу модели сутяжничества"
                "</font><br><br>"
            ),
        ]
        body.extend(self._stream_block(stream_df, weeks=stream_weeks))
        fin_table = self._prepare_fin_effect_df(fin_df)
        body.append("<font><b>Финэффект, последняя неделя:</b></font><br>")
        if fin_table.empty:
            body.append(
                "<font>Финэффект отсутствует: таблица пуста или шаг "
                "не выполнялся.</font><br>"
            )
        else:
            body.append(
                build_table(
                    fin_table,
                    color="blue_dark",
                    text_align="right",
                    font_family="sans-serif",
                    width="180px",
                )
            )
            body.append(
                "<font>gap = model − control, п.п. (как в Grafana): "
                "плюс — доля выросла, минус — модель снизила долю. "
                "ITT и net — на инцидент.</font><br>"
            )
        body.append(
            "<br><font>Произведён расчёт датадрифта "
            "(полный train, фичи cf∪rg) "
            "по отношению к train-датасету.</font><br>"
        )
        run_date = ""
        if (
            drift_df is not None
            and not drift_df.empty
            and "date" in drift_df.columns
        ):
            run_date = str(drift_df["date"].iloc[0])
        summary = (
            "Дрифт за последний прогон"
            + (f" ({run_date})" if run_date else "")
            + f", PSI > {psi_threshold}:"
        )
        body.append(f"<font>{escape(summary)}</font><br>")
        attachment: Path | None = None
        if drift_df is None or drift_df.empty or "PSI" not in drift_df.columns:
            body.append(
                "<font>В последнем прогоне метрики датадрифта отсутствуют."
                "</font><br>"
            )
        else:
            scoped = self._restrict_scope(drift_df)
            table = self._prepare_drift_df(scoped, psi_threshold=psi_threshold)
            if scoped.empty and self._scope_active():
                body.append(
                    "<font>По заданному scope ("
                    f"{escape(self._scope_summary())}) строк для алерта нет. "
                    "В последнем прогоне: "
                    f"{escape(self._data_scope_summary(drift_df))}.</font><br>"
                )
            elif table.empty:
                body.append(
                    "<font>В последнем прогоне признаков с PSI выше порога "
                    "нет.</font><br>"
                )
            else:
                attachment = self._write_drift_xlsx(table, run_date)
                body.append(
                    build_table(
                        table,
                        color="blue_dark",
                        text_align="right",
                        font_family="sans-serif",
                        width="180px",
                    )
                )
                body.append(
                    "<font>Те же строки во вложении: "
                    f"{escape(attachment.name)}.</font><br>"
                )
        body.extend(
            [
                (
                    "<font>PSI (Population Stability Index): "
                    "изменение распределения данных.</font><br>"
                ),
                (
                    "<font>KL (Kullback–Leibler Divergence): "
                    "различие между распределениями.</font><br>"
                ),
                (
                    "<font>diff_dataset / diff_prod: уникальные значения "
                    "признака только с одной стороны — в diff_dataset те, "
                    "что есть в датасете и не встречались в проде, в "
                    "diff_prod те, что появились в проде и отсутствовали при "
                    "обучении (в Grafana — «только в train» / «только в "
                    "test»). Пустые значения в сравнение не входят, строка "
                    "обрезана до 100 символов.</font><br>"
                ),
                (
                    "<p><strong><br />С уважением,<br />"
                    "Искусственный Интеллект</strong></p>"
                ),
                "</body></html>",
            ]
        )
        html = "".join(body)
        if dry_run:
            path = Path(self.config.results_path) / "email.html"
            path.write_text(html, encoding="utf-8")
            logger.info(
                "ALERT_DRY_RUN=1 — SMTP skipped, html in %s, xlsx in %s",
                path,
                attachment if attachment is not None else "-",
            )
            return

        msg = MIMEMultipart()
        msg["From"] = self.config.email_sender
        msg["To"] = "; ".join(self.config.email_receivers)
        msg["Subject"] = "Querulus Monitoring (weekly)"
        msg.attach(MIMEText(html, "html", "utf-8"))
        if attachment is not None:
            part = MIMEApplication(
                attachment.read_bytes(), _subtype=_XLSX_SUBTYPE
            )
            part.add_header(
                "Content-Disposition", "attachment", filename=attachment.name
            )
            msg.attach(part)
        with smtplib.SMTP(
            host=self.config.email_smtp_server, port=self.config.email_port
        ) as server:
            server.starttls(context=ssl._create_unverified_context())
            server.login(self.config.email_login, self.config.email_pass)
            server.sendmail(
                self.config.email_sender,
                self.config.email_receivers,
                msg.as_string(),
            )

    def _prepare_drift_df(
        self, df: pd.DataFrame, *, psi_threshold: float
    ) -> pd.DataFrame:
        """Фильтр PSI > порог по последнему прогону (без усреднения)."""
        if df is None or df.empty or "PSI" not in df.columns:
            return pd.DataFrame()
        work = df.copy()
        work["PSI"] = pd.to_numeric(work["PSI"], errors="coerce")
        alarm = work.loc[work["PSI"] > psi_threshold].copy()
        if alarm.empty:
            return pd.DataFrame()
        cols = [c for c in _TABLE_COLS if c in alarm.columns]
        out = alarm[cols].sort_values(by="PSI", ascending=False)
        return out.rename(
            columns={
                "NaN_train": "NaN_dataset",
                "NaN_test": "NaN_prod",
                "mode_train": "mode_dataset",
                "mode_test": "mode_prod",
                "mean_train": "mean_dataset",
                "mean_test": "mean_prod",
                "dif_train": "diff_dataset",
                "dif_test": "diff_prod",
            }
        )

    def _write_drift_xlsx(self, table: pd.DataFrame, run_date: str) -> Path:
        """Таблица дрифта из письма — файлом Excel (те же строки и колонки)."""
        path = Path(self.config.results_path) / (
            f"{_XLSX_NAME_PREFIX}{self._date_stamp(run_date)}.xlsx"
        )
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            table.to_excel(writer, index=False, sheet_name=_XLSX_SHEET)
            sheet = writer.sheets[_XLSX_SHEET]
            sheet.freeze_panes = "A2"
            for number, column in enumerate(table.columns, start=1):
                width = max(
                    [len(str(column))]
                    + [len(str(value)) for value in table[column]]
                )
                sheet.column_dimensions[get_column_letter(number)].width = min(
                    width + 2, _XLSX_MAX_COL_WIDTH
                )
        logger.info(
            "drift xlsx || rows=%s cols=%s || %s",
            len(table),
            len(table.columns),
            path,
        )
        return path

    @staticmethod
    def _date_stamp(run_date: str) -> str:
        """ГГГГ-ММ-ДД из даты прогона; нечитаемая строка — сегодня."""
        day = pd.to_datetime(run_date, errors="coerce")
        if pd.isna(day):
            day = pd.Timestamp.today().normalize()
        return f"{day.year:04d}-{day.month:02d}-{day.day:02d}"

    def _scope_active(self) -> bool:
        return bool(
            self.alert_stems or self.alert_model_names or self.alert_tracks
        )

    def _scope_summary(self) -> str:
        parts = []
        for name, values in (
            ("stem", self.alert_stems),
            ("model_name", self.alert_model_names),
            ("track", self.alert_tracks),
        ):
            if values:
                parts.append(f"{name}={','.join(values)}")
        return "; ".join(parts)

    def _data_scope_summary(self, df: pd.DataFrame) -> str:
        """Какие значения scope-колонок реально есть в последнем прогоне."""
        parts = []
        for name, values in (
            ("stem", self.alert_stems),
            ("model_name", self.alert_model_names),
            ("track", self.alert_tracks),
        ):
            if not values:
                continue
            if name not in df.columns:
                parts.append(f"{name}: нет колонки")
                continue
            found = sorted(
                {
                    str(value).strip()
                    for value in df[name].dropna().unique()
                    if str(value).strip()
                }
            )
            parts.append(f"{name}=" + (",".join(found[:10]) or "∅"))
        return "; ".join(parts)

    def _restrict_scope(self, df: pd.DataFrame) -> pd.DataFrame:
        """Оставить только разрешённые stem/model_name/track."""
        if df is None or df.empty or not self._scope_active():
            return df
        work = df
        for column, allowed in (
            ("stem", self.alert_stems),
            ("model_name", self.alert_model_names),
            ("track", self.alert_tracks),
        ):
            if not allowed:
                continue
            if column not in work.columns:
                logger.error(
                    "alert scope || missing column=%s — alerts suppressed",
                    column,
                )
                return work.iloc[:0].copy()
            wanted = {str(value).strip() for value in allowed}
            values = work[column].astype("string").str.strip()
            before = len(work)
            work = work.loc[values.isin(wanted)].copy()
            logger.info(
                "alert scope || %s=%s || rows %s → %s || shape=%s",
                column,
                sorted(wanted),
                before,
                len(work),
                work.shape,
            )
        return work

    def _prepare_fin_effect_df(self, df: pd.DataFrame | None) -> pd.DataFrame:
        """Последний сетевой срез main; gap = lift_pp (как в Grafana)."""
        required = {"week_start", "slot", "filial"}
        if df is None or df.empty or not required.issubset(df.columns):
            return pd.DataFrame()
        work = df.loc[
            df["slot"].eq("main") & df["filial"].eq(_FILIAL_ALL)
        ].copy()
        logger.info(
            "fin_effect alert || slot=main filial=%s || "
            "rows %s → %s || shape=%s",
            _FILIAL_ALL,
            len(df),
            len(work),
            work.shape,
        )
        work["week_start"] = pd.to_datetime(
            work["week_start"], errors="coerce"
        )
        if work["week_start"].isna().all():
            return pd.DataFrame()
        latest = work["week_start"].max()
        work = work.loc[work["week_start"].eq(latest)].copy()

        for prefix in _FIN_GAP_PREFIXES:
            column = f"{prefix}_share_lift_pp"
            if column in work.columns:
                work[f"{prefix}_gap_pp"] = pd.to_numeric(
                    work[column], errors="coerce"
                )
            else:
                work[f"{prefix}_gap_pp"] = np.nan
        for column in (
            "n_incidents",
            "n_model",
            "coverage",
            "itt",
            "net",
        ):
            work[column] = pd.to_numeric(
                work[column] if column in work.columns else np.nan,
                errors="coerce",
            )
        for column in ("stem", "model_label"):
            work[column] = (
                work[column].astype("string").fillna("").astype(str)
                if column in work.columns
                else ""
            )

        keep = [c for c in _FIN_TABLE_COLS if c in work.columns]
        out = work[keep].copy()
        out["week_start"] = out["week_start"].dt.date
        for column in ("coverage", "itt", "net"):
            out[column] = out[column].round(2)
        for prefix in _FIN_GAP_PREFIXES:
            out[f"{prefix}_gap_pp"] = out[f"{prefix}_gap_pp"].round(2)
        return out.sort_values(["stem", "slot"], kind="stable").reset_index(
            drop=True
        )

    def _prepare_stream_dfs(
        self, df: pd.DataFrame | None, *, weeks: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Недельная сетка сети и сводка по филиалам из slot='stream'."""
        empty = (pd.DataFrame(), pd.DataFrame())
        required = {"week_start", "filial", "n_model", "n_control"}
        if df is None or df.empty or not required.issubset(df.columns):
            return empty
        if "slot" in df.columns:
            work = df.loc[df["slot"].eq(_STREAM_SLOT)].copy()
        else:
            work = df.copy()
        if work.empty:
            return empty
        work["week_start"] = pd.to_datetime(
            work["week_start"], errors="coerce"
        )
        work = work.loc[work["week_start"].notna()].copy()
        if work.empty:
            return empty
        for column in ("n_model", "n_control"):
            work[column] = pd.to_numeric(work[column], errors="coerce")
        if "n_incidents" in work.columns:
            work["n_incidents"] = pd.to_numeric(
                work["n_incidents"], errors="coerce"
            ).fillna(work["n_model"] + work["n_control"])
        else:
            work["n_incidents"] = work["n_model"] + work["n_control"]
        cutoff = work["week_start"].max() - pd.Timedelta(weeks=weeks - 1)
        work = work.loc[work["week_start"] >= cutoff].copy()

        network = work.loc[work["filial"].eq(_FILIAL_ALL)].sort_values(
            "week_start", ascending=False
        )
        if network.empty:
            return empty
        split = network["n_model"] + network["n_control"]
        share_control = 100 * network["n_control"] / split.where(split.gt(0))
        weeks_table = pd.DataFrame(
            {
                "неделя": network["week_start"].dt.date,
                "инцидентов": network["n_incidents"].astype("Int64"),
                "model (0/1)": network["n_model"].astype("Int64"),
                "control (−100)": network["n_control"].astype("Int64"),
                "доля control, %": share_control.round(1),
                "статус": np.select(
                    [split.eq(0), network["n_control"].eq(0)],
                    [_STREAM_NO_MARKS, _STREAM_DEAD],
                    default="",
                ),
            },
            index=network.index,
        ).reset_index(drop=True)

        filials = work.loc[work["filial"].ne(_FILIAL_ALL)]
        if filials.empty:
            return weeks_table, pd.DataFrame()
        grouped = filials.groupby("filial", as_index=False).agg(
            n_incidents=("n_incidents", "sum"),
            n_model=("n_model", "sum"),
            n_control=("n_control", "sum"),
        )
        stalled = (
            filials.loc[filials["n_control"].eq(0) & filials["n_model"].gt(0)]
            .groupby("filial")
            .size()
        )
        total = grouped["n_model"] + grouped["n_control"]
        grouped["доля control, %"] = (
            100 * grouped["n_control"] / total.where(total.gt(0))
        ).round(1)
        grouped["недель не делился"] = (
            grouped["filial"].map(stalled).fillna(0).astype(int)
        )
        grouped = grouped.rename(
            columns={
                "filial": "филиал",
                "n_incidents": "инцидентов",
                "n_model": "model (0/1)",
                "n_control": "control (−100)",
            }
        )
        grouped = (
            grouped[_STREAM_FILIAL_COLS]
            .sort_values(["доля control, %", "филиал"], na_position="first")
            .reset_index(drop=True)
        )
        return weeks_table, grouped

    def _stream_block(
        self, df: pd.DataFrame | None, *, weeks: int
    ) -> list[str]:
        """HTML-блок «Ручеёк»: вердикт, недели, разбивка по филиалам."""
        head = (
            "<font><b>Ручеёк — деление потока (по неделям заявления):"
            "</b></font><br>"
        )
        weeks_table, filials_table = self._prepare_stream_dfs(df, weeks=weeks)
        if weeks_table.empty:
            logger.warning(
                "stream alert || нет строк slot=%s — деление не показано",
                _STREAM_SLOT,
            )
            return [
                head,
                "<font>Данных о делении потока нет: шаг fin_effect "
                "(stream_check) не выполнялся или в витрине нет недель."
                "</font><br>",
            ]
        latest = weeks_table.iloc[0]
        dead = weeks_table.loc[weeks_table["статус"].eq(_STREAM_DEAD)]
        stalled = (
            int((filials_table["недель не делился"] > 0).sum())
            if not filials_table.empty
            else 0
        )
        logger.info(
            "stream alert || weeks=%s rows=%s || latest=%s control=%s "
            "|| dead_weeks=%s || filials=%s stalled=%s",
            weeks,
            len(weeks_table),
            latest["неделя"],
            latest["control (−100)"],
            len(dead),
            len(filials_table),
            stalled,
        )
        if latest["статус"] == _STREAM_DEAD:
            verdict = (
                f"<b>Внимание: за неделю {escape(str(latest['неделя']))} "
                "в control не ушёл ни один инцидент — ручеёк стоит, "
                "финэффект за окно нечитаем.</b><br>"
            )
        elif not dead.empty:
            days = ", ".join(map(str, dead["неделя"]))
            verdict = (
                f"<b>Внимание: без деления {len(dead)} недель из "
                f"{len(weeks_table)} ({days}).</b><br>"
            )
        else:
            verdict = (
                f"За неделю {escape(str(latest['неделя']))} в control ушло "
                f"{latest['доля control, %']}% "
                f"({latest['control (−100)']} из "
                f"{latest['model (0/1)'] + latest['control (−100)']}).<br>"
            )
        parts = [head, verdict]
        parts.append(
            build_table(
                weeks_table[_STREAM_WEEK_COLS],
                color="blue_dark",
                text_align="right",
                font_family="sans-serif",
                width="180px",
            )
        )
        if not filials_table.empty:
            parts.append(
                "<font>По филиалам за те же недели (слабые сверху):</font><br>"
            )
            parts.append(
                build_table(
                    filials_table,
                    color="blue_dark",
                    text_align="right",
                    font_family="sans-serif",
                    width="180px",
                )
            )
        parts.append(
            "<font>Деление считается по витрине как есть, до исключения "
            "аварийных окон: недель без control внутри исключённого периода "
            "— это и есть зафиксированный сбой.</font><br>"
        )
        return parts


def _load_email_config(settings: Settings) -> _EmailEnvConfig:
    receivers = list(settings.email_receivers)
    if not receivers:
        raise ValueError(
            "email_receivers empty (DEFAULT_EMAIL_RECEIVERS / EMAIL_RECEIVERS)"
        )

    login = os.environ.get("EMAIL_LOGIN", "").strip()
    password = os.environ.get("EMAIL_PASSWORD", "").strip()
    dry = os.environ.get("ALERT_DRY_RUN", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if not dry and (not login or not password):
        raise ValueError(
            "Set EMAIL_LOGIN and EMAIL_PASSWORD (or ALERT_DRY_RUN=1)"
        )

    results = Path(
        os.environ.get(
            "ALERT_RESULTS_DIR",
            str(Path(tempfile.gettempdir()) / "querulus_alert"),
        )
    )
    results.mkdir(parents=True, exist_ok=True)

    return _EmailEnvConfig(
        email_smtp_server=os.environ.get(
            "EMAIL_SMTP_SERVER", EMAIL_SMTP_SERVER
        ).strip()
        or EMAIL_SMTP_SERVER,
        email_port=int(
            os.environ.get("EMAIL_PORT", str(EMAIL_PORT)) or str(EMAIL_PORT)
        ),
        email_sender=os.environ.get("EMAIL_SENDER", EMAIL_SENDER).strip()
        or EMAIL_SENDER,
        email_login=login,
        email_pass=password,
        email_receivers=receivers,
        results_path=str(results),
    )


def _fetch_latest_drift(settings: Settings) -> pd.DataFrame:
    """Только строки с максимальным date в Querulus_DataDrift."""
    engine = get_engine(settings.grafana_sqlalchemy_url)
    sql = text(
        f"""
        SELECT *
        FROM [{settings.schema}].[{settings.table_drift}]
        WHERE [date] = (
            SELECT MAX([date])
            FROM [{settings.schema}].[{settings.table_drift}]
        )
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn)
    logger.info(
        "drift latest || rows=%s schema=%s table=%s date=%s",
        len(df),
        settings.schema,
        settings.table_drift,
        df["date"].iloc[0] if not df.empty and "date" in df.columns else "-",
    )
    return df


def _fetch_latest_fin(settings: Settings) -> pd.DataFrame:
    """Сетевые строки main на последнюю доступную дату в этом слоте."""
    engine = get_engine(settings.grafana_sqlalchemy_url)
    sql = text(
        f"""
        WITH main_network AS (
            SELECT *
            FROM [{settings.schema}].[{settings.table_fin_effect}]
            WHERE [slot] = N'main' AND [filial] = N'{_FILIAL_ALL}'
        )
        SELECT *
        FROM main_network
        WHERE [week_start] = (SELECT MAX([week_start]) FROM main_network)
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn)
    logger.info(
        "fin_effect latest || rows=%s schema=%s table=%s week_start=%s",
        len(df),
        settings.schema,
        settings.table_fin_effect,
        (
            df["week_start"].iloc[0]
            if not df.empty and "week_start" in df.columns
            else "-"
        ),
    )
    return df


def _stream_weeks_from_env() -> int:
    """Сколько недель деления потока показывать (env, ≥ 1)."""
    raw = os.environ.get(_STREAM_WEEKS_ENV, "").strip()
    if not raw:
        return _STREAM_WEEKS_DEFAULT
    try:
        weeks = int(raw)
    except ValueError as exc:
        raise ValueError(f"{_STREAM_WEEKS_ENV}={raw!r} — не целое") from exc
    if weeks < 1:
        raise ValueError(f"{_STREAM_WEEKS_ENV}={weeks} — нужно ≥ 1")
    return weeks


def _fetch_stream_split(settings: Settings, *, weeks: int) -> pd.DataFrame:
    """Последние ``weeks`` ISO-недель деления потока (slot='stream')."""
    engine = get_engine(settings.grafana_sqlalchemy_url)
    sql = text(
        f"""
        WITH latest AS (
            SELECT MAX([week_start]) AS max_week
            FROM [{settings.schema}].[{settings.table_fin_effect}]
            WHERE [slot] = N'{_STREAM_SLOT}'
        )
        SELECT metrics.*
        FROM [{settings.schema}].[{settings.table_fin_effect}] AS metrics
        CROSS JOIN latest
        WHERE metrics.[slot] = N'{_STREAM_SLOT}'
          AND metrics.[week_start]
              >= DATEADD(WEEK, :weeks_back, latest.max_week)
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn, params={"weeks_back": -(weeks - 1)})
    logger.info(
        "stream split latest || rows=%s schema=%s table=%s weeks=%s "
        "week_start=%s",
        len(df),
        settings.schema,
        settings.table_fin_effect,
        weeks,
        (
            df["week_start"].max()
            if not df.empty and "week_start" in df.columns
            else "-"
        ),
    )
    return df


def main() -> int:
    try:
        settings = load_settings()
        dry = os.environ.get("ALERT_DRY_RUN", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        drift = _fetch_latest_drift(settings)
        try:
            fin = _fetch_latest_fin(settings)
        except Exception:
            # Письмо по дрифту важнее: без финэффекта шлём только drift-блок
            logger.exception("fin_effect fetch FAILED — mail goes without it")
            fin = pd.DataFrame()
        stream_weeks = _STREAM_WEEKS_DEFAULT
        try:
            stream_weeks = _stream_weeks_from_env()
            stream = _fetch_stream_split(settings, weeks=stream_weeks)
        except Exception:
            logger.exception("stream split fetch FAILED — без блока ручейка")
            stream = pd.DataFrame()
        mail = QuerulusDriftAlertMail(
            config=_load_email_config(settings),
            alert_stems=settings.alert_stems,
            alert_model_names=settings.alert_model_names,
            alert_tracks=settings.alert_tracks,
        )
        mail.send_report(
            drift,
            fin_df=fin,
            stream_df=stream,
            stream_weeks=stream_weeks,
            psi_threshold=settings.psi_threshold,
            dry_run=dry,
        )
    except Exception:
        # Полный traceback в stdout pod — UI часто не отдаёт логи (http://:8793)
        logger.exception("alert_email FAILED")
        raise
    logger.info("alert_email done || dry_run=%s", dry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
