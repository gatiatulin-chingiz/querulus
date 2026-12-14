"""Ошибки модели: OISUU MatemModelsLogs → Motor.agrafana.Querulus_errors.

Поток:
  1) SELECT из oisuu81_t_MatemModelsLogs (РезультатПроверки = -1)
     инкрементально: с MAX(run_date) в Motor минус ``errors_lookback_days``
     (перекрытие, guard не дублирует уже записанные дни); если Motor
     пуста/недоступна —
     с начала истории ошибок в источнике MIN(ДатаПроверки), иначе today−overlap
  2) нормализация колонок + fingerprint traceback
  3) дневная агрегация count по модели × fingerprint
  4) append в Motor (guard: run_date/stem/slot/model_version/error_fingerprint
     → повторный залив истории не дублирует дни)

Synthetic — только в local/synthetic/run_errors.py.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

_PIPELINE_ROOT = Path(__file__).resolve().parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))
# Bootstrap supports both the monorepo and standalone GitLab clone.
import _bootstrap_path  # noqa: E402, F401

from pipeline.config import DEFAULT_DRIFT_MODELS  # noqa: E402
from pipeline.db import connect_oisuu  # noqa: E402
from pipeline.settings import Settings, load_settings  # noqa: E402
from pipeline.write_sql import get_engine, write_append_guarded  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("errors")


def errors_kind_meta(model_kind: str) -> dict[str, str]:
    """ВидМодели → stem/slot/label. Логи MatemModelsLogs только для main."""
    kind = (model_kind or "").strip()
    main = next(
        (m for m in DEFAULT_DRIFT_MODELS if str(m.get("slot", "")) == "main"),
        None,
    )
    if kind.lower() == "сутяжность" and main is not None:
        stem = str(main.get("stem", ""))
        return {
            "slot": "main",
            "stem": stem,
            "model_label": str(main.get("label") or stem),
        }
    return {
        "slot": "",
        "stem": kind or "unknown",
        "model_label": kind or "unknown",
    }


# Нормализация fingerprint: пути/адреса не должны плодить ключи.
_RE_FILE_LINE = re.compile(r'File "[^"]+", line \d+', re.IGNORECASE)
_RE_LINE_NO = re.compile(r", line \d+")
_RE_HEX_ADDR = re.compile(r"0x[0-9a-fA-F]+")
_RE_WS = re.compile(r"\s+")

# Допустимые наборы колонок сырья (русские имена OISUU или уже нормализованные)
_REQUIRED_ANY = (
    {"ДатаПроверки", "ОписаниеОшибки", "ВидМодели"},
    {"checked_at", "error_text", "model_kind"},
    {"run_date", "error_text", "model_kind"},
)


def traceback_head(text: str, max_len: int = 180) -> str:
    """Заголовок ошибки для Grafana: последняя осмысленная строка."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "Ответа нет."
    raw = str(text).strip()
    if not raw:
        return "Ответа нет."
    lines = [
        ln.strip()
        for ln in raw.replace("\r\n", "\n").split("\n")
        if ln.strip()
    ]
    head = lines[-1] if lines else "Ответа нет."
    # Ищем снизу строку с Error/Exception или «тип: сообщение»
    for ln in reversed(lines):
        if (
            re.search(r"Error|Exception|Traceback", ln, re.IGNORECASE)
            or ":" in ln
        ):
            head = ln
            break
    return head[:max_len]


def traceback_fingerprint(text: str) -> str:
    """Короткий hash traceback без абсолютных путей и адресов памяти."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "empty"
    raw = str(text)
    norm = _RE_FILE_LINE.sub('File "<path>", line N', raw)
    norm = _RE_LINE_NO.sub(", line N", norm)
    norm = _RE_HEX_ADDR.sub("0xADDR", norm)
    norm = _RE_WS.sub(" ", norm).strip().lower()
    if not norm:
        return "empty"
    return hashlib.sha1(norm.encode("utf-8", errors="replace")).hexdigest()[
        :12
    ]


def _error_kinds(settings: Settings) -> tuple[str, ...]:
    kinds = tuple(settings.errors_model_kinds)
    if not kinds:
        raise ValueError(
            "errors_model_kinds empty — set ERRORS_MODEL_KINDS or "
            "DEFAULT_ERRORS_MODEL_KINDS in config.py"
        )
    return kinds


def _source_min_check_date(settings: Settings) -> date | None:
    """Первая ошибка модели в MatemModelsLogs — начало истории."""
    kinds = _error_kinds(settings)
    placeholders = ",".join("?" for _ in kinds)
    sql = f"""
        SELECT MIN(ДатаПроверки) AS min_date
        FROM [OISUU_report].[dbo].[oisuu81_t_MatemModelsLogs] WITH (NOLOCK)
        WHERE РезультатПроверки = -1
          AND ВидМодели IN ({placeholders})
    """
    conn = connect_oisuu(settings)
    try:
        df = pd.read_sql(sql, conn, params=list(kinds))
    finally:
        conn.close()
    value = df["min_date"].iloc[0] if len(df) else None
    return (
        None if value is None or pd.isna(value) else pd.Timestamp(value).date()
    )


def _last_stored_run_date(engine: Engine, settings: Settings) -> date | None:
    """Последний день в Querulus_errors; None — таблицы нет / она пуста."""
    sql = text(
        f"SELECT MAX([run_date]) AS last_run "
        f"FROM [{settings.schema}].[{settings.table_errors}]"
    )
    try:
        with engine.connect() as conn:
            value = conn.execute(sql).scalar()
    # Таблицу создаёт ensure_monitoring_tables.
    except Exception as exc:  # noqa: BLE001
        logger.warning("errors: MAX(run_date) недоступен (%s)", exc)
        return None
    return (
        None if value is None or pd.isna(value) else pd.Timestamp(value).date()
    )


def _resolve_since(
    *,
    source_min: date | None,
    last_run: date | None,
    overlap_days: int,
    today: date,
) -> date:
    """Since: last_run−overlap, иначе source_min или today−overlap."""
    overlap = timedelta(days=max(int(overlap_days), 0))
    if last_run is not None:
        return last_run - overlap
    if source_min is not None:
        return source_min
    return today - overlap


def load_errors_frame(
    settings: Settings, *, since: date | None = None
) -> pd.DataFrame:
    """Боевая выгрузка ошибок из OISUU.

    ``РезультатПроверки = -1`` — сбой/ошибка модели (не успешный score).
    ``since`` — начало окна (по умолчанию: вся история ошибок в источнике).
    ``ВидМодели``: ``ERRORS_MODEL_KINDS`` или default «Сутяжность» (main).
    """
    kinds = _error_kinds(settings)
    if since is None:
        since = _resolve_since(
            source_min=_source_min_check_date(settings),
            last_run=None,
            overlap_days=settings.errors_lookback_days,
            today=datetime.now().date(),
        )
    placeholders = ",".join("?" for _ in kinds)
    sql = f"""
        SELECT
            ДатаПроверки,
            LossNumber,
            ОписаниеОшибки,
            ВерсияМодели,
            Комментарий,
            Filial,
            ВидМодели,
            Подразделение,
            LossProcess,
            РезультатПроверки
        FROM [OISUU_report].[dbo].[oisuu81_t_MatemModelsLogs] WITH (NOLOCK)
        WHERE РезультатПроверки = -1
          AND ДатаПроверки >= ?
          AND ВидМодели IN ({placeholders})
    """
    params: list = [since, *kinds]

    conn = connect_oisuu(settings)
    try:
        df = pd.read_sql(sql, conn, params=params)
    finally:
        conn.close()

    cols = set(df.columns)
    if not any(req.issubset(cols) for req in _REQUIRED_ANY):
        raise ValueError(
            "errors frame must look like MatemModelsLogs "
            "(ДатаПроверки/ОписаниеОшибки/ВидМодели); "
            f"got columns={list(df.columns)[:20]}"
        )
    logger.info(
        "errors loaded || rows=%s || since=%s || kinds=%s",
        len(df),
        since,
        settings.errors_model_kinds or "(all)",
    )
    return df


def _normalize_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Русские колонки OISUU → канон pipeline + head/fingerprint."""
    work = df.copy()
    rename = {
        "ДатаПроверки": "checked_at",
        "LossNumber": "loss_number",
        "ОписаниеОшибки": "error_text",
        "ВерсияМодели": "model_version",
        "Комментарий": "comment",
        "Filial": "filial",
        "ВидМодели": "model_kind",
        "Подразделение": "subdivision",
        "LossProcess": "loss_process",
        "РезультатПроверки": "check_result",
    }
    work = work.rename(
        columns={k: v for k, v in rename.items() if k in work.columns}
    )
    if "checked_at" not in work.columns and "run_date" in work.columns:
        work["checked_at"] = work["run_date"]
    if "checked_at" not in work.columns:
        raise ValueError(
            "errors frame needs checked_at or ДатаПроверки / run_date"
        )
    work["checked_at"] = pd.to_datetime(work["checked_at"], errors="coerce")
    rows_before = len(work)
    work = work.loc[work["checked_at"].notna()].copy()
    if len(work) != rows_before:
        logger.warning(
            "errors invalid checked_at dropped || rows=%s->%s || shape=%s",
            rows_before,
            len(work),
            work.shape,
        )
    work["run_date"] = work["checked_at"].dt.date
    if "error_text" not in work.columns:
        raise ValueError("errors frame needs error_text or ОписаниеОшибки")
    work["error_text"] = work["error_text"].fillna("").astype(str)
    work.loc[work["error_text"].str.strip() == "", "error_text"] = (
        "Ответа нет."
    )
    # stem/slot/label — из ВидМодели через DEFAULT_DRIFT_MODELS.
    # Не копируем kind в stem.
    if "model_kind" not in work.columns:
        work["model_kind"] = "unknown"
    work["model_kind"] = work["model_kind"].fillna("unknown").astype(str)
    meta = work["model_kind"].map(errors_kind_meta)
    if "stem" not in work.columns:
        work["stem"] = meta.map(lambda m: m["stem"])
    if "slot" not in work.columns:
        work["slot"] = meta.map(lambda m: m["slot"])
    if "model_label" not in work.columns:
        work["model_label"] = meta.map(lambda m: m["model_label"])
    if "model_version" not in work.columns:
        work["model_version"] = ""
    work["model_version"] = work["model_version"].fillna("").astype(str)
    work["error_head"] = work["error_text"].map(traceback_head)
    work["error_fingerprint"] = work["error_text"].map(traceback_fingerprint)
    return work


def aggregate_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Дневные счётчики по точному guard-ключу таблицы Querulus_errors."""
    work = _normalize_raw(df)
    return (
        work.sort_values(
            ["error_head", "model_label", "model_kind"], kind="stable"
        )
        .groupby(
            [
                "run_date",
                "stem",
                "slot",
                "model_version",
                "error_fingerprint",
            ],
            dropna=False,
        )
        .agg(
            model_label=("model_label", "first"),
            model_kind=("model_kind", "first"),
            error_head=("error_head", "first"),
            count=("error_fingerprint", "size"),
        )
        .reset_index()
        .sort_values(["run_date", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def main() -> int:
    """Точка входа make automl / python errors.py."""
    settings = load_settings()
    logger.info(
        "errors ← OISUU MatemModelsLogs → %s.%s",
        settings.schema,
        settings.table_errors,
    )
    engine = get_engine(settings.grafana_sqlalchemy_url)
    today = datetime.now().date()
    last_run = _last_stored_run_date(engine, settings)
    source_min = (
        None if last_run is not None else _source_min_check_date(settings)
    )
    since = _resolve_since(
        source_min=source_min,
        last_run=last_run,
        overlap_days=settings.errors_lookback_days,
        today=today,
    )
    logger.info(
        "errors window || since=%s || last_run=%s || overlap_days=%s "
        "|| mode=%s",
        since,
        last_run,
        settings.errors_lookback_days,
        "incremental" if last_run is not None else "full_history",
    )
    raw = load_errors_frame(settings, since=since)
    daily = aggregate_errors(raw)
    # Только завершённые дни: guard фиксирует счётчики при первом append.
    rows_before = len(daily)
    daily = daily.loc[daily["run_date"] < today].copy()
    logger.info(
        "errors completed days || rows=%s->%s || shape=%s",
        rows_before,
        len(daily),
        daily.shape,
    )
    # guard: повторный прогон того же дня не дублирует строки
    n = write_append_guarded(
        daily,
        engine=engine,
        table=settings.table_errors,
        schema=settings.schema,
        guard_cols=[
            "run_date",
            "stem",
            "slot",
            "model_version",
            "error_fingerprint",
        ],
    )
    logger.info("errors done || rows=%s", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
