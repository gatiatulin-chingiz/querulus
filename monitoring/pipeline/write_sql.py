"""Запись датафреймов мониторинга в Motor.agrafana (MSSQL).

При первом запуске ``ensure_monitoring_tables`` создаёт только таблицы
и guard-индексы (IF NOT EXISTS). БД Motor и schema agrafana уже существуют
на контуре. Дальше только INSERT новых ключей (``write_append_guarded``).
ALTER / DROP таблиц и колонок не делаем: недостающие колонки — вручную
или пересоздать таблицу.

Таблицы:
  Querulus_errors, Querulus_DataDrift, Querulus_FinEffect.
"""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.types import NVARCHAR

from pipeline.config import SCHEMA, TABLE_DRIFT, TABLE_ERRORS, TABLE_FIN_EFFECT

logger = logging.getLogger(__name__)

# Guard-колонки с датой: SELECT существующих ключей сужаем диапазоном df.
_GUARD_DATE_COLS = ("run_date", "date", "week_start")


def get_engine(url: str) -> Engine:
    """MSSQL engine с fast_executemany для bulk insert."""
    return create_engine(url, fast_executemany=True)


def _mssql_dtypes(df: pd.DataFrame) -> dict[str, NVARCHAR]:
    """Строки → NVARCHAR (иначе VARCHAR и кириллица как «???»)."""
    out: dict[str, NVARCHAR] = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_object_dtype(
            series
        ) or pd.api.types.is_string_dtype(series):
            out[str(col)] = NVARCHAR(None)
    return out


def _quote_ident(name: str) -> str:
    """Экранирование ] в идентификаторе MSSQL."""
    return name.replace("]", "]]")


def _ddl_statements(schema: str = SCHEMA) -> list[str]:
    """CREATE TABLE IF NOT EXISTS; без CREATE DATABASE / SCHEMA."""
    s = _quote_ident(schema)
    t_err = _quote_ident(TABLE_ERRORS)
    t_drift = _quote_ident(TABLE_DRIFT)
    t_fin = _quote_ident(TABLE_FIN_EFFECT)
    return [
        f"""
IF OBJECT_ID(N'[{s}].[{t_err}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{s}].[{t_err}] (
        [run_date] DATE NULL,
        [stem] NVARCHAR(256) NULL,
        [slot] NVARCHAR(64) NULL,
        [model_label] NVARCHAR(256) NULL,
        [model_kind] NVARCHAR(256) NULL,
        [model_version] NVARCHAR(256) NULL,
        [error_fingerprint] NVARCHAR(64) NULL,
        [error_head] NVARCHAR(MAX) NULL,
        [count] INT NULL
    );
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_drift}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{s}].[{t_drift}] (
        [model_name] NVARCHAR(256) NULL,
        [model_version] NVARCHAR(256) NULL,
        [date] DATE NULL,
        [col] NVARCHAR(256) NULL,
        [TYPE] NVARCHAR(64) NULL,
        [PSI] FLOAT NULL,
        [KL] FLOAT NULL,
        [JS] FLOAT NULL,
        [NaN_train] FLOAT NULL,
        [NaN_test] FLOAT NULL,
        [uniq_train] FLOAT NULL,
        [uniq_test] FLOAT NULL,
        [mode_train] NVARCHAR(MAX) NULL,
        [mode_test] NVARCHAR(MAX) NULL,
        [mean_train] FLOAT NULL,
        [mean_test] FLOAT NULL,
        [dif_train] NVARCHAR(MAX) NULL,
        [dif_test] NVARCHAR(MAX) NULL,
        [stem] NVARCHAR(256) NULL,
        [track] NVARCHAR(64) NULL,
        [model_label] NVARCHAR(256) NULL
    );
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_fin}]', N'U') IS NULL
BEGIN
    CREATE TABLE [{s}].[{t_fin}] (
        [week_start] DATE NULL,
        [stem] NVARCHAR(256) NULL,
        [slot] NVARCHAR(64) NULL,
        [model_label] NVARCHAR(256) NULL,
        [filial] NVARCHAR(256) NULL,
        [n_incidents] INT NULL,
        [n_model] INT NULL,
        [n_control] INT NULL,
        [itt] FLOAT NULL,
        [net] FLOAT NULL,
        [coverage] FLOAT NULL,
        [formula_version] NVARCHAR(128) NULL,
        [annual_window_yult] FLOAT NULL,
        [annual_pilot_current_yult] FLOAT NULL,
        [annual_pilot_full_yult] FLOAT NULL,
        [annual_network_current_yult] FLOAT NULL,
        [annual_network_full_yult] FLOAT NULL,
        [annual_network_full_compliance_yult] FLOAT NULL,
        [agreement_share_control] FLOAT NULL,
        [agreement_share_model] FLOAT NULL,
        [agreement_share_lift_pp] FLOAT NULL,
        [pretension_share_control] FLOAT NULL,
        [pretension_share_model] FLOAT NULL,
        [pretension_share_lift_pp] FLOAT NULL,
        [fu_share_control] FLOAT NULL,
        [fu_share_model] FLOAT NULL,
        [fu_share_lift_pp] FLOAT NULL,
        [court_share_control] FLOAT NULL,
        [court_share_model] FLOAT NULL,
        [court_share_lift_pp] FLOAT NULL,
        [agr_control_pct] FLOAT NULL,
        [agr_model_pct] FLOAT NULL,
        [gap_pp] FLOAT NULL
    );
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_err}]', N'U') IS NOT NULL
   AND NOT EXISTS (
       SELECT 1 FROM sys.indexes
       WHERE name = N'IX_{t_err}_run_date'
         AND object_id = OBJECT_ID(N'[{s}].[{t_err}]')
   )
BEGIN
    CREATE INDEX [IX_{t_err}_run_date]
        ON [{s}].[{t_err}] ([run_date]);
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_drift}]', N'U') IS NOT NULL
   AND NOT EXISTS (
       SELECT 1 FROM sys.indexes
       WHERE name = N'IX_{t_drift}_date_model_track'
         AND object_id = OBJECT_ID(N'[{s}].[{t_drift}]')
   )
BEGIN
    CREATE INDEX [IX_{t_drift}_date_model_track]
        ON [{s}].[{t_drift}] ([date], [model_name], [track]);
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_fin}]', N'U') IS NOT NULL
   AND NOT EXISTS (
       SELECT 1 FROM sys.indexes
       WHERE name = N'IX_{t_fin}_week_stem_slot'
         AND object_id = OBJECT_ID(N'[{s}].[{t_fin}]')
   )
BEGIN
    CREATE INDEX [IX_{t_fin}_week_stem_slot]
        ON [{s}].[{t_fin}] ([week_start], [stem], [slot]);
END
""",
        f"""
IF OBJECT_ID(N'[{s}].[{t_fin}]', N'U') IS NOT NULL
   AND NOT EXISTS (
       SELECT 1 FROM sys.indexes
       WHERE name = N'IX_{t_fin}_slot_filial_week'
         AND object_id = OBJECT_ID(N'[{s}].[{t_fin}]')
   )
BEGIN
    CREATE INDEX [IX_{t_fin}_slot_filial_week]
        ON [{s}].[{t_fin}] ([slot], [filial], [week_start]);
END
""",
    ]


def ensure_monitoring_tables(
    engine: Engine,
    *,
    schema: str = SCHEMA,
) -> None:
    """Создать отсутствующие таблицы без изменения БД и схемы."""
    with engine.begin() as conn:
        for stmt in _ddl_statements(schema):
            conn.execute(text(stmt))
    logger.info(
        "ensure_monitoring_tables ok || schema=%s || tables=%s,%s,%s",
        schema,
        TABLE_ERRORS,
        TABLE_DRIFT,
        TABLE_FIN_EFFECT,
    )


def _require_existing_table(
    engine: Engine, schema: str, table: str
) -> list[str]:
    """Таблица должна существовать. Возвращает список колонок."""
    insp = inspect(engine)
    if not insp.has_table(table, schema=schema):
        raise RuntimeError(
            f"Table [{schema}].[{table}] does not exist. "
            "Check Motor permissions (CREATE TABLE on schema agrafana)."
        )
    return [c["name"] for c in insp.get_columns(table, schema=schema)]


def _align_to_table(
    df: pd.DataFrame, table_cols: list[str], *, schema: str, table: str
) -> pd.DataFrame:
    """Отбросить колонки, которых нет в таблице, без ALTER."""
    extra = [c for c in df.columns if c not in table_cols]
    if extra:
        logger.warning(
            "Dropping columns not present in %s.%s (no ALTER): %s",
            schema,
            table,
            ", ".join(map(str, extra)),
        )
        df = df.drop(columns=list(extra))
    if df.empty and len(df.columns) == 0:
        raise ValueError(f"No overlapping columns with {schema}.{table}")
    return df


def write_append_guarded(
    df: pd.DataFrame,
    *,
    engine: Engine,
    table: str,
    schema: str,
    guard_cols: list[str],
) -> int:
    """INSERT только строк с новыми ключами по guard_cols.

    При отсутствии таблицы — сначала ensure_monitoring_tables.
    Типично datadrift: guard = date + model_name + track.
    """
    ensure_monitoring_tables(engine, schema=schema)
    table_cols = _require_existing_table(engine, schema, table)
    if df.empty:
        logger.info("Skip empty frame for %s.%s", schema, table)
        return 0

    df = _align_to_table(df, table_cols, schema=schema, table=table)

    for col in guard_cols:
        if col not in df.columns:
            raise ValueError(f"guard column {col!r} missing in new frame")
        if col not in table_cols:
            raise ValueError(
                f"guard column {col!r} missing in {schema}.{table} — "
                "add it outside the pipeline (no ALTER here)"
            )

    # MSSQL игнорирует регистр имён, но рефлексия pd.read_sql_table — нет.
    cols = ", ".join(f"[{_quote_ident(c)}]" for c in guard_cols)
    where_sql = ""
    date_params: dict[str, object] = {}
    date_guard = next(
        (
            col
            for col in guard_cols
            if col in df.columns and col in _GUARD_DATE_COLS
        ),
        None,
    )
    if date_guard is not None:
        dates = pd.to_datetime(df[date_guard], errors="coerce").dropna()
        if not dates.empty:
            min_date = dates.min().date()
            max_date = dates.max().date()
            qcol = _quote_ident(date_guard)
            where_sql = (
                f" WHERE [{qcol}] >= :min_date AND [{qcol}] <= :max_date"
            )
            date_params = {"min_date": min_date, "max_date": max_date}
            logger.info(
                "Guard select range || %s.%s || %s=%s..%s",
                schema,
                table,
                date_guard,
                min_date,
                max_date,
            )
    select_sql = (
        f"SELECT {cols} FROM "
        f"[{_quote_ident(schema)}].[{_quote_ident(table)}]{where_sql}"
    )
    if date_params:
        existing = pd.read_sql(
            text(select_sql),
            con=engine,
            params=date_params,
        )
    else:
        existing = pd.read_sql(text(select_sql), con=engine)
    if existing.empty:
        to_write = df
    else:
        key_new = pd.MultiIndex.from_frame(df[guard_cols].astype(str))
        key_old = pd.MultiIndex.from_frame(existing[guard_cols].astype(str))
        to_write = df.loc[~key_new.isin(key_old)]

    if to_write.empty:
        logger.info(
            "Guard hit: no new keys for %s.%s on %s", schema, table, guard_cols
        )
        return 0

    to_write.to_sql(
        table,
        con=engine,
        schema=schema,
        if_exists="append",
        index=False,
        dtype=_mssql_dtypes(to_write),
    )
    logger.info(
        "Wrote %s new rows to %s.%s (append)", len(to_write), schema, table
    )
    return len(to_write)


def write_replace_weeks(
    df: pd.DataFrame,
    *,
    engine: Engine,
    table: str,
    schema: str,
    key_cols: list[str],
    week_col: str,
) -> int:
    """Перезаписать недельные срезы по ключам (DELETE + INSERT).

    Только явный backfill по запросу: штатный пайплайн пишет append-guard и
    прошлые недели финэффекта не пересчитывает. Удаляются только
    (key_cols, week_col)-пары, которые есть в ``df``.
    """
    ensure_monitoring_tables(engine, schema=schema)
    table_cols = _require_existing_table(engine, schema, table)
    if df.empty:
        logger.info("Skip empty frame for %s.%s", schema, table)
        return 0

    df = _align_to_table(df, table_cols, schema=schema, table=table)
    for col in [*key_cols, week_col]:
        if col not in df.columns:
            raise ValueError(f"key column {col!r} missing in new frame")
        if col not in table_cols:
            raise ValueError(
                f"key column {col!r} missing in {schema}.{table} — "
                "add it outside the pipeline (no ALTER here)"
            )

    where = " AND ".join(f"[{_quote_ident(c)}] = :{c}" for c in key_cols)
    delete_sql = text(
        f"DELETE FROM [{_quote_ident(schema)}].[{_quote_ident(table)}] "
        f"WHERE {where} AND [{_quote_ident(week_col)}] = :{week_col}"
    )
    keys = df[[*key_cols, week_col]].drop_duplicates()
    with engine.begin() as conn:
        for values in keys.itertuples(index=False, name=None):
            params = dict(zip([*key_cols, week_col], values, strict=True))
            conn.execute(delete_sql, params)
        df.to_sql(
            table,
            con=conn,
            schema=schema,
            if_exists="append",
            index=False,
            dtype=_mssql_dtypes(df),
        )
    logger.info(
        "Rewrote %s rows to %s.%s (%s weeks)",
        len(df),
        schema,
        table,
        len(keys),
    )
    return len(df)
