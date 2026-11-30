"""Боевые подключения к источникам Querulus monitoring.

Два разных контура (не путать с Motor.agrafana — туда пишем метрики через write_sql):

1) OISUU (MSSQL) — Airflow Connection ``OISUU-DB-BIZ_monitoring``
   → env ``database_host`` / ``database_user_*``
   → ошибки MatemModelsLogs, витрина сутяжности для fin_effect.

2) Oracle RTDM (PROD8) — Airflow Connection ``sandbox_rtdm``
   → env ``SERVER_PROD8`` / ``USER_PROD8`` / …
   → таблица ``spr_uu_json_log`` (JSON-логи маршрутизации СПР).

Паттерн как в archive MONITORING_BUU + spr_minimization oracle_utils.
Разворот JSON — как в archive/save_logs_for_DataDrift_*.ipynb.
"""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
import pyodbc
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from pipeline.settings import Settings

# ---------------------------------------------------------------------------
# Разворот JSON_FILE: в логах СПР числа часто лежат как singleton-list
# ("[1]", "[1.0]" или Python-list [1]). Для DataDrift нужны настоящие числа.
# Регулярка матчит ТОЛЬКО строку вида "[число]" целиком.
# ---------------------------------------------------------------------------
_LIST_NUM_RE = re.compile(
    r"^\s*\[\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\]\s*$"
)

# Маршруты (system_from / system_to) — в ``_DRIFT_ROUTES`` (datadrift.py).


# =============================================================================
# OISUU (MSSQL) — чтение
# =============================================================================


def _odbc_driver(preferred: str = "") -> str:
    """Выбрать установленный ODBC Driver for SQL Server.

    На контуре обычно 17/18; локально может отличаться.
    """
    installed = [d for d in pyodbc.drivers()]
    if preferred and preferred in installed:
        return preferred
    for name in (
        "ODBC Driver 18 for SQL Server",
        "ODBC Driver 17 for SQL Server",
        "SQL Server",
    ):
        if name in installed:
            return name
    if installed:
        return installed[0]
    raise RuntimeError("No ODBC SQL Server driver installed")


def connect_oisuu(settings: Settings):
    """pyodbc → OISUU_report.

    Используют: errors (MatemModelsLogs), fin_effect (ВитринаСутяжность).
    Encrypt=no — как в BUU spr_minimization_logic (внутренний контур).
    """
    if not settings.oisuu_user or not settings.oisuu_password:
        raise ValueError(
            "OISUU credentials missing: set database_user_name / database_user_pass "
            "(Airflow Connection OISUU-DB-BIZ_monitoring)"
        )
    driver = _odbc_driver()
    return pyodbc.connect(
        f"Driver={{{driver}}};"
        f"Server={settings.oisuu_host};"
        f"Trusted_Connection=no;Encrypt=no;"
        f"UID={settings.oisuu_user};"
        f"PWD={settings.oisuu_password};"
        f"Database={settings.oisuu_database};"
    )


def oisuu_sqlalchemy_url(settings: Settings) -> str:
    """SQLAlchemy URL на OISUU (редко нужен; большинство читает через pyodbc)."""
    if not settings.oisuu_user or not settings.oisuu_password:
        raise ValueError("OISUU credentials missing")
    driver = _odbc_driver()
    odbc = (
        f"DRIVER={{{driver}}};"
        f"SERVER={settings.oisuu_host},{settings.oisuu_port};"
        f"DATABASE={settings.oisuu_database};"
        f"UID={settings.oisuu_user};PWD={settings.oisuu_password};"
        "TrustServerCertificate=yes;"
    )
    # quote_plus — спецсимволы пароля/драйвера в URL
    return "mssql+pyodbc:///?odbc_connect=" + quote_plus(odbc)


def get_oisuu_engine(settings: Settings) -> Engine:
    """Engine на OISUU (если нужен pandas/SQLAlchemy вместо сырого pyodbc)."""
    return create_engine(oisuu_sqlalchemy_url(settings), future=True)


# =============================================================================
# Oracle RTDM — чтение spr_uu_json_log
# =============================================================================


def connect_oracle(settings: Settings):
    """python-oracledb (thin) → RTDM PROD8.

    DSN = host:port/service_name (SERVICE_NAME_PROD8, обычно rtdmdb08).
    """
    import oracledb

    if not settings.oracle_user or not settings.oracle_password:
        raise ValueError(
            "Oracle credentials missing: set USER_PROD8 / PASSWORD_PROD8 "
            "(Airflow Connection sandbox_rtdm)"
        )
    dsn = oracledb.makedsn(
        settings.oracle_host,
        settings.oracle_port,
        service_name=settings.oracle_service_name,
    )
    return oracledb.connect(
        user=settings.oracle_user,
        password=settings.oracle_password,
        dsn=dsn,
    )


def get_uu_json_log_table(conn) -> str:
    """Полное имя таблицы логов: ``rtdm.spr_uu_json_log`` или ``rtdm_etl.*``.

    Схема на стендах плавает — смотрим all_tables, кэшируем на процесс.
    Приоритет: RTDM, затем RTDM_ETL. Fallback: rtdm.spr_uu_json_log.
    """
    cached = getattr(get_uu_json_log_table, "_cached", None)
    if cached is not None:
        return cached
    cur = conn.cursor()
    owners: list[str] = []
    try:
        cur.execute(
            """
            SELECT owner
            FROM all_tables
            WHERE table_name = 'SPR_UU_JSON_LOG'
              AND owner IN ('RTDM', 'RTDM_ETL')
            ORDER BY CASE owner WHEN 'RTDM' THEN 0 ELSE 1 END
            """
        )
        owners = [str(r[0]).upper() for r in cur.fetchall()]
    finally:
        cur.close()
    name = f"{owners[0].lower()}.spr_uu_json_log" if owners else "rtdm.spr_uu_json_log"
    get_uu_json_log_table._cached = name
    return name


def _read_lobs(df: pd.DataFrame) -> pd.DataFrame:
    """JSON_FILE приходит как lazy LOB — читать, пока соединение открыто.

    Иначе после conn.close() будет oracledb DPY-1001.
    """
    import oracledb

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda v: v.read() if isinstance(v, oracledb.LOB) else v
            )
    return df


def query_spr_uu_json_log(
    conn,
    *,
    system_from: str | None = None,
    system_to: str | None = None,
) -> pd.DataFrame:
    """SELECT из spr_uu_json_log по маршруту (system_from / system_to).

    Bind-параметры Oracle (:name). Колонки приводим к lower — Oracle отдаёт UPPER.
    """
    query = f"""
        SELECT *
        FROM {get_uu_json_log_table(conn)}
        WHERE 1 = 1
    """
    params: dict[str, Any] = {}
    if system_from is not None:
        query += "\n          AND system_from = :system_from"
        params["system_from"] = system_from
    if system_to is not None:
        query += "\n          AND system_to = :system_to"
        params["system_to"] = system_to
    query += "\n        ORDER BY process_id DESC"
    df = pd.read_sql_query(query, conn, params=params)
    df.columns = [str(c).lower() for c in df.columns]
    return _read_lobs(df)


# =============================================================================
# Разбор JSON_FILE → плоские колонки фич
# =============================================================================


def _coerce_singleton_list_number(v: Any) -> Any:
    """``[1]`` / ``"[1]"`` / ``"[1.0]"`` → число; остальное без изменений.

    После json_normalize часть колонок остаётся строкой-списком из логов СПР.
    """
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return v
    # Уже list из одного числа
    if isinstance(v, list) and len(v) == 1 and isinstance(v[0], (int, float)):
        return v[0]
    if isinstance(v, str):
        m = _LIST_NUM_RE.match(v)
        if not m:
            return v
        num_f = float(m.group(1))
        return int(num_f) if num_f.is_integer() else num_f
    return v


def _parse_json_cell(x: Any) -> Any:
    """Ячейка JSON_FILE → dict для ``pd.json_normalize``.

    В логах встречается dict, list[dict], битая строка, пустота.
    Берём первый dict из list; скаляры/прочие list кладём в служебные ключи.
    """
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    if isinstance(x, (dict, list)):
        obj = x
    else:
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return None
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return None
    if isinstance(obj, list):
        if not obj:
            return None
        # Типичный кейс: массив из одного объекта с фичами
        if isinstance(obj[0], dict):
            return obj[0]
        return {"_list": obj}
    if isinstance(obj, dict):
        return obj
    return {"_value": obj}


def expand_json_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Разворот колонки JSON → wide-фичи (как save_logs_for_DataDrift_*.ipynb).

    Исходную JSON-колонку убираем; нормализованные поля конкатеним слева направо.
    """
    if col not in df.columns:
        raise KeyError(f"column {col!r} not in frame: {list(df.columns)}")
    parsed = df[col].map(_parse_json_cell)
    expanded = pd.json_normalize(parsed)
    # applymap: на каждой ячейке снять singleton-list числа
    expanded = expanded.applymap(_coerce_singleton_list_number)
    return pd.concat([df.drop(columns=[col]), expanded], axis=1)


def _resolve_json_col(df: pd.DataFrame, json_col: str | None) -> str:
    """Имя колонки JSON в логе (lower от Oracle / UPPER из файла)."""
    if json_col is not None:
        if json_col not in df.columns:
            raise KeyError(f"column {json_col!r} not in frame: {list(df.columns)}")
        return json_col
    for name in ("json_file", "JSON_FILE"):
        if name in df.columns:
            return name
    raise KeyError(f"JSON_FILE not in frame: {list(df.columns)[:20]}")


def _parse_json_dict_list(x: Any) -> list[dict[str, Any]]:
    """Ячейка JSON_FILE входа → список dict (батч заявок может быть > 1)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, (dict, list)):
        obj = x
    else:
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return []
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return []
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    return []


# Мета лога, переносимая в prod-строки входного маршрута
_LOG_META_COLS = ("process_id", "time_stamp", "correlation_id")


def expand_querulus_request_features(
    df: pd.DataFrame,
    *,
    expand: bool = False,
    json_col: str | None = None,
) -> pd.DataFrame:
    """Сырые фичи запроса ОИСУУ → SPR_UU::QUERULUS.

    JSON — список словарей (батч заявок). ``expand=False`` — первая запись
    батча (как archive-тетрадки), ``True`` — все. Строки без dict
    отбрасываются. К фичам добавляются мета лога и ``n_output``.
    """
    if df.empty:
        return pd.DataFrame()
    col = _resolve_json_col(df, json_col)
    rows: list[dict[str, Any]] = []
    for _, rec in df.iterrows():
        items = _parse_json_dict_list(rec[col])
        keep = items if expand else items[:1]
        for item in keep:
            row = {
                str(k): _coerce_singleton_list_number(v)
                for k, v in item.items()
            }
            for meta in _LOG_META_COLS:
                if meta not in row and meta in df.columns:
                    row[meta] = rec[meta]
            row["n_output"] = len(items)
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _first_dict_row(value: Any) -> dict[str, Any] | None:
    """df.input/output: list[dict] | dict → первый dict."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, list):
        if not value:
            return None
        first = value[0]
        return first if isinstance(first, dict) else None
    if isinstance(value, dict):
        return value
    return None


def _parse_model_json_cell(x: Any) -> dict[str, Any] | None:
    """Ячейка JSON_FILE ответа модели → dict."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    if isinstance(x, dict):
        return x
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


# Старый сервис: df.output; новый integration: df.output_outboxml
_MODEL_OUTPUT_KEYS: tuple[str, ...] = ("output", "output_outboxml")


def extract_model_output_row(
    payload: dict[str, Any] | None,
    *,
    slot: str,
    stem: str = "",
) -> dict[str, Any] | None:
    """Достать одну строку фич из ``*.df.output[|_outboxml]`` для slot.

    main: ``main_response.df.*``; если задан stem — только при
    ``usage_model == stem`` (или usage_model пустой).
    second: ``second_response.df.*``; пустой second_response → None.

    Ключи output (по приоритету): ``output`` (legacy), ``output_outboxml``
    (новый ``integration/main.py``).
    """
    if not payload:
        return None
    slot_l = (slot or "main").strip().lower()
    if slot_l == "second":
        block = payload.get("second_response")
    else:
        block = payload.get("main_response")
    if not isinstance(block, dict) or not block:
        return None
    if slot_l != "second" and stem:
        usage = str(block.get("usage_model") or "").strip()
        if usage and usage != stem:
            return None
    df_block = block.get("df")
    if not isinstance(df_block, dict):
        return None
    for key in _MODEL_OUTPUT_KEYS:
        row = _first_dict_row(df_block.get(key))
        if row is not None:
            return row
    return None


def expand_querulus_model_output(
    df: pd.DataFrame,
    *,
    slot: str,
    stem: str = "",
    json_col: str | None = None,
) -> pd.DataFrame:
    """Разворот ответов модели: wide-фичи из ``df.output`` / ``df.output_outboxml``.

    Строки без output для выбранного slot отбрасываются.
    """
    col = json_col
    if col is None:
        if "json_file" in df.columns:
            col = "json_file"
        elif "JSON_FILE" in df.columns:
            col = "JSON_FILE"
        else:
            raise KeyError(
                f"JSON_FILE not in frame: {list(df.columns)[:20]}"
            )
    if col not in df.columns:
        raise KeyError(f"column {col!r} not in frame: {list(df.columns)}")

    parsed = df[col].map(_parse_model_json_cell)
    outputs = [
        extract_model_output_row(p, slot=slot, stem=stem) for p in parsed
    ]
    mask = [o is not None for o in outputs]
    if not any(mask):
        return pd.DataFrame()

    base = df.loc[mask].drop(columns=[col]).reset_index(drop=True)
    expanded = pd.json_normalize([o for o in outputs if o is not None])
    expanded = expanded.applymap(_coerce_singleton_list_number)
    return pd.concat([base, expanded], axis=1)
