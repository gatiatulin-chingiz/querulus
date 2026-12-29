"""Жив ли ручеёк: недельное деление потока на control (−100) и model (0/1).

Рука берётся только из ``РезультатПроверки``: ``−100`` — control (обычный
процесс без модели), ``0``/``1`` — поток ушёл в модель. Авария
2026-11-25…2026-12-27, когда control не стало во всех филиалах, мониторингами
не ловилась: поток показывался накопительным ``coverage`` за всё окно пилота,
поэтому на реальной витрине (выгрузка 2026-12-18) мёртвые недели сдвинули
линию на +2.3 п.п. — до нуля она не доходила и не могла ничего показать.

Здесь сплит недельный: ISO-неделя по ``ДатаЗаявления`` × филиал. Источник —
отдельный лёгкий SELECT четырёх колонок витрины, ДО окна исключения
``VITRINA_EXCLUDE_RANGES`` (fin_effect): иначе исключённый период стал бы
слепой зоной ровно там, где проверку и нужно смотреть.

Результат — строки существующей ``Motor.agrafana.Querulus_FinEffect`` со
``slot = 'stream'``: колонок хватает (``n_incidents`` / ``n_model`` /
``n_control`` / ``coverage``), схема и guard-ключ ``week_start/stem/slot/
filial`` не меняются. Из дашборда слот читает только панель «Ручеёк: доля
control по неделям заявления» (значение = ``1 - coverage``); остальные панели
и переменные остаются на ``slot = N'main'``.

Недельная семантика отличается от основного слота:
  week_start — понедельник ISO-недели заявления, а не дата пересчёта;
  n_incidents — инциденты недели (в т.ч. без метки), где n_model + n_control
                не больше n_incidents;
  coverage — доля model среди разделённых (та же формула, что в main).

Проверка best-effort: вызывается из ``fin_effect.main`` и не роняет шаг.

  python monitoring/pipeline/stream_check.py
  STREAM_CHECK_WEEKS              глубина истории в ISO-неделях (26)
  STREAM_CHECK_MIN_CONTROL_SHARE  сетевая доля control ниже — «низкая» (0.05)
  STREAM_CHECK_STALE_DAYS         витрина без свежих заявлений (21)
  STREAM_CHECK_DRY_RUN=1          без записи в Motor (локальный smoke)
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PIPELINE_ROOT = Path(__file__).resolve().parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))
import _bootstrap_path  # noqa: E402, F401 — monorepo + standalone GitLab clone

from pipeline.db import connect_oisuu  # noqa: E402 — bootstrap
from pipeline.fin_effect import (  # noqa: E402 — bootstrap
    FILIAL_ALL,
    FIN_EFFECT_STEM,
    WIDE_COLS,
    _read_run_config,
    _read_vitrina_table,
)
from pipeline.settings import Settings, load_settings  # noqa: E402
from pipeline.write_sql import get_engine, write_replace_weeks  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("stream_check")

# Строки проверки живут в таблице финэффекта под отдельным слотом.
STREAM_SLOT = "stream"
STREAM_LABEL = "ручеёк"
STREAM_FORMULA = "stream@v1"
_EMPTY = "(пусто)"

CONTROL_VALUE = -100
MODEL_VALUES = (0, 1)

_WEEKS_ENV = "STREAM_CHECK_WEEKS"
_MIN_SHARE_ENV = "STREAM_CHECK_MIN_CONTROL_SHARE"
_STALE_ENV = "STREAM_CHECK_STALE_DAYS"
_DRY_RUN_ENV = "STREAM_CHECK_DRY_RUN"
_WEEKS_DEFAULT = 26
_MIN_SHARE_DEFAULT = 0.05
_STALE_DEFAULT = 21

_INCIDENT_COL = "НомерИнцидент"
_FILIAL_COL = "Филиал"
_DATE_COL = "ДатаЗаявления"
_RESULT_COL = "РезультатПроверки"
_STREAM_COLUMNS = (_INCIDENT_COL, _FILIAL_COL, _DATE_COL, _RESULT_COL)
_VITRINA = "[OISUU_report].[dbo].[ВитринаСутяжность]"


def _env_number(name: str, default: float) -> float:
    """Число из env: пусто — дефолт, мусор — ValueError, а не тихий ноль."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} — не число") from exc


def _env_count(name: str, default: int) -> int:
    """Целое ≥ 1 из env; дробь или ноль — ошибка, а не тихое округление."""
    value = _env_number(name, float(default))
    if value != int(value) or value < 1:
        raise ValueError(f"{name}={value:g} — нужно целое ≥ 1")
    return int(value)


def read_stream_thresholds() -> dict[str, float]:
    """Пороги проверки из env (без обращения к источникам)."""
    return {
        "weeks": _env_count(_WEEKS_ENV, _WEEKS_DEFAULT),
        "min_control_share": _env_number(_MIN_SHARE_ENV, _MIN_SHARE_DEFAULT),
        "stale_days": _env_count(_STALE_ENV, _STALE_DEFAULT),
    }


def _load_stream_vitrina(settings: Settings, *, since: str) -> pd.DataFrame:
    """Метки ручейка по инцидентам: 4 колонки витрины, без sums и флагов.

    FIN_EFFECT_MONITORING_PATH — та же локальная копия, что у fin_effect,
    поэтому file- и SQL- пути считают одинаково.
    """
    if settings.fin_effect_monitoring_path:
        path = Path(settings.fin_effect_monitoring_path)
        df = _read_vitrina_table(path)
        source = f"file {path}"
    else:
        columns = ", ".join(f"[{col}]" for col in _STREAM_COLUMNS)
        sql = f"SELECT {columns} FROM {_VITRINA} WHERE [{_DATE_COL}] >= ?"
        conn = connect_oisuu(settings)
        try:
            df = pd.read_sql(sql, conn, params=[since])
        finally:
            conn.close()
        source = f"OISUU {_VITRINA}"
    missing = [col for col in _STREAM_COLUMNS if col not in df.columns]
    if missing:
        raise RuntimeError(
            f"stream check: витрина без колонок {missing} || source={source}"
        )
    logger.info(
        "stream check ← %s || since=%s || rows=%s || shape=%s",
        source,
        since,
        len(df),
        tuple(df.shape),
    )
    return df


def _incident_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Убытки → инциденты: рука ручейка и ISO-неделя первого заявления.

    Зерно витрины — убыток, решение ручейка — инцидент. Если убытки одного
    инцидента помечены и control, и model, инцидент в знаменатель доли не
    входит: он ломает предпосылку «одна рука на инцидент».
    """
    result = pd.to_numeric(df[_RESULT_COL], errors="coerce")
    day = pd.to_datetime(df[_DATE_COL], errors="coerce").dt.normalize()
    work = pd.DataFrame(
        {
            "incident": df[_INCIDENT_COL].astype("string").fillna(_EMPTY),
            "filial": df[_FILIAL_COL].astype("string").fillna(_EMPTY),
            "day": day,
            "loss_model": result.isin(MODEL_VALUES),
            "loss_control": result.eq(CONTROL_VALUE),
        }
    )
    per_incident = work.groupby("incident", as_index=False).agg(
        filial=("filial", "first"),
        day=("day", "min"),
        n_model=("loss_model", "sum"),
        n_control=("loss_control", "sum"),
    )
    n_model = per_incident["n_model"]
    n_control = per_incident["n_control"]
    per_incident["is_model"] = n_model.gt(0) & n_control.eq(0)
    per_incident["is_control"] = n_control.gt(0) & n_model.eq(0)
    day = per_incident["day"]
    per_incident["week"] = day - pd.to_timedelta(day.dt.weekday, unit="D")
    logger.info(
        "stream check incidents || убытков %s → инцидентов %s || model=%s "
        "control=%s без метки/смешанные=%s",
        len(work),
        len(per_incident),
        int(per_incident["is_model"].sum()),
        int(per_incident["is_control"].sum()),
        int(
            len(per_incident)
            - per_incident["is_model"].sum()
            - per_incident["is_control"].sum()
        ),
    )
    return per_incident


def _aggregate(incidents: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Счётчики по ключам; ``week`` → ``week_start`` (колонка таблицы)."""
    out = incidents.groupby(keys, as_index=False).agg(
        n_incidents=("incident", "size"),
        n_model=("is_model", "sum"),
        n_control=("is_control", "sum"),
    )
    return out.rename(columns={"week": "week_start"})


def build_stream_split_frame(
    df: pd.DataFrame,
    *,
    weeks: int = _WEEKS_DEFAULT,
    stem: str = FIN_EFFECT_STEM,
) -> pd.DataFrame:
    """Витрина → wide-строки ``slot='stream'``: неделя × филиал + сеть."""
    if weeks < 1:
        raise ValueError(f"weeks={weeks} — нужно ≥ 1")
    if df.empty:
        logger.warning("stream check: витрина пуста — сплит не посчитан")
        return pd.DataFrame(columns=list(WIDE_COLS))

    incidents = _incident_buckets(df)
    live = incidents.loc[incidents["week"].notna()].copy()
    if len(live) < len(incidents):
        logger.warning(
            "stream check: инциденты без читаемой [%s] вне недель || %s из %s",
            _DATE_COL,
            len(incidents) - len(live),
            len(incidents),
        )
    if live.empty:
        return pd.DataFrame(columns=list(WIDE_COLS))

    latest = live["week"].max()
    first_week = latest - pd.Timedelta(weeks=weeks - 1)
    live = live.loc[live["week"] >= first_week].copy()
    logger.info(
        "stream check window || недели %s → %s || глубина=%s || инцидентов=%s",
        f"{first_week:%Y-%m-%d}",
        f"{latest:%Y-%m-%d}",
        weeks,
        len(live),
    )

    network = _aggregate(live, ["week"]).assign(filial=FILIAL_ALL)
    counts = pd.concat(
        [_aggregate(live, ["week", "filial"]), network], ignore_index=True
    )
    split = counts["n_model"] + counts["n_control"]
    counts["coverage"] = (counts["n_model"] / split).where(split.gt(0))

    wide = pd.DataFrame(
        {col: np.nan for col in WIDE_COLS}, index=range(len(counts))
    )
    wide["week_start"] = pd.to_datetime(counts["week_start"]).dt.date
    wide["stem"] = stem
    wide["slot"] = STREAM_SLOT
    wide["model_label"] = STREAM_LABEL
    wide["filial"] = counts["filial"].astype(str)
    wide["n_incidents"] = counts["n_incidents"]
    wide["n_model"] = counts["n_model"]
    wide["n_control"] = counts["n_control"]
    wide["coverage"] = counts["coverage"]
    wide["formula_version"] = STREAM_FORMULA
    return (
        wide[list(WIDE_COLS)]
        .sort_values(["week_start", "filial"])
        .reset_index(drop=True)
    )


def _dead_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Недели, где модель есть, а control нет — ручеёк не делил поток."""
    return frame.loc[frame["n_model"].gt(0) & frame["n_control"].eq(0)]


def _weeks_text(rows: pd.DataFrame, *, limit: int = 8) -> str:
    """Даты недель списком; длинный хвост сворачивается в счётчик."""
    days = [f"{pd.Timestamp(value):%Y-%m-%d}" for value in rows["week_start"]]
    if not days:
        return "—"
    if len(days) > limit:
        return " ".join(days[:limit]) + f" …(+{len(days) - limit})"
    return " ".join(days)


def log_stream_health(
    frame: pd.DataFrame,
    *,
    min_control_share: float = _MIN_SHARE_DEFAULT,
    stale_days: int = _STALE_DEFAULT,
) -> None:
    """WARNING на вставший ручеёк, низкую долю и устаревшую витрину."""
    if frame.empty:
        logger.warning("stream check: сплит пуст — ручеёк не проверялся")
        return
    network = (
        frame.loc[frame["filial"].eq(FILIAL_ALL)]
        .sort_values("week_start")
        .copy()
    )
    if network.empty:
        logger.warning("stream check: нет сетевой строки — ручеёк не виден")
        return
    last = network.iloc[-1]
    last_week = f"{pd.Timestamp(last['week_start']):%Y-%m-%d}"
    share_control = 1.0 - float(last["coverage"])

    if int(last["n_control"]) == 0:
        logger.warning(
            "STREAM DEAD || сеть || неделя %s || model=%s control=0 "
            "|| ручеёк не отдаёт поток в control",
            last_week,
            int(last["n_model"]),
        )
    elif int(last["n_model"]) == 0:
        logger.warning(
            "STREAM DEAD || сеть || неделя %s || model=0 control=%s "
            "|| весь поток уходит в control — деления нет",
            last_week,
            int(last["n_control"]),
        )
    elif share_control < min_control_share:
        logger.warning(
            "STREAM LOW || сеть || неделя %s || доля control=%.1f%% || "
            "порог %.1f%%",
            last_week,
            share_control * 100,
            min_control_share * 100,
        )

    dead_network = _dead_rows(network)
    if len(dead_network) > 1:
        logger.warning(
            "STREAM DEAD || сеть за окно || недель без control: %s из %s (%s)",
            len(dead_network),
            len(network),
            _weeks_text(dead_network),
        )

    stopped: list[str] = []
    never: list[str] = []
    filials = frame.loc[frame["filial"].ne(FILIAL_ALL)].sort_values(
        "week_start"
    )
    for filial, part in filials.groupby("filial", dropna=False):
        dead = _dead_rows(part)
        if dead.empty:
            continue
        entry = f"{filial}:{len(dead)}"
        if bool(part["n_control"].gt(0).any()):
            stopped.append(entry)
        else:
            never.append(entry)
    if stopped:
        logger.warning(
            "STREAM DEAD || филиалы без control, делили ранее || "
            "недель мёртвых: %s",
            " ".join(stopped),
        )
    if never:
        logger.info(
            "stream check: филиалы ни разу не делились (доля потока 0%%?) "
            "|| %s",
            " ".join(never),
        )

    latest = pd.to_datetime(network["week_start"]).max()
    age = (pd.Timestamp.today().normalize() - latest).days
    if age > stale_days:
        logger.warning(
            "STREAM STALE || последняя неделя заявления %s || %s дн назад || "
            "порог %s — витрина не пополняется",
            f"{latest:%Y-%m-%d}",
            age,
            stale_days,
        )
    logger.info(
        "stream check summary || недель=%s строк=%s || последняя=%s "
        "|| сеть model/control=%s/%s || мёртвых недель сети=%s",
        len(network),
        len(frame),
        last_week,
        int(last["n_model"]),
        int(last["n_control"]),
        len(dead_network),
    )


def run_stream_check(
    settings: Settings,
    *,
    engine,
    since: str,
    write: bool = True,
    vitrina: pd.DataFrame | None = None,
) -> int:
    """Сплит неделя × филиал → Querulus_FinEffect (slot='stream').

    ``vitrina`` — уже читаемый кадр (локальный synthetic-прогон); без него
    витрина читается по ``since`` (OISUU либо локальная копия).
    """
    limits = read_stream_thresholds()
    if vitrina is None:
        vitrina = _load_stream_vitrina(settings, since=since)
    frame = build_stream_split_frame(vitrina, weeks=int(limits["weeks"]))
    log_stream_health(
        frame,
        min_control_share=float(limits["min_control_share"]),
        stale_days=int(limits["stale_days"]),
    )
    if frame.empty:
        return 0
    if not write:
        logger.info(
            "stream check dry-run (%s=1) — Motor не тронут || rows=%s",
            _DRY_RUN_ENV,
            len(frame),
        )
        return len(frame)
    return int(
        write_replace_weeks(
            frame,
            engine=engine,
            table=settings.table_fin_effect,
            schema=settings.schema,
            key_cols=["stem", "slot", "filial"],
            week_col="week_start",
        )
    )


def main() -> int:
    """Отдельный прогон проверки (в пайплайне зовётся из fin_effect.main)."""
    settings = load_settings()
    config = _read_run_config()
    dry_run = os.environ.get(_DRY_RUN_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    engine = None if dry_run else get_engine(settings.grafana_sqlalchemy_url)
    rows = run_stream_check(
        settings, engine=engine, since=config.pilot_start, write=not dry_run
    )
    logger.info(
        "stream check done || rows=%s || %s.%s slot=%s || dry_run=%s",
        rows,
        settings.schema,
        settings.table_fin_effect,
        STREAM_SLOT,
        dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
