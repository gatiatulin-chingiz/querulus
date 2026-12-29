"""Финэффект Querulus → Motor.agrafana.Querulus_FinEffect (wide).

Источники (prod) — это НЕ Oracle SPR:
  * monitoring — OISUU ``ВитринаСутяжность``
    (или файл FIN_EFFECT_MONITORING_PATH)
  * retro      — Hive ``models.querulus_train_dataset``, последняя партиция
    data_date (или файл FIN_EFFECT_RETRO_PATH); override таблицы:
    FIN_EFFECT_RETRO_HIVE. Hive-таблицы моделей не подходят:
    в них нет суммовых/ПСР-колонок контракта ретро.

Расчёт — пакет ``querulus.fin_effect`` (ITT / coverage / annual / paths).

Окна сбоя ручейка (``VITRINA_EXCLUDE_RANGES``) вырезаются из витрины до
расчёта: в таком окне нет control-плеча, и ITT теряет смысл А/Б.

Живость ручейка проверяет ``pipeline.stream_check`` — недельное деление
потока по филиалам идёт в эту же таблицу строками ``slot = 'stream'``.

Зерно wide-таблицы: (week_start, stem, slot, filial)
  week_start — дата пересчёта (main) либо понедельник ISO-недели заявления
               (stream); каждый прогон заново считает всё окно
               pilot_start…as_of и перезаписывает снимок этой даты
  filial='(все)' → ITT / annual_* / overall coverage / path lifts
  filial=<имя>  → coverage + ITT (стратификация) + n_control + path shares
                  + instruments attn; annual_* остаются NULL (сеть)
  slot='stream' → только n_incidents/n_model/n_control/coverage

Synthetic — только в ``local/synthetic/run_fin_effect.py``.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PIPELINE_ROOT = Path(__file__).resolve().parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))
import _bootstrap_path  # noqa: E402, F401

# Monorepo: examples/querulus/src; контур: vendor pipeline/querulus.
_QUERULUS_SRC = _PIPELINE_ROOT.parent.parent / "src"
if _QUERULUS_SRC.is_dir() and str(_QUERULUS_SRC) not in sys.path:
    sys.path.insert(0, str(_QUERULUS_SRC))


from pipeline.db import connect_oisuu  # noqa: E402
from pipeline.settings import Settings, load_settings  # noqa: E402
from pipeline.write_sql import get_engine, write_replace_weeks  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("fin_effect")

FILIAL_ALL = "(все)"  # агрегат «по всей сети» в wide-таблице
# Метки Motor/Grafana: только slot=main, stem по умолчанию «prod».
FIN_EFFECT_STEM = "prod"
FIN_EFFECT_SLOT = "main"
FIN_EFFECT_VITRINA = "[OISUU_report].[dbo].[ВитринаСутяжность]"
FIN_EFFECT_RETRO_HIVE = "models.querulus_train_dataset"
# Авария ручейка 2026-11-25…2026-12-27: весь пул уходил в model, меток
# control (``РезультатПроверки = −100``) в окне нет — на таком окне ITT
# сравнивает model-смесь двух режимов с control досбойного периода.
# Окно убирается из витрины целиком, симметрично по обоим плечам.
# Смена периода — FIN_EFFECT_VITRINA_EXCLUDE_RANGES
# (``ГГГГ-ММ-ДД..ГГГГ-ММ-ДД`` через запятую; пусто = не исключать).
VITRINA_EXCLUDE_RANGES: tuple[tuple[str, str], ...] = (
    ("2026-11-25", "2026-12-27"),
)
_EXCLUDE_RANGES_ENV = "FIN_EFFECT_VITRINA_EXCLUDE_RANGES"
_VITRINA_DATE_COL = "ДатаЗаявления"
# Только колонки контракта/флагов путей: SELECT * по витрине не нужен.
_VITRINA_COLUMNS = (
    "Убыток",
    "НомерИнцидент",
    "Филиал",
    "ДатаЗаявления",
    "ДатаУрегулирования",
    "ТипОбъектаАвтотранспорт",
    "ФормаВозмещения",
    "УбытокСписан_НеПредоставлениеТСнаОсмотр",
    "ВызовМодельСутяжность",
    "Дата вызова модели сутяжности",
    "РезультатПроверки",
    "Сумма рекомендованная к доплате по модели",
    "СуммаОсновногоДолгаЗаявлено",
    "Иные затраты",
    "СуммаКВыплате",
    "ЕМР+20",
    "ПереплатаЕМР+(безКВ)",
    "СуммаПлатежа",
    "СогласованнаяСуммаКВ",
    "Выплата из лимитов директоров филиалов",
    "Заключено соглашение",
    "Cумма выплаты по претензии",
    "Cумма выплат по ФУ",
    "Cумма выплаты по суду",
    "УбытокСтатус",
    "ТипПретензии",
)
_RETRO_CONTRACT_COLUMNS = (
    "FILIAL",
    "TARGET_FREQ_AMOUNT",
    "RECOVEREDMAINDEBT_LAST_INST_SUM",
    "Сумма_взыскано_по_ФУ",
    "Суммы_взыскано_по_иску",
)

PILOT_FILIALS = (
    "Владимирский",
    "Кемеровский",
    "Курский",
    "Магнитогорский",
    "Мурманский",
    "Омский",
    "Пермский",
    "Петропавловск-Камчатский",
    "Уфимский",
    "Ярославский",
)

WIDE_COLS = [
    "week_start",
    "stem",
    "slot",
    "model_label",
    "filial",
    "n_incidents",
    "n_model",
    "n_control",
    "itt",
    "net",
    "coverage",
    "formula_version",
    "annual_window_yult",
    "annual_pilot_current_yult",
    "annual_pilot_full_yult",
    "annual_network_current_yult",
    "annual_network_full_yult",
    "annual_network_full_compliance_yult",
    "agreement_share_control",
    "agreement_share_model",
    "agreement_share_lift_pp",
    "pretension_share_control",
    "pretension_share_model",
    "pretension_share_lift_pp",
    "fu_share_control",
    "fu_share_model",
    "fu_share_lift_pp",
    "court_share_control",
    "court_share_model",
    "court_share_lift_pp",
    "agr_control_pct",
    "agr_model_pct",
    "gap_pp",
]

_PATH_SHARE_COLS = [
    "n_control",
    "agreement_share_control",
    "agreement_share_model",
    "agreement_share_lift_pp",
    "pretension_share_control",
    "pretension_share_model",
    "pretension_share_lift_pp",
    "fu_share_control",
    "fu_share_model",
    "fu_share_lift_pp",
    "court_share_control",
    "court_share_model",
    "court_share_lift_pp",
]

_ATTN_COLS = ["agr_control_pct", "agr_model_pct", "gap_pp"]

_ANNUAL_COLS = (
    "annual_window_yult",
    "annual_pilot_current_yult",
    "annual_pilot_full_yult",
    "annual_network_current_yult",
    "annual_network_full_yult",
    "annual_network_full_compliance_yult",
)


@dataclass(frozen=True)
class FinEffectJob:
    """Один прогон fin_effect по stem в слоте main."""

    monitoring_df: pd.DataFrame
    retro_df: pd.DataFrame
    stem: str
    model_label: str = ""
    pilot_start: str | None = None
    as_of: str | None = None
    retro_as_of: str | None = None


@dataclass(frozen=True)
class FinEffectRunConfig:
    """Параметры запуска из env (stem-ы, пилот, as_of, окна исключения)."""

    stems: tuple[str, ...]
    labels: tuple[str, ...]
    pilot_start: str
    as_of: str | None
    retro_as_of: str | None
    exclude_ranges: tuple[tuple[str, str], ...] = VITRINA_EXCLUDE_RANGES


@dataclass(frozen=True)
class FinEffectComputeResult:
    """Снимок финэффекта + coverage/пути/инструменты по филиалам."""

    snapshot: pd.DataFrame
    coverage_by_filial: pd.DataFrame
    path_shares: pd.DataFrame
    instruments_attention: pd.DataFrame


def _retro_as_of_default() -> str:
    from querulus.fin_effect.excel_monitoring import RETRO_AS_OF_DEFAULT

    return RETRO_AS_OF_DEFAULT


def compute_fin_effect_snapshot(
    job: FinEffectJob, **kwargs: Any
) -> FinEffectComputeResult:
    """Актуальный расчёт за окно pilot_start…as_of на дату пересчёта."""
    from querulus.fin_effect.monitoring_report import FORMULA_VERSION
    from querulus.fin_effect.monitoring_snapshots import (
        PILOT_START_DEFAULT,
        run_weekly_monitoring_series,
    )

    pilot_start = job.pilot_start or PILOT_START_DEFAULT
    as_of = (
        pd.Timestamp(job.as_of).normalize()
        if job.as_of is not None
        else pd.Timestamp.today().normalize()
    )
    retro_as_of = job.retro_as_of or _retro_as_of_default()
    params = {
        "pilot_start": pilot_start,
        "as_of": as_of,
        "retro_as_of": retro_as_of,
        "bootstrap_iterations": 0,
        "bootstrap_compliance_iterations": 0,
        "bootstrap_n_jobs": 1,
        "min_rows": 0,
        "week_ends": [as_of],
    }
    params.update(kwargs)
    logger.info(
        "fin_effect snapshot via querulus || stem=%s || formula=%s "
        "|| pilot_start=%s || as_of=%s || retro_as_of=%s",
        job.stem,
        FORMULA_VERSION,
        pilot_start,
        as_of.date().isoformat(),
        retro_as_of,
    )
    series = run_weekly_monitoring_series(
        job.monitoring_df,
        job.retro_df,
        **params,
    )
    _log_snapshot_status(series.weekly, stem=job.stem)
    label = job.model_label or job.stem
    snapshot = _snapshot_frame(
        series.weekly,
        stem=job.stem,
        model_label=label,
        formula_version=FORMULA_VERSION,
    )
    coverage_filial = series.filial_effects_weekly.rename(
        columns={"n": "n_incidents"}
    ).copy()
    if not coverage_filial.empty:
        coverage_filial["week_start"] = pd.to_datetime(
            coverage_filial["week_end"], errors="coerce"
        ).dt.date
        coverage_filial["stem"] = job.stem
        coverage_filial["slot"] = FIN_EFFECT_SLOT
        coverage_filial["model_label"] = label
        coverage_filial["formula_version"] = FORMULA_VERSION
        coverage_filial["coverage"] = (
            coverage_filial["n_model"] / coverage_filial["n_incidents"]
        ).where(coverage_filial["n_incidents"] > 0)
    paths_src = (
        series.path_shares_weekly
        if not series.path_shares_weekly.empty
        else series.path_shares_latest
    )
    path_shares = _paths_frame(
        paths_src,
        stem=job.stem,
        model_label=label,
        formula_version=FORMULA_VERSION,
    )
    attn_src = (
        series.instruments_attention_weekly
        if not series.instruments_attention_weekly.empty
        else series.instruments_attention_latest
    )
    instruments_attention = _instruments_attn_frame(
        attn_src,
        stem=job.stem,
        model_label=label,
        formula_version=FORMULA_VERSION,
    )
    return FinEffectComputeResult(
        snapshot=snapshot,
        coverage_by_filial=coverage_filial,
        path_shares=path_shares,
        instruments_attention=instruments_attention,
    )


def build_wide_frame(result: FinEffectComputeResult) -> pd.DataFrame:
    """Merge snapshot + filial coverage + paths + attn → one wide table."""
    keys = ["week_start", "stem", "slot", "filial"]
    weekly = result.snapshot.copy()
    if weekly.empty:
        raise RuntimeError("fin_effect snapshot: no ok rows for wide report")
    if "status" in weekly.columns and weekly["status"].ne("ok").any():
        raise RuntimeError("fin_effect snapshot: unsuccessful financial rows")
    for column in ("itt", "net"):
        if (
            column not in weekly
            or not np.isfinite(pd.to_numeric(weekly[column], errors="coerce"))
            .fillna(False)
            .all()
        ):
            raise RuntimeError(
                "fin_effect snapshot: invalid financial placeholder "
                f"({column})"
            )
    weekly["filial"] = FILIAL_ALL
    if "n_control" not in weekly.columns:
        weekly["n_control"] = np.nan
    for col in _ATTN_COLS:
        if col not in weekly.columns:
            weekly[col] = np.nan

    filial = result.coverage_by_filial.copy()
    if not filial.empty:
        for col in (
            "itt",
            "net",
            "n_control",
            *_ANNUAL_COLS,
            *[c for c in _PATH_SHARE_COLS if c != "n_control"],
            *_ATTN_COLS,
        ):
            if col not in filial.columns:
                filial[col] = np.nan
        if "model_label" not in filial.columns and not weekly.empty:
            filial["model_label"] = weekly["model_label"].iloc[0]

    base_parts = [p for p in (weekly, filial) if p is not None and not p.empty]
    if not base_parts:
        return pd.DataFrame(columns=WIDE_COLS)
    wide = pd.concat(base_parts, ignore_index=True)

    paths = result.path_shares.copy()
    if not paths.empty:
        path_keep = keys + [c for c in _PATH_SHARE_COLS if c in paths.columns]
        # also keep n_model from paths if base has NaN for latest snapshot rows
        if "n_model" in paths.columns:
            path_keep = path_keep + ["n_model"]
        path_keep = list(dict.fromkeys(path_keep))
        paths = paths[path_keep]
        wide = wide.merge(paths, on=keys, how="left", suffixes=("", "_path"))
        for col in _PATH_SHARE_COLS:
            pcol = f"{col}_path"
            if pcol in wide.columns:
                wide[col] = wide[col].combine_first(wide[pcol])
                wide = wide.drop(columns=[pcol])
        if "n_model_path" in wide.columns:
            wide["n_model"] = wide["n_model"].combine_first(
                wide["n_model_path"]
            )
            wide = wide.drop(columns=["n_model_path"])

    attn = result.instruments_attention.copy()
    if not attn.empty:
        attn_keep = keys + [c for c in _ATTN_COLS if c in attn.columns]
        attn = attn[attn_keep]
        wide = wide.merge(attn, on=keys, how="left", suffixes=("", "_attn"))
        for col in _ATTN_COLS:
            acol = f"{col}_attn"
            if acol in wide.columns:
                wide[col] = wide[col].combine_first(wide[acol])
                wide = wide.drop(columns=[acol])

    return _finalize_wide(wide)


def _finalize_wide(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if work.empty:
        return pd.DataFrame(columns=WIDE_COLS)
    work["week_start"] = pd.to_datetime(
        work["week_start"], errors="coerce"
    ).dt.date
    work["filial"] = work["filial"].fillna("(пусто)").astype(str)
    if "model_label" not in work.columns:
        work["model_label"] = work["stem"].astype(str)
    if "slot" not in work.columns:
        work["slot"] = FIN_EFFECT_SLOT
    if "formula_version" not in work.columns:
        from querulus.fin_effect.monitoring_report import FORMULA_VERSION

        work["formula_version"] = FORMULA_VERSION
    for col in WIDE_COLS:
        if col not in work.columns:
            work[col] = np.nan
    numeric = [
        c
        for c in WIDE_COLS
        if c
        not in {
            "week_start",
            "stem",
            "slot",
            "model_label",
            "filial",
            "formula_version",
        }
    ]
    for col in numeric:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    return (
        work[WIDE_COLS]
        .sort_values(["week_start", "stem", "filial"])
        .reset_index(drop=True)
    )


def _log_snapshot_status(snapshot: pd.DataFrame, *, stem: str) -> None:
    """Статус снимка: без ok-строки нет данных filial='(все)'."""
    if snapshot.empty or "status" not in snapshot.columns:
        logger.warning(
            "fin_effect snapshot: пустой ряд срезов для stem=%s", stem
        )
        return
    counts = snapshot["status"].value_counts().to_dict()
    logger.info("fin_effect snapshot statuses || stem=%s || %s", stem, counts)
    bad = snapshot.loc[snapshot["status"].ne("ok")]
    if bad.empty:
        return
    tail = bad[["week_end", "status", "n_rows", "reason"]].tail(5)
    logger.warning(
        "fin_effect snapshot: %s из %s срезов не ok "
        "для stem=%s, последние:\\n%s",
        len(bad),
        len(snapshot),
        stem,
        tail.to_string(index=False),
    )


def _snapshot_frame(
    weekly: pd.DataFrame,
    *,
    stem: str,
    model_label: str,
    formula_version: str,
) -> pd.DataFrame:
    if weekly.empty:
        raise RuntimeError(f"fin_effect snapshot: no ok rows for stem={stem}")

    ok = weekly
    if "status" in weekly.columns:
        ok = weekly.loc[weekly["status"].eq("ok")].copy()
    if ok.empty:
        raise RuntimeError(f"fin_effect snapshot: no ok rows for stem={stem}")

    week_col = "week_end" if "week_end" in ok.columns else "snapshot_at"
    n_rows = pd.to_numeric(ok.get("n_rows"), errors="coerce")
    n_model = pd.to_numeric(ok.get("n_model"), errors="coerce")
    itt = pd.to_numeric(ok.get("yult_effect"), errors="coerce")
    annual_window = pd.to_numeric(
        ok.get("annual_window_yult"), errors="coerce"
    )
    coverage = (n_model / n_rows).where(n_rows > 0)

    return pd.DataFrame(
        {
            "week_start": pd.to_datetime(
                ok[week_col], errors="coerce"
            ).dt.date,
            "stem": stem,
            "slot": FIN_EFFECT_SLOT,
            "model_label": model_label,
            "n_incidents": n_rows,
            "itt": itt,
            "net": annual_window,
            "coverage": coverage,
            "formula_version": ok.get("formula_version", formula_version),
            "n_model": n_model,
            "annual_window_yult": annual_window,
            "annual_pilot_current_yult": pd.to_numeric(
                ok.get("annual_pilot_current_yult"), errors="coerce"
            ),
            "annual_pilot_full_yult": pd.to_numeric(
                ok.get("annual_pilot_full_yult"), errors="coerce"
            ),
            "annual_network_current_yult": pd.to_numeric(
                ok.get("annual_network_current_yult"), errors="coerce"
            ),
            "annual_network_full_yult": pd.to_numeric(
                ok.get("annual_network_full_yult"), errors="coerce"
            ),
            "annual_network_full_compliance_yult": pd.to_numeric(
                ok.get("annual_network_full_compliance_yult"), errors="coerce"
            ),
            "agreement_share_control": pd.to_numeric(
                ok.get("agreement_share_control"), errors="coerce"
            ),
            "agreement_share_model": pd.to_numeric(
                ok.get("agreement_share_model"), errors="coerce"
            ),
            "agreement_share_lift_pp": pd.to_numeric(
                ok.get("agreement_share_lift_pp"), errors="coerce"
            ),
            "pretension_share_control": pd.to_numeric(
                ok.get("pretension_share_control"), errors="coerce"
            ),
            "pretension_share_model": pd.to_numeric(
                ok.get("pretension_share_model"), errors="coerce"
            ),
            "pretension_share_lift_pp": pd.to_numeric(
                ok.get("pretension_share_lift_pp"), errors="coerce"
            ),
            "fu_share_control": pd.to_numeric(
                ok.get("fu_share_control"), errors="coerce"
            ),
            "fu_share_model": pd.to_numeric(
                ok.get("fu_share_model"), errors="coerce"
            ),
            "fu_share_lift_pp": pd.to_numeric(
                ok.get("fu_share_lift_pp"), errors="coerce"
            ),
            "court_share_control": pd.to_numeric(
                ok.get("court_share_control"), errors="coerce"
            ),
            "court_share_model": pd.to_numeric(
                ok.get("court_share_model"), errors="coerce"
            ),
            "court_share_lift_pp": pd.to_numeric(
                ok.get("court_share_lift_pp"), errors="coerce"
            ),
        }
    )


def _paths_frame(
    paths: pd.DataFrame,
    *,
    stem: str,
    model_label: str,
    formula_version: str,
) -> pd.DataFrame:
    if paths is None or paths.empty:
        return pd.DataFrame()
    week_col = "week_end" if "week_end" in paths.columns else "week_start"
    out = paths.copy()
    out["week_start"] = pd.to_datetime(out[week_col], errors="coerce").dt.date
    out["stem"] = stem
    out["slot"] = FIN_EFFECT_SLOT
    out["model_label"] = model_label
    out["formula_version"] = formula_version
    out["filial"] = out["filial"].fillna("(пусто)").astype(str)
    for col in _PATH_SHARE_COLS + ["n_model"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _instruments_attn_frame(
    attn: pd.DataFrame,
    *,
    stem: str,
    model_label: str,
    formula_version: str,
) -> pd.DataFrame:
    if attn is None or attn.empty:
        return pd.DataFrame()
    out = attn.copy()
    week_col = "week_end" if "week_end" in out.columns else "week_start"
    out["week_start"] = pd.to_datetime(out[week_col], errors="coerce").dt.date
    out["stem"] = stem
    out["slot"] = FIN_EFFECT_SLOT
    out["model_label"] = model_label
    out["formula_version"] = formula_version
    rename = {
        "share_none_control_pct": "agr_control_pct",
        "share_none_model_pct": "agr_model_pct",
    }
    out = out.rename(
        columns={k: v for k, v in rename.items() if k in out.columns}
    )
    out["filial"] = out["filial"].fillna("(пусто)").astype(str)
    for col in _ATTN_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


# Источники: витрина OISUU + Hive train в качестве ретро.


def _read_table(path: Path) -> pd.DataFrame:
    """csv или parquet по суффиксу."""
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _read_vitrina_table(path: Path) -> pd.DataFrame:
    """Локальная копия витрины: те же колонки, что в SQL-пути."""
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    missing = [col for col in _VITRINA_COLUMNS if col not in df.columns]
    if missing:
        logger.warning(
            "fin_effect monitoring file: нет колонок контракта %s",
            missing,
        )
    else:
        df = df[list(_VITRINA_COLUMNS)].copy()
    return df


def _format_exclude_ranges(ranges: tuple[tuple[str, str], ...]) -> str:
    """Окна одной строкой для логов."""
    return " ".join(f"{start}..{stop}" for start, stop in ranges) or "нет"


def _parse_exclude_ranges(raw: str | None) -> tuple[tuple[str, str], ...]:
    """``2026-11-25..2026-12-27,2027-01-01..2027-01-05`` → пары дат.

    ``None`` (переменная не задана) — дефолт ``VITRINA_EXCLUDE_RANGES``,
    пустая строка — ничего не исключать. Формат строго ГГГГ-ММ-ДД: ``01.02``
    pandas трактовал бы то как февраль, то как январь.
    """
    if raw is None:
        return VITRINA_EXCLUDE_RANGES
    ranges: list[tuple[str, str]] = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        bounds = [value.strip() for value in chunk.split("..")]
        if len(bounds) != 2:
            raise ValueError(
                f"{_EXCLUDE_RANGES_ENV}: нужно 'ГГГГ-ММ-ДД..ГГГГ-ММ-ДД', "
                f"получено {chunk!r}"
            )
        days = [
            pd.to_datetime(value, format="%Y-%m-%d", errors="coerce")
            for value in bounds
        ]
        for value, day in zip(bounds, days, strict=True):
            if pd.isna(day):
                raise ValueError(
                    f"{_EXCLUDE_RANGES_ENV}: дата {value!r} не ГГГГ-ММ-ДД"
                )
        if days[0] > days[1]:
            raise ValueError(
                f"{_EXCLUDE_RANGES_ENV}: начало позже конца ({chunk!r})"
            )
        ranges.append((f"{days[0]:%Y-%m-%d}", f"{days[1]:%Y-%m-%d}"))
    return tuple(ranges)


def _exclude_vitrina_periods(
    df: pd.DataFrame,
    ranges: tuple[tuple[str, str], ...],
    *,
    source: str,
) -> pd.DataFrame:
    """Убрать заявления из окон сбоя — по дате заявления, оба плеча сразу."""
    if not ranges or df.empty:
        return df
    if _VITRINA_DATE_COL not in df.columns:
        logger.warning(
            "fin_effect exclusion skipped: нет [%s] || source=%s || ranges=%s",
            _VITRINA_DATE_COL,
            source,
            _format_exclude_ranges(ranges),
        )
        return df
    days = pd.to_datetime(
        df[_VITRINA_DATE_COL], errors="coerce"
    ).dt.normalize()
    keep = pd.Series(True, index=df.index)
    hits: list[str] = []
    for start, stop in ranges:
        inside = days.between(
            pd.Timestamp(start), pd.Timestamp(stop), inclusive="both"
        )
        hits.append(f"{start}..{stop}:-{int(inside.sum())}")
        keep = keep & ~inside
    out = df.loc[keep].copy()
    logger.info(
        "fin_effect monitoring exclusion || source=%s || rows %s → %s || %s",
        source,
        len(df),
        len(out),
        " ".join(hits),
    )
    return out


def _finalize_monitoring_vitrina(
    df: pd.DataFrame,
    *,
    source: str,
    start: str,
    exclude_ranges: tuple[tuple[str, str], ...],
) -> pd.DataFrame:
    """Один постпроцессинг для SQL- и file-пути витрины сутяжности."""
    out = df
    date_col = _VITRINA_DATE_COL
    if date_col in out.columns:
        dates = pd.to_datetime(out[date_col], errors="coerce")
        n_before = len(out)
        out = out.loc[dates >= pd.Timestamp(start)].copy()
        logger.info(
            "fin_effect monitoring period filter || source=%s || since=%s "
            "|| rows %s → %s",
            source,
            start,
            n_before,
            len(out),
        )
    else:
        logger.warning(
            "fin_effect monitoring: нет [%s] — фильтр пилота не применён",
            date_col,
        )
    out = _exclude_vitrina_periods(out, exclude_ranges, source=source)
    try:
        from querulus.fin_effect.excel_explore import (
            enrich_incident_path_flags,
        )

        out = enrich_incident_path_flags(out)
    except Exception as exc:  # noqa: BLE001 — на контуре без querulus src не валим весь шаг
        logger.warning("enrich_incident_path_flags skipped: %s", exc)
    logger.info(
        "fin_effect monitoring ← %s || since=%s || rows=%s || shape=%s",
        source,
        start,
        len(out),
        tuple(out.shape),
    )
    return out


def _main_hive_table() -> str:
    """Ретро — train dataset с суммовыми/ПСР-колонками."""
    override = os.environ.get("FIN_EFFECT_RETRO_HIVE", "").strip()
    if override:
        return override
    return FIN_EFFECT_RETRO_HIVE


def _retro_hive_sql(table: str) -> str:
    """Последняя партиция train dataset: MAX(data_date)."""
    return (
        f"SELECT * FROM {table} "
        f"WHERE data_date = (SELECT MAX(data_date) FROM {table})"
    )


def _load_retro(settings: Settings) -> pd.DataFrame:
    """Ретро: файл (override) или последняя партиция train dataset из Hive."""
    if settings.fin_effect_retro_path:
        df = _read_table(Path(settings.fin_effect_retro_path))
        logger.info(
            "fin_effect retro ← file %s || rows=%s",
            settings.fin_effect_retro_path,
            len(df),
        )
        return df

    from pipeline.hadoop_extractor import HadoopExtractor

    hive = _main_hive_table()
    logger.info("fin_effect retro ← Hive %s (last data_date)", hive)
    df = HadoopExtractor(
        sql_query=_retro_hive_sql(hive),
        app_name="querulus_fin_effect",
    ).extract_dataset()
    missing = [c for c in _RETRO_CONTRACT_COLUMNS if c not in df.columns]
    if missing:
        logger.warning(
            "fin_effect retro: нет колонок контракта %s — "
            "недельные срезы упадут",
            missing,
        )
    logger.info(
        "fin_effect retro loaded || table=%s || shape=%s",
        hive,
        tuple(df.shape),
    )
    return df


def _pilot_start_default() -> str:
    from querulus.fin_effect.monitoring_snapshots import PILOT_START_DEFAULT

    return PILOT_START_DEFAULT


def _read_run_config() -> FinEffectRunConfig:
    """Env-параметры запуска (без чтения источников)."""
    stems_raw = os.environ.get("FIN_EFFECT_STEMS", "").strip()
    stems = (
        tuple(s.strip() for s in stems_raw.split(",") if s.strip())
        if stems_raw
        else (FIN_EFFECT_STEM,)
    )
    labels_raw = os.environ.get("FIN_EFFECT_MODEL_LABELS", "").strip()
    labels = (
        tuple(x.strip() for x in labels_raw.split(",")) if labels_raw else ()
    )
    pilot_start = (
        os.environ.get("FIN_EFFECT_PILOT_START") or _pilot_start_default()
    )
    retro_as_of = (
        os.environ.get("FIN_EFFECT_RETRO_AS_OF") or _retro_as_of_default()
    )
    return FinEffectRunConfig(
        stems=stems,
        labels=labels,
        pilot_start=pilot_start,
        as_of=os.environ.get("FIN_EFFECT_AS_OF") or None,
        retro_as_of=retro_as_of,
        exclude_ranges=_parse_exclude_ranges(
            os.environ.get(_EXCLUDE_RANGES_ENV)
        ),
    )


def _load_monitoring_vitrina(
    settings: Settings,
    *,
    pilot_start: str | None = None,
    exclude_ranges: tuple[tuple[str, str], ...] = VITRINA_EXCLUDE_RANGES,
) -> pd.DataFrame:
    """Витрина сутяжности из OISUU (не SPR-логи).

    FIN_EFFECT_MONITORING_PATH — локальная копия csv/parquet для поиска
    ошибок. Она проходит тот же фильтр по ДатаЗаявления, окна исключения,
    проекцию колонок контракта и enrich_incident_path_flags, что и SQL-путь.
    """
    start = pilot_start or _pilot_start_default()
    if settings.fin_effect_monitoring_path:
        path = Path(settings.fin_effect_monitoring_path)
        df = _read_vitrina_table(path)
        return _finalize_monitoring_vitrina(
            df,
            source=f"file {path}",
            start=start,
            exclude_ranges=exclude_ranges,
        )

    columns = ", ".join(f"[{col}]" for col in _VITRINA_COLUMNS)
    sql = (
        f"SELECT {columns} FROM {FIN_EFFECT_VITRINA} "
        f"WHERE [ДатаЗаявления] >= ?"
    )
    conn = connect_oisuu(settings)
    try:
        df = pd.read_sql(sql, conn, params=[start])
    finally:
        conn.close()
    return _finalize_monitoring_vitrina(
        df,
        source=f"OISUU {FIN_EFFECT_VITRINA}",
        start=start,
        exclude_ranges=exclude_ranges,
    )


def load_fin_effect_jobs(
    settings: Settings, *, config: FinEffectRunConfig | None = None
) -> list[FinEffectJob]:
    """Собрать jobs: одна витрина × список stem (история смен main).

    Слот всегда main. По умолчанию используется FIN_EFFECT_STEM;
    опционально ``FIN_EFFECT_STEMS`` (csv) для истории смен.
    Retro: Hive train main (как datadrift) или ``FIN_EFFECT_RETRO_PATH``.
    """
    if config is None:
        config = _read_run_config()
    monitoring = _load_monitoring_vitrina(
        settings,
        pilot_start=config.pilot_start,
        exclude_ranges=config.exclude_ranges,
    )
    retro = _load_retro(settings)
    jobs: list[FinEffectJob] = []
    for i, stem in enumerate(config.stems):
        label = (
            config.labels[i]
            if i < len(config.labels) and config.labels[i]
            else stem
        )
        jobs.append(
            FinEffectJob(
                monitoring_df=monitoring.copy(),
                retro_df=retro.copy(),
                stem=stem,
                model_label=label,
                pilot_start=config.pilot_start,
                as_of=config.as_of,
                retro_as_of=config.retro_as_of,
            )
        )
    return jobs


def _run_stream_check_guarded(
    settings: Settings, engine, config: FinEffectRunConfig
) -> None:
    """Проверка ручейка — best-effort: её падение не трогает финэффект.

    Импорт ленивый: ``stream_check`` читает этот модуль, цикличный импорт на
    уровне модулей ломает запуск шага.
    """
    try:
        from pipeline.stream_check import run_stream_check

        run_stream_check(settings, engine=engine, since=config.pilot_start)
    except Exception:
        logger.exception("stream check FAILED — расчёт финэффекта не тронут")


def main() -> int:
    """Точка входа: пересчёт всего окна → снимок на дату пересчёта."""
    settings = load_settings()
    logger.info(
        "fin_effect ← OISUU vittrina + Hive/file retro → %s.%s",
        settings.schema,
        settings.table_fin_effect,
    )
    config = _read_run_config()
    engine = get_engine(settings.grafana_sqlalchemy_url)
    # До расчёта: без control-плеча финэффект падает («Нет филиалов с model
    # и control»), а сигнал о вставшем ручейке терять нельзя.
    _run_stream_check_guarded(settings, engine, config)
    jobs = load_fin_effect_jobs(settings, config=config)
    frames: list[pd.DataFrame] = []
    for job in jobs:
        result = compute_fin_effect_snapshot(job)
        frames.append(build_wide_frame(result))
    wide = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=WIDE_COLS)
    )
    wide = _finalize_wide(wide)
    if wide.empty:
        raise RuntimeError("Empty fin_effect snapshot: no ok rows")

    # Снимок пересчитывается за всё окно; повторный прогон в ту же дату
    # перезаписывает строки этой даты, прошлые даты не трогаем.
    n = write_replace_weeks(
        wide,
        engine=engine,
        table=settings.table_fin_effect,
        schema=settings.schema,
        key_cols=["stem", "slot", "filial"],
        week_col="week_start",
    )
    formula = str(wide["formula_version"].iloc[0])
    n_all = int((wide["filial"] == FILIAL_ALL).sum())
    n_fil = int((wide["filial"] != FILIAL_ALL).sum())
    logger.info(
        "fin_effect done || rows=%s || filial=(все):%s other:%s || formula=%s "
        "|| as_of=%s || retro_as_of=%s || exclude=%s",
        n,
        n_all,
        n_fil,
        formula,
        wide["week_start"].max(),
        config.retro_as_of,
        _format_exclude_ranges(config.exclude_ranges),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
