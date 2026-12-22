"""Единая ITT-оценка финансового эффекта по витрине мониторинга."""

from __future__ import annotations

import logging
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

import concurrent.futures
import os

from querulus.fin_effect.excel_explore import (
    ALLOWED_REFUND_FORM_NEEDLES,
    INCIDENT_PSR_COURT_COL,
    INCIDENT_PSR_FU_COL,
    INCIDENT_PSR_PRETENSION_COL,
    INCIDENT_PSR_TOTAL_COL,
    PRIMARY_LOSS_COLUMN,
    VITRINA_TABLE_DEFAULT,
    _to_numeric,
    analytics_structural_mask,
    load_monitoring_frame,
    refund_form_mask,
    repair_form_mask,
    resolve_column,
)
from querulus.fin_effect.excel_synthetic import build_synthetic_claims_excel
from querulus.fin_effect.monitoring_analytics import (
    agreement_mask,
    shares_as_percent,
)

LOGGER = logging.getLogger(__name__)
FU_FEE_DEFAULT = 100_000.0
COURT_FEE_DEFAULT = 15_000.0
RETRO_AS_OF_DEFAULT = "2025-06-30"
RESULT_OUT_OF_MODEL = -100
RESULT_ELIGIBLE = (0, 1, RESULT_OUT_OF_MODEL)
# Правила схлопывания из «Как группировать инцидент.xlsx».
KEEP_FIRST_COLUMNS = (
    "ЗонаУрегулирования",
    "Филиал",
    "ДатаЗаявления",
    "ДатаСобытия",
    "ДатаУрегулирования",
    "Процесс",
    "Тип заявителя",
    "ВозрастЗаявителя",
    "СпособПолученияЗаявления",
    "ОформленоГИБДД",
    "ТипОбъектаАвтотранспорт",
    "Категория ТС потерпевшего",
    "Тип владельца транспортного средства",
    "Возраст ТС потерпевшего",
    "УбытокСтатус",
)
MODE_COLUMNS = ("ТипПретензии",)
AGREEMENT_FLAG_COLUMNS = (
    "Заключено соглашение",
    "Был ли учет соглашения",
    "ВызовМодельСогласен",
    "Учет соглашения",
)
AGREEMENT_REFUND_NEEDLES = ("соглашен",)
MAX_FLAG_COLUMNS = (
    "Заключено соглашение",
    "Был ли учет соглашения",
    "ВызовМодельСогласен",
    "Учет соглашения",
    "УбытокСписан_НеПредоставлениеТСнаОсмотр",
    "Убыток списан (непредоставление ТС на осмотр)",
)
LAST_APPLICATION_AMOUNT_COLUMNS = (
    "СуммаРемонтаБезУчётаИзноса",
    "Сумма ремонта без учета износа",
    "СтоимостьСУчетомИзноса",
    "Стоимость с учетом износа",
)
MINIMIZATION_COLUMNS = ("ИтоговыйПроцентМинимизации",)
# Служебная колонка: маска «Первичный» считается один раз на фрейм.
_PRIMARY_ROW_COL = "_row_primary"
# Служебная колонка: убыток с тем же номером, что инцидент (первичный убыток
# инцидента). Соглашение/форма/«Иные затраты» берутся только с него.
_PRIMARY_LOSS_COL = PRIMARY_LOSS_COLUMN
# Классы рычагов доплаты при соглашении (взаимоисключающие).
INSTRUMENT_MODEL = "модель"
INSTRUMENT_MODEL_RULES = "модель + правила"
INSTRUMENT_RULES = "правила"
INSTRUMENT_NONE = "без инструментов"
INSTRUMENT_NO_AGREEMENT = "без соглашения"
INSTRUMENT_REPAIR = "ремонт"
INSTRUMENT_CLASS_ORDER: tuple[str, ...] = (
    INSTRUMENT_MODEL,
    INSTRUMENT_MODEL_RULES,
    INSTRUMENT_RULES,
    INSTRUMENT_NONE,
)
# Доли от всех инцидентов: классы соглашений, ремонт и «без соглашения».
INSTRUMENT_SHARE_ORDER: tuple[str, ...] = (
    *INSTRUMENT_CLASS_ORDER,
    INSTRUMENT_REPAIR,
    INSTRUMENT_NO_AGREEMENT,
)
WRITEOFF_REFUND_NEEDLES = ("списан",)
# NPV-окно для lifetime-хвоста ПСР (калибровка ultimate + дисконт до ~3 лет)
ULTIMATE_HORIZON_DAYS = 1095
HORIZON_SPECS: tuple[tuple[str, int], ...] = (("ult", ULTIMATE_HORIZON_DAYS),)
HORIZONS = tuple(days for _, days in HORIZON_SPECS)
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

LOSS_CANDIDATES = ("Убыток", "LOSS_NUMBER", "LossNumber")
INCIDENT_CANDIDATES = (
    "НомерИнцидент",
    "НомерИнцидента",
    "INCIDENT_NUMBER",
)
RETRO_DATE_CANDIDATES = (
    "PAYMENT_ORDER_DATE_TIME",
    "INCOMING_CLAIM_GET_DATE",
    "INCOMING_CLAIM_GET_DATE_1",
    "LOSS_DATE",
)
RETRO_FILIAL_CANDIDATES = ("FILIAL", "Филиал")
PSR_AMOUNT_CANDIDATES = {
    "pretension": (
        "Cумма выплаты по претензии",
        "Сумма выплаты по претензии",
        "TARGET_FREQ_PRET_AMOUNT",
    ),
    "fu": (
        "Cумма выплат по ФУ",
        "Сумма выплат по ФУ",
        "Сумма_взыскано_по_ФУ",
    ),
    "court": (
        "Cумма выплаты по суду",
        "Сумма выплаты по суду",
        "Суммы_взыскано_по_иску",
    ),
}
# Уже инцидентные суммы (одинаковы на всех строках) — при схлопе max, не sum.
_INCIDENT_LEVEL_AMOUNT_COLS = frozenset(
    {
        INCIDENT_PSR_PRETENSION_COL,
        INCIDENT_PSR_FU_COL,
        INCIDENT_PSR_COURT_COL,
        INCIDENT_PSR_TOTAL_COL,
    }
)


@dataclass(frozen=True)
class GroupRetroPriors:
    """Терминальные коэффициенты ПСР для одной группы филиалов."""

    group: str
    filials: tuple[str, ...]
    n_rows: int
    n_positive: int
    n_positive_with_od: int
    p_ultimate: float
    k_ultimate: float
    mean_positive_psr: float
    mean_psr_all: float
    p_fu_given_psr: float
    p_court_given_psr: float
    fu_fee: float = FU_FEE_DEFAULT
    court_fee: float = COURT_FEE_DEFAULT

    @property
    def expected_fee(self) -> float:
        """Средние организационные расходы ФУ/суда на один ПСР."""
        return (
            self.p_fu_given_psr * self.fu_fee
            + self.p_court_given_psr * self.court_fee
        )

    def as_row(self) -> dict[str, Any]:
        """Представить коэффициенты строкой отчёта."""
        return {
            "group": self.group,
            "n_filials": len(self.filials),
            "filials": ", ".join(self.filials)
            if self.group == "pilot"
            else "all other",
            "n_rows": self.n_rows,
            "n_positive": self.n_positive,
            "n_positive_with_od": self.n_positive_with_od,
            "n_positive_without_retro_od": (
                self.n_positive - self.n_positive_with_od
            ),
            "p_U": self.p_ultimate,
            "k_U": self.k_ultimate,
            "m_U": self.mean_positive_psr,
            "mean_PSR_all": self.mean_psr_all,
            "p_FU_given_PSR": self.p_fu_given_psr,
            "p_court_given_PSR": self.p_court_given_psr,
            "e_U": self.expected_fee,
        }


@dataclass(frozen=True)
class TerminalRetroPriors:
    """Терминальные priors пилотных и непилотных филиалов."""

    pilot: GroupRetroPriors
    nonpilot: GroupRetroPriors
    date_column: str | None
    window_start: str | None
    window_end: str | None
    lookback_years: float | None

    def table(self) -> pd.DataFrame:
        """Таблица коэффициентов для HTML."""
        return pd.DataFrame([self.pilot.as_row(), self.nonpilot.as_row()])


@dataclass
class MonitoringEffectResult:
    """Все результаты единой методики для HTML-отчёта."""

    frame: pd.DataFrame
    priors: TerminalRetroPriors
    effect_summary: pd.DataFrame
    group_summary: pd.DataFrame
    filial_effects: pd.DataFrame
    compliance_a: pd.DataFrame
    compliance_b: pd.DataFrame
    sensitivity: pd.DataFrame
    annual_summary: pd.DataFrame
    seasonality: pd.DataFrame
    data_quality: pd.DataFrame
    path_shares: pd.DataFrame
    filial_path_shares: pd.DataFrame
    attention_filials: pd.DataFrame
    recommended_extra_summary: pd.DataFrame
    payment_descriptives: pd.DataFrame
    sample_size_guidance: pd.DataFrame
    agreement_funnel: pd.DataFrame
    agreement_funnel_money: pd.DataFrame
    agreement_instruments: pd.DataFrame
    agreement_instruments_money: pd.DataFrame
    agreement_instruments_by_filial: pd.DataFrame
    agreement_instruments_attention: pd.DataFrame
    contract: dict[str, str]
    t_calc: pd.Timestamp
    discount_rate: float
    residual_share: float
    bootstrap_iterations: int
    bootstrap_compliance_iterations: int
    bootstrap_samples: pd.DataFrame = field(default_factory=pd.DataFrame)
    bootstrap_compliance_samples: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )
    warnings: list[str] = field(default_factory=list)


@dataclass
class AgreementInstrumentsResult:
    """Быстрый расчёт соглашений × рычаги (без ITT / bootstrap / ретро)."""

    frame: pd.DataFrame
    agreement_instruments: pd.DataFrame
    agreement_instruments_money: pd.DataFrame
    agreement_instruments_by_filial: pd.DataFrame
    agreement_instruments_attention: pd.DataFrame
    contract: dict[str, str]
    t_calc: pd.Timestamp
    warnings: list[str] = field(default_factory=list)


def format_money(value: float) -> str:
    """Форматировать сумму без научной нотации."""
    return f"{float(value):,.2f}".replace(",", " ")


def _first_existing(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    return next((name for name in names if name in df.columns), None)


def _required_existing(
    df: pd.DataFrame,
    names: Iterable[str],
    label: str,
) -> str:
    column = _first_existing(df, names)
    if column is None:
        raise KeyError(
            f"Не найдена колонка {label}. Проверены: {tuple(names)}"
        )
    return column


def _required_alias(df: pd.DataFrame, alias: str, label: str) -> str:
    column = resolve_column(df, alias)
    if column is None:
        raise KeyError(f"Не найдена колонка {label} (alias={alias})")
    return column


def _normalized_id_key(series: pd.Series) -> pd.Series:
    """Сравнимый ключ ID: без пробелов, хвоста ``.0`` и ведущих нулей."""
    text = series.astype("string").str.strip()
    text = text.str.replace(r"\.0$", "", regex=True)
    text = text.str.replace(r"^0+(?=\d)", "", regex=True)
    return text


def _same_number_mask(
    group: pd.DataFrame, *, incident_col: str, loss_col: str
) -> pd.Series:
    """Убыток с тем же номером, что и инцидент (после нормализации)."""
    if incident_col not in group.columns or loss_col not in group.columns:
        return pd.Series(False, index=group.index)
    incident_key = _normalized_id_key(group[incident_col])
    loss_key = _normalized_id_key(group[loss_col])
    valid = incident_key.notna() & incident_key.ne("")
    return loss_key.eq(incident_key) & valid


def _series_mode(series: pd.Series) -> Any:
    """Мода; при ничьей — первое из самых частых значений."""
    clean = series.dropna()
    if clean.empty:
        return np.nan
    if pd.api.types.is_string_dtype(clean) or clean.dtype == object:
        text = clean.astype("string").str.strip()
        text = text[text.notna() & text.ne("") & text.str.casefold().ne("nan")]
        if text.empty:
            return np.nan
        return text.value_counts().index[0]
    return clean.value_counts().index[0]


def _is_writeoff_refund(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.casefold()
    mask = pd.Series(False, index=series.index)
    for needle in WRITEOFF_REFUND_NEEDLES:
        mask = mask | text.str.contains(needle, na=False)
    return mask


def _is_allowed_refund(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.casefold()
    mask = pd.Series(False, index=series.index)
    for needle in ALLOWED_REFUND_FORM_NEEDLES:
        mask = mask | text.str.contains(needle, na=False)
    return mask


def _numeric_max(series: pd.Series) -> float:
    num = _to_numeric(series).dropna()
    return float(num.max()) if not num.empty else np.nan


def _numeric_max_scope(
    series: pd.Series, primary_mask: pd.Series | None
) -> float:
    if primary_mask is not None and primary_mask.any():
        return _numeric_max(series.loc[primary_mask])
    return _numeric_max(series)


def _last_numeric(series: pd.Series) -> float:
    num = _to_numeric(series).dropna()
    return float(num.iloc[-1]) if not num.empty else np.nan


def _first_non_empty(series: pd.Series) -> Any:
    vals = series.dropna().astype("string").str.strip()
    vals = vals[vals.ne("") & vals.str.casefold().ne("nan")]
    return vals.iloc[0] if not vals.empty else np.nan


def _preferred_status(
    series: pd.Series, primary_mask: pd.Series | None
) -> Any:
    """«УбытокСтатус — берём первичный»; иначе первая строка."""
    if primary_mask is not None and primary_mask.any():
        return series[primary_mask].iloc[0]
    return series.iloc[0]


def _primary_status_mask(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.casefold()
    return text.str.contains("первичн", na=False)


def _sum_primary(series: pd.Series, primary_mask: pd.Series | None) -> float:
    """SUM только по строкам «Первичный»; без колонки статуса — по всем."""
    if primary_mask is not None:
        series = series.loc[primary_mask]
    if pd.api.types.is_numeric_dtype(series):
        return float(series.sum(min_count=1))
    num = _to_numeric(series).dropna()
    return float(num.sum()) if not num.empty else np.nan


def _numeric_sum_columns(df: pd.DataFrame, *, excluded: set[str]) -> set[str]:
    """Колонки, которые схлопываются суммой (тип проверяется один раз)."""
    numeric: set[str] = set()
    for column in df.columns:
        if column in excluded:
            continue
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            if not pd.api.types.is_bool_dtype(series):
                numeric.add(column)
            continue
        num = pd.to_numeric(series, errors="coerce")
        if num.notna().any() and num.notna().mean() >= 0.8:
            numeric.add(column)
    return numeric


def _amount_sums_by_group(
    df: pd.DataFrame,
    *,
    group_ids: pd.Series,
    columns: set[str],
    primary_mask: pd.Series | None,
) -> pd.DataFrame:
    """Σ денежных колонок по группам одним groupby вместо цикла по колонкам."""
    if not columns:
        return pd.DataFrame()
    frame = pd.DataFrame(
        {column: _to_numeric(df[column]) for column in columns},
        index=df.index,
    )
    if primary_mask is not None:
        frame = frame.where(primary_mask, np.nan)
    return frame.groupby(group_ids, sort=False).sum(min_count=1)


def _called_mask(
    group: pd.DataFrame,
    *,
    result_col: str,
    call_col: str | None,
    call_date_col: str | None,
) -> pd.Series:
    mask = pd.Series(False, index=group.index)
    if call_col is not None and call_col in group.columns:
        mask = mask | _to_numeric(group[call_col]).fillna(0).gt(0)
    if call_date_col is not None and call_date_col in group.columns:
        dates = pd.to_datetime(group[call_date_col], errors="coerce")
        mask = mask | dates.notna()
    if result_col in group.columns:
        mask = mask | _to_numeric(group[result_col]).notna()
    return mask


def _model_decision_index(
    group: pd.DataFrame,
    *,
    result_col: str,
    call_col: str | None,
    call_date_col: str | None,
) -> Any | None:
    """Строка с решением модели: у убытка оно одно (первый вызов)."""
    called = _called_mask(
        group,
        result_col=result_col,
        call_col=call_col,
        call_date_col=call_date_col,
    )
    if not called.any():
        return None
    subset = group.loc[called]
    if call_date_col is not None and call_date_col in subset.columns:
        dates = pd.to_datetime(subset[call_date_col], errors="coerce")
        if dates.notna().any():
            return dates.idxmin()
    return subset.index[0]


def _loss_order(
    group: pd.DataFrame,
    *,
    incident_col: str,
    application_col: str | None,
    loss_col: str,
) -> pd.Index:
    """Порядок убытков: одноимённый убыток, затем ДатаЗаявления/номер."""
    if len(group) <= 1:
        return group.index
    if application_col is not None and application_col in group.columns:
        dates = pd.to_datetime(group[application_col], errors="coerce")
    else:
        dates = pd.Series(pd.NaT, index=group.index)
    losses = group[loss_col].astype("string").fillna("")
    same_number = _same_number_mask(
        group, incident_col=incident_col, loss_col=loss_col
    )
    order = pd.DataFrame(
        {
            "s": (~same_number).astype(int),
            "d": dates,
            "l": losses,
        },
        index=group.index,
    )
    return order.sort_values(
        ["s", "d", "l"], na_position="last", kind="stable"
    ).index


def _first_called_loss_index(
    group: pd.DataFrame,
    *,
    incident_col: str,
    called: pd.Series,
    application_col: str | None,
    loss_col: str,
) -> Any:
    """Одноимённый убыток, иначе первый по ДатаЗаявления с вызовом."""
    order = _loss_order(
        group,
        incident_col=incident_col,
        application_col=application_col,
        loss_col=loss_col,
    )
    for idx in order:
        if bool(called.loc[idx]):
            return idx
    return order[0]


def _value_at_last_loss_date(
    group: pd.DataFrame, column: str, application_col: str | None
) -> Any:
    """«Последняя по дате убытка сумма»: убыток с максимальной датой."""
    if application_col is not None and application_col in group.columns:
        dates = pd.to_datetime(group[application_col], errors="coerce")
        if dates.notna().any():
            last = group.loc[dates.eq(dates.max()), column]
            num = _to_numeric(last).dropna()
            if not num.empty:
                return float(num.iloc[-1])
            raw = last.dropna()
            return raw.iloc[-1] if not raw.empty else np.nan
    num = _to_numeric(group[column]).dropna()
    return float(num.iloc[-1]) if not num.empty else np.nan


def _aggregate_loss_row(
    group: pd.DataFrame,
    *,
    loss_key: Any,
    incident_col: str,
    loss_col: str,
    result_col: str,
    call_col: str | None,
    call_date_col: str | None,
    application_col: str | None,
    amount_cols: set[str] | None = None,
    numeric_cols: set[str] | None = None,
    status_col: str | None = None,
    recommended_col: str | None = None,
    psr_amount_cols: set[str] | None = None,
    refund_col: str | None = None,
) -> pd.Series:
    """Одна строка на убыток: суммы по строкам, атрибуты — keep first.

    Решение модели (Result, флаг, дата, рекомендованная сумма) берётся
    как есть из строки первого вызова. Обычные денежные колонки
    суммируются только по статусу «Первичный», ПСР — по всем строкам.
    Соглашение учитывается только на первичной стадии убытка.
    """
    model_idx = _model_decision_index(
        group,
        result_col=result_col,
        call_col=call_col,
        call_date_col=call_date_col,
    )
    primary_mask = (
        group[_PRIMARY_ROW_COL] if _PRIMARY_ROW_COL in group.columns else None
    )
    out: dict[str, Any] = {}
    for column in group.columns:
        if column == _PRIMARY_ROW_COL:
            continue
        series = group[column]
        if column == loss_col:
            out[column] = loss_key
        elif column == incident_col:
            out[column] = _first_non_empty(series)
        elif call_date_col is not None and column == call_date_col:
            dates = pd.to_datetime(series, errors="coerce")
            out[column] = dates.min() if dates.notna().any() else pd.NaT
        elif column == result_col:
            out[column] = (
                group.loc[model_idx, column]
                if model_idx is not None
                else np.nan
            )
        elif call_col is not None and column == call_col:
            if model_idx is not None:
                value = group.loc[model_idx, column]
                out[column] = (
                    value if not pd.isna(value) else _numeric_max(series)
                )
            else:
                out[column] = _numeric_max(series)
        elif recommended_col is not None and column == recommended_col:
            out[column] = (
                group.loc[model_idx, column]
                if model_idx is not None
                else np.nan
            )
        elif column in LAST_APPLICATION_AMOUNT_COLUMNS:
            out[column] = _value_at_last_loss_date(
                group, column, application_col
            )
        elif column in MINIMIZATION_COLUMNS:
            out[column] = _last_numeric(series)
        elif refund_col is not None and column == refund_col:
            out[column] = _preferred_status(series, primary_mask)
        elif column in AGREEMENT_FLAG_COLUMNS:
            out[column] = _numeric_max_scope(series, primary_mask)
        elif column in MAX_FLAG_COLUMNS:
            out[column] = _numeric_max(series)
        elif status_col is not None and column == status_col:
            out[column] = _preferred_status(series, primary_mask)
        elif column in KEEP_FIRST_COLUMNS:
            out[column] = series.iloc[0]
        elif column in MODE_COLUMNS:
            out[column] = _series_mode(series)
        elif column in _INCIDENT_LEVEL_AMOUNT_COLS:
            out[column] = _numeric_max(series)
        elif amount_cols and column in amount_cols:
            if psr_amount_cols and column in psr_amount_cols:
                out[column] = _to_numeric(series).sum(min_count=1)
            else:
                out[column] = _sum_primary(series, primary_mask)
        elif numeric_cols and column in numeric_cols:
            out[column] = _sum_primary(series, primary_mask)
        elif pd.api.types.is_datetime64_any_dtype(series):
            out[column] = series.iloc[0]
        elif pd.api.types.is_bool_dtype(series):
            out[column] = bool(series.fillna(False).any())
        else:
            out[column] = series.iloc[0]
    return pd.Series(out)


def aggregate_monitoring_by_loss(
    df: pd.DataFrame,
    *,
    loss_col: str,
    incident_col: str,
    result_col: str,
    call_col: str | None,
    call_date_col: str | None,
    application_col: str | None,
    amount_cols: set[str] | None = None,
    status_col: str | None = None,
    recommended_col: str | None = None,
    psr_amount_cols: set[str] | None = None,
    refund_col: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Свернуть строки до одного убытка по правилам Excel.

    Сначала суммы по строкам одного убытка, затем keep first по атрибутам
    (сортировка по номеру убытка). Возвращает (frame, число убранных строк).
    """
    if loss_col not in df.columns:
        raise KeyError(f"Нет колонки убытка: {loss_col}")
    n_before = len(df)
    work = df.reset_index(drop=True)
    if work.empty:
        return work, 0
    work = work.sort_values(
        loss_col, key=lambda s: s.astype("string"), kind="stable"
    ).reset_index(drop=True)
    if status_col is not None and status_col in work.columns:
        work[_PRIMARY_ROW_COL] = _primary_status_mask(work[status_col])
    excluded = {
        loss_col,
        incident_col,
        result_col,
        _PRIMARY_ROW_COL,
        *KEEP_FIRST_COLUMNS,
        *MODE_COLUMNS,
        *MAX_FLAG_COLUMNS,
        *LAST_APPLICATION_AMOUNT_COLUMNS,
        *MINIMIZATION_COLUMNS,
        *_INCIDENT_LEVEL_AMOUNT_COLS,
        *(amount_cols or set()),
        *(psr_amount_cols or set()),
    }
    excluded.update(
        col
        for col in (
            call_col,
            call_date_col,
            application_col,
            status_col,
            recommended_col,
            refund_col,
        )
        if col is not None
    )
    numeric_cols = _numeric_sum_columns(work, excluded=excluded)
    psr_cols = set(psr_amount_cols or ())
    sum_cols = (
        (numeric_cols | set(amount_cols or ()))
        - psr_cols
        - set(_INCIDENT_LEVEL_AMOUNT_COLS)
    )
    group_ids = work.groupby(loss_col, sort=False, dropna=False).ngroup()
    mask = work[_PRIMARY_ROW_COL] if _PRIMARY_ROW_COL in work.columns else None
    sums = _amount_sums_by_group(
        work, group_ids=group_ids, columns=sum_cols, primary_mask=mask
    )
    psr_sums = _amount_sums_by_group(
        work, group_ids=group_ids, columns=psr_cols, primary_mask=None
    )
    parts = [
        _aggregate_loss_row(
            group,
            loss_key=loss_key,
            incident_col=incident_col,
            loss_col=loss_col,
            result_col=result_col,
            call_col=call_col,
            call_date_col=call_date_col,
            application_col=application_col,
            status_col=status_col,
            recommended_col=recommended_col,
            refund_col=refund_col,
        )
        for loss_key, group in work.groupby(loss_col, sort=False, dropna=False)
    ]
    out = pd.DataFrame(parts).reset_index(drop=True)
    for extra in (sums, psr_sums):
        if not extra.empty:
            out[extra.columns] = extra.reset_index(drop=True)
    return out, n_before - len(parts)


def _aggregate_incident_row(
    group: pd.DataFrame,
    *,
    incident_col: str,
    loss_col: str,
    result_col: str,
    refund_col: str | None,
    call_col: str | None,
    call_date_col: str | None,
    application_col: str | None,
    amount_cols: set[str] | None = None,
    numeric_cols: set[str] | None = None,
    status_col: str | None = None,
    recommended_col: str | None = None,
    psr_amount_cols: set[str] | None = None,
) -> pd.Series:
    """Схлопывание убытков в инцидент по правилам Excel.

    Атрибуты и решение модели берутся из убытка с тем же номером, что и
    инцидент; иначе — из первого по ДатаЗаявления убытка с вызовом.
    Result — как есть. Обычные суммы — только по «Первичный», ПСР — по
    всем статусам; флаги — max; последние суммы по дате заявления;
    статус — первичный, если есть. Соглашение учитывается только на
    первичной стадии, форма «Отказ»/претензионная не делает инцидент
    соглашением.
    """
    called = _called_mask(
        group,
        result_col=result_col,
        call_col=call_col,
        call_date_col=call_date_col,
    )
    selected_idx = _first_called_loss_index(
        group,
        incident_col=incident_col,
        called=called,
        application_col=application_col,
        loss_col=loss_col,
    )
    has_call = bool(called.loc[selected_idx])
    primary_mask = (
        group[_PRIMARY_ROW_COL] if _PRIMARY_ROW_COL in group.columns else None
    )
    # Соглашение/форма/инструмент — только по первичному убытку инцидента
    # (убыток с тем же номером); при его отсутствии — по статусу «Первичный».
    primary_loss_mask = (
        group[_PRIMARY_LOSS_COL].astype(bool)
        if _PRIMARY_LOSS_COL in group.columns
        else None
    )
    if primary_loss_mask is not None and primary_loss_mask.any():
        agreement_scope = primary_loss_mask
    elif primary_mask is not None and primary_mask.any():
        agreement_scope = primary_mask
    else:
        agreement_scope = pd.Series(True, index=group.index)
    out: dict[str, Any] = {}
    for column in group.columns:
        if column in (_PRIMARY_ROW_COL, _PRIMARY_LOSS_COL):
            continue
        series = group[column]
        if column == incident_col:
            out[column] = _first_non_empty(series)
        elif column == loss_col:
            vals = series.dropna().astype("string").str.strip()
            vals = vals[vals.ne("") & vals.str.casefold().ne("nan")]
            uniq = list(dict.fromkeys(vals.tolist()))
            out[column] = "; ".join(uniq) if uniq else np.nan
        elif call_date_col is not None and column == call_date_col:
            out[column] = (
                group.loc[selected_idx, column] if has_call else pd.NaT
            )
        elif column == result_col:
            out[column] = (
                group.loc[selected_idx, column] if has_call else np.nan
            )
        elif call_col is not None and column == call_col:
            if has_call:
                value = group.loc[selected_idx, column]
                out[column] = (
                    value if not pd.isna(value) else _numeric_max(series)
                )
            else:
                out[column] = _numeric_max(series)
        elif recommended_col is not None and column == recommended_col:
            out[column] = (
                group.loc[selected_idx, column] if has_call else np.nan
            )
        elif refund_col is not None and column == refund_col:
            scoped = series.loc[agreement_scope]
            agreements = scoped.loc[
                scoped.astype("string")
                .str.casefold()
                .str.contains("соглашен", na=False)
            ]
            out[column] = _series_mode(
                agreements if not agreements.empty else scoped
            )
        elif column in LAST_APPLICATION_AMOUNT_COLUMNS:
            out[column] = _value_at_last_loss_date(
                group, column, application_col
            )
        elif column in MINIMIZATION_COLUMNS:
            out[column] = _last_numeric(series)
        elif column in AGREEMENT_FLAG_COLUMNS:
            out[column] = _numeric_max(series.loc[agreement_scope])
        elif column in MAX_FLAG_COLUMNS:
            out[column] = _numeric_max(series)
        elif status_col is not None and column == status_col:
            out[column] = _preferred_status(series, primary_mask)
        elif column in KEEP_FIRST_COLUMNS:
            out[column] = group.loc[selected_idx, column]
        elif column in MODE_COLUMNS:
            out[column] = _series_mode(series)
        elif column in _INCIDENT_LEVEL_AMOUNT_COLS:
            out[column] = _numeric_max(series)
        elif amount_cols and column in amount_cols:
            if psr_amount_cols and column in psr_amount_cols:
                out[column] = _to_numeric(series).sum(min_count=1)
            else:
                out[column] = _sum_primary(series, primary_mask)
        elif numeric_cols and column in numeric_cols:
            out[column] = _sum_primary(series, primary_mask)
        elif pd.api.types.is_datetime64_any_dtype(series):
            out[column] = group.loc[selected_idx, column]
        elif pd.api.types.is_bool_dtype(series):
            out[column] = bool(series.fillna(False).any())
        else:
            out[column] = group.loc[selected_idx, column]
    out["_n_rows_collapsed"] = len(group)
    out["_loss_ids"] = out.get(loss_col, np.nan)
    return pd.Series(out)


def _psr_sums_by_incident(
    df: pd.DataFrame,
    *,
    incident_col: str,
    psr_columns: dict[str, str],
) -> dict[str, pd.Series]:
    """Σ претензия / ФУ / суд по всем строкам инцидента."""
    keys = df[incident_col].astype("string")
    out: dict[str, pd.Series] = {}
    for key, column in psr_columns.items():
        amounts = _to_numeric(df[column]).fillna(0.0).clip(lower=0.0)
        out[key] = amounts.groupby(keys, dropna=False).sum()
    return out


def collapse_monitoring_to_incident(
    df: pd.DataFrame,
    *,
    incident_col: str,
    loss_col: str,
    result_col: str,
    refund_col: str | None,
    call_col: str | None = None,
    call_date_col: str | None = None,
    application_col: str | None = None,
    amount_cols: set[str] | None = None,
    status_col: str | None = None,
    recommended_col: str | None = None,
    psr_amount_cols: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Схлопнуть убытки в инцидент по правилам Excel.

    Списанные по форме возмещения не входят в схлопывание (исключаются).
    Атрибуты и решение модели — из первичного убытка (тот же номер, что у
    инцидента), иначе из первого по ДатаЗаявления убытка с вызовом.
    Обычные суммы — только «Первичный», ПСР — по всем. Соглашение и форма
    возмещения — только по первичному убытку.
    """
    work = df.copy()
    stats = {
        "n_before_incident_collapse": len(work),
        "n_writeoff_excluded": 0,
        "n_incidents_after_collapse": 0,
        "n_multi_loss_incidents": 0,
    }
    if refund_col is not None and refund_col in work.columns:
        writeoff = _is_writeoff_refund(work[refund_col])
        stats["n_writeoff_excluded"] = int(writeoff.sum())
        # списанные не схлопываем и не оставляем в ITT-популяции
        work = work.loc[~writeoff].copy()
        # на всякий случай оставляем только разрешённые формы
        allowed = _is_allowed_refund(work[refund_col])
        work = work.loc[allowed].copy()

    if work.empty:
        return work, stats

    if status_col is not None and status_col in work.columns:
        work[_PRIMARY_ROW_COL] = _primary_status_mask(work[status_col])
    excluded = {
        incident_col,
        loss_col,
        result_col,
        _PRIMARY_ROW_COL,
        _PRIMARY_LOSS_COL,
        *KEEP_FIRST_COLUMNS,
        *MODE_COLUMNS,
        *MAX_FLAG_COLUMNS,
        *LAST_APPLICATION_AMOUNT_COLUMNS,
        *MINIMIZATION_COLUMNS,
        *_INCIDENT_LEVEL_AMOUNT_COLS,
        *(amount_cols or set()),
        *(psr_amount_cols or set()),
    }
    excluded.update(
        col
        for col in (
            refund_col,
            call_col,
            call_date_col,
            application_col,
            status_col,
            recommended_col,
        )
        if col is not None
    )
    numeric_cols = _numeric_sum_columns(work, excluded=excluded)
    psr_cols = set(psr_amount_cols or ())
    sum_cols = (
        (numeric_cols | set(amount_cols or ()))
        - psr_cols
        - set(_INCIDENT_LEVEL_AMOUNT_COLS)
    )
    group_ids = work.groupby(incident_col, dropna=False, sort=False).ngroup()
    mask = work[_PRIMARY_ROW_COL] if _PRIMARY_ROW_COL in work.columns else None
    sums = _amount_sums_by_group(
        work, group_ids=group_ids, columns=sum_cols, primary_mask=mask
    )
    psr_sums = _amount_sums_by_group(
        work, group_ids=group_ids, columns=psr_cols, primary_mask=None
    )
    counts = work.groupby(incident_col, dropna=False)[loss_col].nunique()
    stats["n_multi_loss_incidents"] = int((counts > 1).sum())
    parts = [
        _aggregate_incident_row(
            part,
            incident_col=incident_col,
            loss_col=loss_col,
            result_col=result_col,
            refund_col=refund_col,
            call_col=call_col,
            call_date_col=call_date_col,
            application_col=application_col,
            status_col=status_col,
            recommended_col=recommended_col,
        )
        for incident_key, part in work.groupby(
            incident_col, dropna=False, sort=False
        )
    ]
    out = pd.DataFrame(parts).reset_index(drop=True)
    # ключ группы надёжнее любой агрегации колонки
    if not out.empty:
        keys = [
            key
            for key, _ in work.groupby(incident_col, dropna=False, sort=False)
        ]
        out[incident_col] = keys
    for extra in (sums, psr_sums):
        if not extra.empty:
            out[extra.columns] = extra.reset_index(drop=True)
    stats["n_incidents_after_collapse"] = len(out)
    return out, stats


def _normalize_text(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.casefold()


def _resolve_retro_date(df: pd.DataFrame) -> str | None:
    return _first_existing(df, RETRO_DATE_CANDIDATES)


def filter_retro_lookback(
    df: pd.DataFrame,
    *,
    lookback_years: float | None = 2.0,
    as_of: str | pd.Timestamp | None = RETRO_AS_OF_DEFAULT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ограничить финальный incident-level датафрейм ретро-окном."""
    date_column = _resolve_retro_date(df)
    meta = {
        "date_column": date_column,
        "window_start": None,
        "window_end": None,
        "lookback_years": lookback_years,
    }
    if date_column is None or not lookback_years:
        return df, meta

    dates = pd.to_datetime(df[date_column], errors="coerce")
    end = pd.Timestamp(as_of) if as_of is not None else dates.max()
    if pd.isna(end):
        raise ValueError(
            "В ретро-данных нет валидной даты для окна коэффициентов"
        )
    start = end - pd.Timedelta(days=365.25 * float(lookback_years))
    mask = dates.between(start, end, inclusive="both")
    work = df.loc[mask].copy()
    if work.empty:
        raise ValueError("Ретро-окно не содержит строк")
    meta.update(
        {
            "window_start": start.date().isoformat(),
            "window_end": pd.Timestamp(end).date().isoformat(),
        }
    )
    return work, meta


def _resolve_n_jobs(n_jobs: int | None) -> int:
    cpu = os.cpu_count() or 2
    if n_jobs is None or n_jobs < 0:
        return max(1, cpu - 1)
    return max(1, int(n_jobs))


_BOOTSTRAP_WORKER: dict[str, Any] = {}


def _bootstrap_worker_init(payload: dict[str, Any]) -> None:
    """Инициализация worker: общие данные без pickle на каждую итерацию."""
    _BOOTSTRAP_WORKER.clear()
    _BOOTSTRAP_WORKER.update(payload)
    current = payload["current"]
    _BOOTSTRAP_WORKER["incident_groups"] = [
        part for _, part in current.groupby("_incident", dropna=False)
    ]


def _pilot_priors_fast(
    work: pd.DataFrame,
    *,
    pilot_norm: set[str],
    filial_col: str,
    amount_col: str,
    od_col: str,
    fu_col: str,
    court_col: str,
    pilot_names: tuple[str, ...],
) -> GroupRetroPriors:
    is_pilot = _normalize_text(work[filial_col]).isin(pilot_norm)
    pilot_df = work.loc[is_pilot]
    return _group_retro_priors(
        pilot_df,
        group="pilot",
        filials=pilot_names,
        amount_col=amount_col,
        od_col=od_col,
        fu_col=fu_col,
        court_col=court_col,
    )


def _bootstrap_one_seed(seed: int) -> dict[str, float] | None:
    """Одна bootstrap-итерация; использует `_BOOTSTRAP_WORKER`."""
    ctx = _BOOTSTRAP_WORKER
    rng = np.random.default_rng(seed)
    retro = ctx["retro"]
    groups: list[pd.DataFrame] = ctx["incident_groups"]
    try:
        retro_sample = retro.iloc[rng.integers(0, len(retro), size=len(retro))]
        pilot = _pilot_priors_fast(
            retro_sample,
            pilot_norm=ctx["pilot_norm"],
            filial_col=ctx["filial_col"],
            amount_col=ctx["amount_col"],
            od_col=ctx["od_col"],
            fu_col=ctx["fu_col"],
            court_col=ctx["court_col"],
            pilot_names=ctx["pilot_names"],
        )
        picks = rng.integers(0, len(groups), size=len(groups))
        current_sample = pd.concat(
            [groups[index] for index in picks], ignore_index=True
        )
        outcomes = _add_outcomes(
            current_sample,
            pilot,
            residual_share=ctx["residual_share"],
            discount_rate=ctx["discount_rate"],
            compliance_100=ctx["compliance_100"],
        )
        _, _, effects = _summaries(outcomes, suffix=ctx["suffix"])
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    return {
        str(row["horizon"]): float(row["effect_per_case"])
        for row in effects.to_dict("records")
    }


def _bootstrap_ci(
    current: pd.DataFrame,
    retro: pd.DataFrame,
    *,
    pilot_filials: tuple[str, ...],
    lookback_years: float | None,
    as_of: str | pd.Timestamp | None,
    residual_share: float,
    discount_rate: float,
    iterations: int,
    seed: int,
    compliance_100: bool = False,
    progress_desc: str = "bootstrap ITT",
    n_jobs: int | None = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    empty_ci = pd.DataFrame(
        columns=["horizon", "ci_low", "ci_high", "n_bootstrap"]
    )
    empty_samples = pd.DataFrame(columns=["horizon", "effect_per_case"])
    if iterations <= 0:
        return empty_ci, empty_samples

    # Ретро уже режем один раз: внутри bootstrap не повторяем lookback.
    retro_window, _ = filter_retro_lookback(
        retro,
        lookback_years=lookback_years,
        as_of=as_of,
    )
    filial_col = _required_existing(
        retro_window, RETRO_FILIAL_CANDIDATES, "FILIAL"
    )
    amount_col = _required_existing(
        retro_window, ("TARGET_FREQ_AMOUNT",), "TARGET_FREQ_AMOUNT"
    )
    od_col = _required_existing(
        retro_window,
        ("RECOVEREDMAINDEBT_LAST_INST_SUM",),
        "RECOVEREDMAINDEBT_LAST_INST_SUM",
    )
    fu_col = _required_existing(
        retro_window, ("Сумма_взыскано_по_ФУ",), "Сумма_взыскано_по_ФУ"
    )
    court_col = _required_existing(
        retro_window, ("Суммы_взыскано_по_иску",), "Суммы_взыскано_по_иску"
    )
    pilot_names = tuple(
        sorted({str(value).strip() for value in pilot_filials})
    )
    payload = {
        "current": current,
        "retro": retro_window,
        "residual_share": residual_share,
        "discount_rate": discount_rate,
        "compliance_100": compliance_100,
        "suffix": "_100" if compliance_100 else "",
        "pilot_names": pilot_names,
        "pilot_norm": {value.casefold() for value in pilot_names},
        "filial_col": filial_col,
        "amount_col": amount_col,
        "od_col": od_col,
        "fu_col": fu_col,
        "court_col": court_col,
    }
    seeds = [int(seed) + i for i in range(iterations)]
    workers = _resolve_n_jobs(n_jobs)
    results: list[dict[str, float] | None]

    if workers == 1:
        _bootstrap_worker_init(payload)
        iterator: Any = seeds
        if tqdm is not None:
            iterator = tqdm(
                seeds, total=iterations, desc=progress_desc, leave=True
            )
        results = [_bootstrap_one_seed(item) for item in iterator]
    else:
        ProcessPoolExecutor = concurrent.futures.ProcessPoolExecutor
        ThreadPoolExecutor = concurrent.futures.ThreadPoolExecutor
        as_completed = concurrent.futures.as_completed

        def _collect(
            executor_cls: Any, init: bool
        ) -> list[dict[str, float] | None]:
            collected: list[dict[str, float] | None] = []
            kwargs: dict[str, Any] = {"max_workers": workers}
            if init:
                kwargs["initializer"] = _bootstrap_worker_init
                kwargs["initargs"] = (payload,)
            else:
                _bootstrap_worker_init(payload)
            with executor_cls(**kwargs) as pool:
                futures = [
                    pool.submit(_bootstrap_one_seed, item) for item in seeds
                ]
                done = as_completed(futures)
                if tqdm is not None:
                    done = tqdm(
                        done,
                        total=iterations,
                        desc=f"{progress_desc}×{workers}",
                        leave=True,
                    )
                for future in done:
                    collected.append(future.result())
            return collected

        try:
            # Процессы лучше для pandas (GIL); initializer раз на worker.
            results = _collect(ProcessPoolExecutor, init=True)
        except Exception:  # noqa: BLE001 — preserve thread fallback on worker failure
            results = _collect(ThreadPoolExecutor, init=False)

    values: dict[str, list[float]] = {"ult": []}
    for item in results:
        if not item:
            continue
        for horizon, value in item.items():
            values.setdefault(horizon, []).append(float(value))

    rows = []
    sample_rows: list[dict[str, Any]] = []
    for horizon, sample in values.items():
        if sample:
            low, high = np.quantile(sample, [0.025, 0.975])
            for value in sample:
                sample_rows.append(
                    {"horizon": horizon, "effect_per_case": float(value)}
                )
        else:
            low, high = np.nan, np.nan
        rows.append(
            {
                "horizon": horizon,
                "ci_low": float(low),
                "ci_high": float(high),
                "n_bootstrap": len(sample),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(sample_rows)


def _group_retro_priors(
    df: pd.DataFrame,
    *,
    group: str,
    filials: tuple[str, ...],
    amount_col: str,
    od_col: str,
    fu_col: str,
    court_col: str,
) -> GroupRetroPriors:
    amount = _to_numeric(df[amount_col]).fillna(0.0).clip(lower=0.0)
    od = _to_numeric(df[od_col])
    fu = _to_numeric(df[fu_col]).fillna(0.0)
    court = _to_numeric(df[court_col]).fillna(0.0)
    positive = amount > 0
    positive_with_od = positive & od.gt(0)

    n_rows = len(df)
    n_positive = int(positive.sum())
    if n_rows == 0:
        raise ValueError(f"Нет строк для ретро-группы {group}")
    if n_positive == 0:
        raise ValueError(f"Нет положительных ПСР для ретро-группы {group}")

    od_sum = float(od[positive_with_od].sum())
    k_ultimate = (
        float(amount[positive_with_od].sum() / od_sum) if od_sum > 0 else 0.0
    )
    is_court = positive & court.gt(0)
    is_fu = positive & fu.gt(0) & ~is_court
    return GroupRetroPriors(
        group=group,
        filials=filials,
        n_rows=n_rows,
        n_positive=n_positive,
        n_positive_with_od=int(positive_with_od.sum()),
        p_ultimate=float(n_positive / n_rows),
        k_ultimate=k_ultimate,
        mean_positive_psr=float(amount[positive].mean()),
        mean_psr_all=float(amount.mean()),
        p_fu_given_psr=float(is_fu.sum() / n_positive),
        p_court_given_psr=float(is_court.sum() / n_positive),
    )


def compute_terminal_priors(
    retro_df: pd.DataFrame,
    *,
    pilot_filials: Iterable[str],
    lookback_years: float | None = 2.0,
    as_of: str | pd.Timestamp | None = RETRO_AS_OF_DEFAULT,
) -> TerminalRetroPriors:
    """Посчитать p_U, k_U, m_U и e_U из финального incident-level df."""
    work, meta = filter_retro_lookback(
        retro_df,
        lookback_years=lookback_years,
        as_of=as_of,
    )
    filial_col = _required_existing(work, RETRO_FILIAL_CANDIDATES, "FILIAL")
    amount_col = _required_existing(
        work, ("TARGET_FREQ_AMOUNT",), "TARGET_FREQ_AMOUNT"
    )
    od_col = _required_existing(
        work,
        ("RECOVEREDMAINDEBT_LAST_INST_SUM",),
        "RECOVEREDMAINDEBT_LAST_INST_SUM",
    )
    fu_col = _required_existing(
        work,
        ("Сумма_взыскано_по_ФУ",),
        "Сумма_взыскано_по_ФУ",
    )
    court_col = _required_existing(
        work,
        ("Суммы_взыскано_по_иску",),
        "Суммы_взыскано_по_иску",
    )

    pilot_names = tuple(
        sorted({str(value).strip() for value in pilot_filials})
    )
    pilot_norm = {value.casefold() for value in pilot_names}
    is_pilot = _normalize_text(work[filial_col]).isin(pilot_norm)
    pilot_df = work.loc[is_pilot]
    nonpilot_df = work.loc[~is_pilot & work[filial_col].notna()]
    nonpilot_names = tuple(
        sorted(
            nonpilot_df[filial_col].dropna().astype(str).str.strip().unique()
        )
    )

    kwargs = {
        "amount_col": amount_col,
        "od_col": od_col,
        "fu_col": fu_col,
        "court_col": court_col,
    }
    return TerminalRetroPriors(
        pilot=_group_retro_priors(
            pilot_df,
            group="pilot",
            filials=pilot_names,
            **kwargs,
        ),
        nonpilot=_group_retro_priors(
            nonpilot_df,
            group="nonpilot",
            filials=nonpilot_names,
            **kwargs,
        ),
        date_column=meta["date_column"],
        window_start=meta["window_start"],
        window_end=meta["window_end"],
        lookback_years=lookback_years,
    )


def _prepare_monitoring_contract(
    df: pd.DataFrame,
    *,
    t_calc: str | pd.Timestamp | None,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    result_col = _required_alias(df, "result_check", "РезультатПроверки")
    filial_col = _required_alias(df, "filial", "Филиал")
    payment_col = _required_alias(df, "payment", "СуммаПлатежа")
    to_pay_col = _required_alias(df, "to_pay", "СуммаКВыплате")
    od_col = _required_alias(df, "od_claimed", "СуммаОсновногоДолгаЗаявлено")
    recommended_col = _required_alias(
        df,
        "recommended",
        "Сумма рекомендованная к доплате по модели",
    )
    other_costs_col = resolve_column(df, "other_costs")
    loss_col = _required_existing(df, LOSS_CANDIDATES, "номера убытка")
    incident_col = _required_existing(
        df, INCIDENT_CANDIDATES, "номера инцидента"
    )
    call_date_col = _required_alias(
        df,
        "model_call_date",
        "Дата вызова модели сутяжности",
    )
    call_col = resolve_column(df, "model_call")
    application_col = _required_alias(df, "application_date", "ДатаЗаявления")
    settlement_col = resolve_column(df, "settlement_date")
    refund_col = resolve_column(df, "refund_form")
    status_col = resolve_column(df, "loss_status")
    psr_columns = {
        key: _required_existing(df, candidates, f"ПСР: {key}")
        for key, candidates in PSR_AMOUNT_CANDIDATES.items()
    }
    # Денежные поля контракта: locale-строки должны суммироваться, а не
    # превращаться в моду. Идентификаторы, категории и флаги не трогаем.
    money_columns = {
        payment_col,
        to_pay_col,
        od_col,
        other_costs_col,
        resolve_column(df, "emr20_overpay"),
        resolve_column(df, "director_limit_amount"),
        *psr_columns.values(),
        *(_INCIDENT_LEVEL_AMOUNT_COLS & set(df.columns)),
    } - {None}
    warnings: list[str] = []

    # 1) строки → один убыток: суммы по строкам, атрибуты keep first
    work, n_dup_rows = aggregate_monitoring_by_loss(
        df,
        loss_col=loss_col,
        incident_col=incident_col,
        result_col=result_col,
        call_col=call_col,
        call_date_col=call_date_col,
        application_col=application_col,
        amount_cols=money_columns,
        status_col=status_col,
        recommended_col=recommended_col,
        psr_amount_cols=set(psr_columns.values()),
        refund_col=refund_col,
    )
    if n_dup_rows:
        warnings.append(
            f"Схлопывание строк убытка: объединено {n_dup_rows} лишних строк."
        )

    # 1.5) Только урегулированные убытки: ДатаУрегулирования заполнена.
    n_unsettled_losses = 0
    if settlement_col is not None:
        settled_raw = pd.to_datetime(
            df[settlement_col], errors="coerce"
        ).notna()
        settled_keys = set(
            _normalized_id_key(df[loss_col]).loc[settled_raw]
        )
        settled_mask = _normalized_id_key(work[loss_col]).isin(settled_keys)
        rows_before = len(work)
        n_unsettled_losses = int((~settled_mask).sum())
        work = work.loc[settled_mask].copy()
        LOGGER.info(
            "unsettled losses filter rows %s → %s || shape=%s",
            rows_before,
            len(work),
            work.shape,
        )
        if n_unsettled_losses:
            warnings.append(
                "Исключено неурегулированных убытков "
                f"(ДатаУрегулирования пуста): {n_unsettled_losses}."
            )
        if work.empty:
            raise ValueError(
                "После фильтра неурегулированных убытков нет строк"
            )
    else:
        warnings.append(
            "Нет колонки «ДатаУрегулирования» — фильтр неурегулированных "
            "убытков не применён."
        )

    # даты до фильтров — иначе groupby может оставить object
    work[call_date_col] = pd.to_datetime(work[call_date_col], errors="coerce")
    work[application_col] = pd.to_datetime(
        work[application_col], errors="coerce"
    )

    # 2) ПЕРВЫЙ фильтр: инцидент без убытка с тем же номером, что инцидент,
    #    в аналитику не входит (первичный убыток мог возникнуть до старта
    #    модели). Идёт до базовых фильтров, иначе доля отсекается не тем
    #    условием и статистика вводит в заблуждение.
    work[_PRIMARY_LOSS_COL] = _same_number_mask(
        work, incident_col=incident_col, loss_col=loss_col
    )
    incident_key = _normalized_id_key(work[incident_col])
    keep_keys = set(incident_key.loc[work[_PRIMARY_LOSS_COL]])
    incidents_before_same = int(work[incident_col].nunique())
    work = work.loc[incident_key.isin(keep_keys)].copy()
    n_incidents_without_same_loss = incidents_before_same - int(
        work[incident_col].nunique()
    )
    if n_incidents_without_same_loss:
        warnings.append(
            "Исключено инцидентов без убытка с тем же номером "
            "(до базовых фильтров): "
            f"{n_incidents_without_same_loss}."
        )
    if work.empty:
        raise ValueError(
            "После фильтра «убыток с тем же номером, что инцидент» нет строк"
        )

    # 2.5) Аномалия данных: «Иные затраты > 0» при «СуммаПлатежа = 0» —
    #      доплата заявлена, но не выплачена; убыток уходит из аналитики.
    #      Проверяем по исходным строкам: на шаге 1 «Иные затраты» суммы
    #      остаются только у статуса «Первичный», и претензионная строка
    #      с заявленной, но не выплаченной доплатой стала бы нулевой.
    n_bad_payout_losses = 0
    if other_costs_col is not None:
        bad_keys = set(
            _normalized_id_key(df[loss_col]).loc[
                _to_numeric(df[other_costs_col]).fillna(0.0).gt(0.0)
                & _to_numeric(df[payment_col]).fillna(0.0).le(0.0)
            ]
        )
        bad = _normalized_id_key(work[loss_col]).isin(bad_keys)
        n_bad_payout_losses = int(bad.sum())
        if n_bad_payout_losses:
            work = work.loc[~bad].copy()
            warnings.append(
                "Исключено убытков с «Иные затраты > 0» при "
                "«СуммаПлатежа = 0»: "
                f"{n_bad_payout_losses}."
            )

    # 3) Структурные фильтры: филиалы пилота, «ТипОбъектаАвтотранспорт»=1,
    #    списание без предоставления ТС на осмотр. Форма возмещения — после
    #    Σ ПСР (шаг 4.5): выплата по претензии/ФУ/суду остаётся фактом, даже
    #    если её форма не входит в разрешённые.
    struct = analytics_structural_mask(work, filial_scope="pilot")
    work = work.loc[struct].copy()
    if work.empty:
        raise ValueError("После структурных фильтров нет строк")

    # 3.5) Первичный убыток обязан пережить структурные фильтры: с него
    #      берутся соглашение и «Иные затраты».
    work[_PRIMARY_LOSS_COL] = _same_number_mask(
        work, incident_col=incident_col, loss_col=loss_col
    )
    incident_key = _normalized_id_key(work[incident_col])
    alive = set(incident_key.loc[work[_PRIMARY_LOSS_COL]])
    incidents_before_primary = int(work[incident_col].nunique())
    work = work.loc[incident_key.isin(alive)].copy()
    n_incidents_primary_lost = incidents_before_primary - int(
        work[incident_col].nunique()
    )
    if n_incidents_primary_lost:
        warnings.append(
            "Исключено инцидентов, у которых первичный убыток отсечён "
            f"структурными фильтрами: {n_incidents_primary_lost}."
        )
    if work.empty:
        raise ValueError(
            "После структурных фильтров не осталось строк с первичным убытком"
        )

    # 4) Σ ПСР — после структурных фильтров, до схлопывания на инцидент.
    #    Берём все убытки выжившего инцидента, включая отсечённые формой
    #    возмещения (претензия/ФУ/суд), иначе фактический ПСР теряется.
    psr_scope = work
    psr_by_incident = _psr_sums_by_incident(
        psr_scope,
        incident_col=incident_col,
        psr_columns=psr_columns,
    )
    n_pretension_by_incident = (
        _to_numeric(psr_scope[psr_columns["pretension"]])
        .fillna(0.0)
        .gt(0.0)
        .groupby(psr_scope[incident_col].astype("string"))
        .sum()
    )

    # 4.5) Форма возмещения — последняя из базовых: денежная / ремонт /
    #      соглашение. Первичный убыток обязан пережить и её.
    form = refund_form_mask(work)
    work = work.loc[form].copy()
    work[_PRIMARY_LOSS_COL] = _same_number_mask(
        work, incident_col=incident_col, loss_col=loss_col
    )
    incident_key = _normalized_id_key(work[incident_col])
    alive_form = set(incident_key.loc[work[_PRIMARY_LOSS_COL]])
    incidents_before_form = int(work[incident_col].nunique())
    work = work.loc[incident_key.isin(alive_form)].copy()
    n_incidents_primary_lost_by_form = incidents_before_form - int(
        work[incident_col].nunique()
    )
    if n_incidents_primary_lost_by_form:
        warnings.append(
            "Исключено инцидентов, у которых первичный убыток отсечён "
            "фильтром формы возмещения: "
            f"{n_incidents_primary_lost_by_form}."
        )
    if work.empty:
        raise ValueError(
            "После фильтра формы возмещения не осталось строк "
            "с первичным убытком"
        )

    # 5) схлоп на инцидент; списанные по форме возмещения не входят
    work, collapse_stats = collapse_monitoring_to_incident(
        work,
        incident_col=incident_col,
        loss_col=loss_col,
        result_col=result_col,
        refund_col=refund_col,
        call_col=call_col,
        call_date_col=call_date_col,
        application_col=application_col,
        amount_cols=money_columns,
        status_col=status_col,
        recommended_col=recommended_col,
        psr_amount_cols=set(psr_columns.values()),
    )
    if collapse_stats["n_writeoff_excluded"]:
        warnings.append(
            "Списанные по форме возмещения не схлопывались и исключены: "
            f"{collapse_stats['n_writeoff_excluded']} убытков."
        )
    if collapse_stats["n_multi_loss_incidents"]:
        warnings.append(
            "Инцидентов с >1 убытком до схлопывания: "
            f"{collapse_stats['n_multi_loss_incidents']}."
        )
    if work.empty:
        raise ValueError("После схлопывания на инцидент нет строк")

    # 6) только model/control после размазывания Result
    work["_result"] = _to_numeric(work[result_col])
    eligible = work["_result"].isin(list(RESULT_ELIGIBLE))
    n_dropped_null_result = int((~eligible).sum())
    work = work.loc[eligible].copy()
    if n_dropped_null_result:
        warnings.append(
            "Инцидентов без Result∈{0,1,−100} после схлопывания "
            "(все Null/прочее): "
            f"{n_dropped_null_result}."
        )
    if work.empty:
        raise ValueError("После model/control нет строк (нет Result 0/1/−100)")

    work["_group"] = np.where(
        work["_result"].eq(RESULT_OUT_OF_MODEL),
        "control",
        "model",
    )
    work["_filial"] = work[filial_col].astype("string").fillna("(пусто)")
    # единица анализа — инцидент; _loss хранит список LossID через «; »
    work["_incident"] = work[incident_col].astype("string")
    work["_loss"] = work[loss_col].astype("string")
    work["_n_losses_collapsed"] = (
        _to_numeric(work["_n_rows_collapsed"]).fillna(1).astype(int)
        if "_n_rows_collapsed" in work.columns
        else pd.Series(1, index=work.index, dtype=int)
    )
    work["_paid_missing"] = _to_numeric(work[payment_col]).isna()
    work["_od_missing"] = _to_numeric(work[od_col]).isna()
    work["_paid_to_date"] = (
        _to_numeric(work[payment_col]).fillna(0.0).clip(lower=0.0)
    )
    work["_to_pay"] = _to_numeric(work[to_pay_col]).fillna(0.0).clip(lower=0.0)
    work["_od"] = _to_numeric(work[od_col])
    work["_recommended_extra"] = (
        _to_numeric(work[recommended_col]).fillna(0.0).clip(lower=0.0)
    )
    # «Иные затраты» = фактическая доплата (инструмент/правила/модель)
    work["_has_other_costs"] = other_costs_col is not None
    if other_costs_col is not None:
        work["_model_payout_amount"] = (
            _to_numeric(work[other_costs_col]).fillna(0.0).clip(lower=0.0)
        )
    else:
        work["_model_payout_amount"] = 0.0
    work["_agreement"] = agreement_mask(work)
    work, instrument_warnings = _attach_agreement_instruments(work)
    warnings.extend(instrument_warnings)
    call_col = resolve_column(work, "model_call")
    if call_col is not None:
        # после схлопа 0/1 может стать суммой по убыткам — любой вызов = True
        work["_model_called"] = _to_numeric(work[call_col]).fillna(0.0).gt(0)
    else:
        # нет флага вызова: «вызывали» = назначение в модель (Result 0/1)
        work["_model_called"] = work["_group"].eq("model")
        warnings.append(
            "Нет колонки вызова модели — в воронке «вызывали» = Result∈{0,1}."
        )
    # Факт ПСР — с полных сумм инцидента (до primary), не с primary-строки
    for key, by_inc in psr_by_incident.items():
        work[f"_psr_{key}"] = (
            work[incident_col]
            .astype("string")
            .map(by_inc)
            .fillna(0.0)
            .astype(float)
        )
    work["_observed_psr"] = work[
        ["_psr_pretension", "_psr_fu", "_psr_court"]
    ].sum(axis=1)
    # Количество претензий инцидента — по своим суммам, не по флагам витрины
    work["_n_pretensions"] = (
        work[incident_col]
        .astype("string")
        .map(n_pretension_by_incident)
        .fillna(0)
        .astype(int)
    )
    n_with_obs = int(work["_observed_psr"].gt(0).sum())
    if n_with_obs:
        warnings.append(
            f"Фактический ПСР (претензия/ФУ/суд) > 0 у {n_with_obs} "
            "инцидентов; "
            "входит в Yult и вычитается из прогнозного хвоста."
        )
    # Пути считаются только по суммам ПСР инцидента: претензия — по сумме
    # выплаты по претензии, ФУ и суд — по суммам взыскания. Бинарные флаги
    # витрины («Претензия», «КолВоПретензий», «Обращение к ФУ», «Обращение к
    # суду») в расчёт не берутся.
    work["_path_pretension"] = work["_psr_pretension"].gt(0)
    n_pret_claims = int(work["_n_pretensions"].sum())
    if n_pret_claims:
        warnings.append(
            f"Претензий (своим счётом по сумме выплаты): {n_pret_claims} "
            f"на {int(work['_path_pretension'].sum())} инцидентах, "
            f"Σ {work['_psr_pretension'].sum():,.2f}."
        )
    work["_path_fu"] = work["_psr_fu"].gt(0)
    work["_path_court"] = work["_psr_court"].gt(0)

    call_dates = pd.to_datetime(work[call_date_col], errors="coerce")
    application_dates = pd.to_datetime(work[application_col], errors="coerce")
    work["_t0"] = call_dates.fillna(application_dates)
    work["_application_date"] = application_dates.fillna(work["_t0"])
    if work["_t0"].isna().any():
        raise ValueError(
            "Есть строки без t0: нет даты вызова модели и ДатаЗаявления"
        )

    calc_date = (
        pd.Timestamp(t_calc).normalize()
        if t_calc is not None
        else pd.Timestamp.today().normalize()
    )
    work["_age_days"] = (calc_date - work["_t0"].dt.normalize()).dt.days
    if work["_age_days"].lt(0).any():
        warnings.append(
            "Есть t0 позже t_calc; age_days для них ограничен нулём."
        )
        work["_age_days"] = work["_age_days"].clip(lower=0)
    if work["_age_days"].ge(ULTIMATE_HORIZON_DAYS).any():
        n_old = int(work["_age_days"].ge(ULTIMATE_HORIZON_DAYS).sum())
        warnings.append(
            f"{n_old} строк имеют age_days >= {ULTIMATE_HORIZON_DAYS}: "
            "для них midpoint NPV хвоста = 0 "
            "(Yult = paid + observed_PSR + remaining)."
        )

    contract = {
        "unit": "incident_after_loss_dedupe",
        "loss": loss_col,
        "incident": incident_col,
        "result": result_col,
        "filial": filial_col,
        "payment": payment_col,
        "to_pay_diagnostic_only": to_pay_col,
        "od": od_col,
        "recommended_extra": recommended_col,
        "model_payout_amount": other_costs_col or "Иные затраты",
        "agreement": resolve_column(df, "agreement") or "agreement_mask",
        "emr20": resolve_column(work, "emr20") or "",
        "emr20_overpay": resolve_column(work, "emr20_overpay") or "",
        "director_limit": resolve_column(work, "director_limit") or "",
        "director_limit_amount": (
            resolve_column(work, "director_limit_amount") or ""
        ),
        "t0_primary": call_date_col,
        "t0_fallback": application_col,
        "psr_pretension": psr_columns["pretension"],
        "psr_fu": psr_columns["fu"],
        "psr_court": psr_columns["court"],
        "n_rows_after_loss_dedupe_removed": str(n_dup_rows),
        "n_unsettled_losses_excluded": str(n_unsettled_losses),
        "settlement_date": settlement_col or "",
        "n_incidents_without_same_number_loss": str(
            n_incidents_without_same_loss
        ),
        "n_bad_payout_losses_excluded": str(n_bad_payout_losses),
        "n_incidents_primary_lost_by_structural_filters": str(
            n_incidents_primary_lost
        ),
        "n_incidents_primary_lost_by_form_filter": str(
            n_incidents_primary_lost_by_form
        ),
        "n_writeoff_excluded": str(collapse_stats["n_writeoff_excluded"]),
        "n_multi_loss_incidents": str(
            collapse_stats["n_multi_loss_incidents"]
        ),
        "n_incidents_after_collapse": str(
            collapse_stats["n_incidents_after_collapse"]
        ),
    }
    return work, contract, warnings


def _add_outcomes(
    frame: pd.DataFrame,
    priors: GroupRetroPriors,
    *,
    residual_share: float,
    discount_rate: float,
    compliance_100: bool = False,
) -> pd.DataFrame:
    work = frame.copy()
    od_available = work["_od"].gt(0)
    work["_ultimate_base"] = np.where(
        od_available,
        work["_od"].fillna(0.0) * priors.k_ultimate,
        priors.mean_positive_psr,
    )
    work["_expected_open_psr"] = priors.p_ultimate * (
        work["_ultimate_base"] + priors.expected_fee
    )

    if compliance_100:
        force = (
            work["_group"].eq("model")
            & work["_result"].eq(1)
            & ~work["_model_rec"]
        )
        model_one = work["_group"].eq("model") & work["_result"].eq(1)
        work["_forced_extra"] = work["_recommended_extra"].where(force, 0.0)
        work["_paid_base"] = work["_paid_to_date"] + work["_forced_extra"]
        residual = pd.Series(1.0, index=work.index)
        residual.loc[work["_agreement"]] = residual_share
        residual.loc[model_one] = residual_share
        if "_is_repair" in work.columns:
            residual.loc[
                work["_is_repair"].fillna(False).astype(bool)
            ] = 0.0
        prefix = "_100"
    else:
        work["_forced_extra"] = 0.0
        work["_paid_base"] = work["_paid_to_date"]
        residual = pd.Series(1.0, index=work.index)
        residual.loc[work["_agreement"]] = residual_share
        if "_is_repair" in work.columns:
            residual.loc[
                work["_is_repair"].fillna(False).astype(bool)
            ] = 0.0
        prefix = ""

    # remaining — ещё не случившийся хвост; факт ПСР уже в расходе отдельно
    remaining = (
        residual * work["_expected_open_psr"] - work["_observed_psr"]
    ).clip(lower=0.0)
    work[f"_remaining_nominal{prefix}"] = remaining
    for name, horizon_days in HORIZON_SPECS:
        remaining_days = (horizon_days - work["_age_days"]).clip(lower=0.0)
        midpoint_days = remaining_days / 2.0
        discount_factor = (1.0 + discount_rate) ** (midpoint_days / 365.0)
        column = f"Y{name}{prefix}"
        work[column] = (
            work["_paid_base"]
            + work["_observed_psr"]
            + remaining / discount_factor
        )
        work[f"_midpoint_days_{name}{prefix}"] = midpoint_days
    return work


def _summaries(
    frame: pd.DataFrame,
    *,
    suffix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outcomes = {
        "ult": f"Yult{suffix}",
    }
    group_rows: list[dict[str, Any]] = []
    filial_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []

    for horizon, column in outcomes.items():
        for group in ("control", "model"):
            part = frame.loc[frame["_group"].eq(group)]
            if part.empty:
                continue
            group_rows.append(
                {
                    "horizon": horizon,
                    "group": group,
                    "n": len(part),
                    "sum_cost": float(part[column].sum()),
                    "mean_cost": float(part[column].mean()),
                }
            )

        valid_filials: list[dict[str, Any]] = []
        for filial, part in frame.groupby("_filial", observed=True):
            means = part.groupby("_group", observed=True)[column].mean()
            row = {
                "horizon": horizon,
                "filial": filial,
                "n": len(part),
                "n_control": int(part["_group"].eq("control").sum()),
                "n_model": int(part["_group"].eq("model").sum()),
                "mean_control": float(means.get("control", np.nan)),
                "mean_model": float(means.get("model", np.nan)),
            }
            row["effect_control_minus_model"] = (
                row["mean_control"] - row["mean_model"]
            )
            filial_rows.append(row)
            if pd.notna(row["effect_control_minus_model"]):
                valid_filials.append(row)

        if not valid_filials:
            raise ValueError(
                f"Нет филиалов с model и control для горизонта {horizon}"
            )
        weight_total = sum(int(row["n"]) for row in valid_filials)
        effect = (
            sum(
                float(row["effect_control_minus_model"]) * int(row["n"])
                for row in valid_filials
            )
            / weight_total
        )
        overall = frame.groupby("_group", observed=True)[column].mean()
        effect_rows.append(
            {
                "horizon": horizon,
                "effect_per_case": float(effect),
                "unstratified_effect": float(
                    overall.get("control", np.nan)
                    - overall.get("model", np.nan)
                ),
                "n_weighted": weight_total,
                "n_filials": len(valid_filials),
            }
        )

    return (
        pd.DataFrame(group_rows),
        pd.DataFrame(filial_rows)
        .sort_values(["horizon", "filial"])
        .reset_index(drop=True),
        pd.DataFrame(effect_rows),
    )


def _compliance_a(frame: pd.DataFrame) -> pd.DataFrame:
    model_one = frame.loc[
        frame["_group"].eq("model") & frame["_result"].eq(1)
    ].copy()
    model_one["_compliance"] = np.where(
        model_one["_model_rec"],
        "complied",
        "not_complied",
    )
    rows: list[dict[str, Any]] = []
    for status in ("complied", "not_complied"):
        part = model_one.loc[model_one["_compliance"].eq(status)]
        if part.empty:
            continue
        n = len(part)
        rows.append(
            {
                "horizon": "ult",
                "compliance": status,
                "n": n,
                "agreement_share": float(part["_agreement"].mean() * 100)
                if n
                else np.nan,
                "mean_cost": float(part["Yult"].mean()),
                "descriptive_only": True,
            }
        )
    return pd.DataFrame(rows)


def _recommended_extra_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Объём доплат: Доплата = Иные затраты + Разница_СТОА_ЕМР и рекомендация.

    Описательная таблица: не ITT и не экономия от доплат.
    """
    segments: list[tuple[str, pd.Series]] = [
        ("control", frame["_group"].eq("control")),
        ("model", frame["_group"].eq("model")),
        (
            "model_result_1",
            frame["_group"].eq("model") & frame["_result"].eq(1),
        ),
        (
            "model_result_0",
            frame["_group"].eq("model") & frame["_result"].eq(0),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, mask in segments:
        part = frame.loc[mask]
        n = len(part)
        if n == 0:
            rows.append(
                {
                    "segment": name,
                    "n": 0,
                    "n_recommended_gt0": 0,
                    "sum_recommended_extra": 0.0,
                    "sum_other_costs": 0.0,
                    "sum_repair_overpay": 0.0,
                    "sum_extra_payout": 0.0,
                    "n_paid_gt0": 0,
                    "share_paid_gt0": np.nan,
                    "n_recommended_and_paid": 0,
                    "sum_recommended_paid": 0.0,
                    "sum_recommended_unpaid": 0.0,
                    "descriptive_only": True,
                }
            )
            continue
        rec = part["_recommended_extra"]
        other_costs = part["_model_payout_amount"]
        repair_overpay = part["_repair_overpay_amount"]
        extra_payout = part["_extra_payout_amount"]
        paid_flag = part["_paid_to_date"].gt(0)
        rec_flag = rec.gt(0)
        rows.append(
            {
                "segment": name,
                "n": n,
                "n_recommended_gt0": int(rec_flag.sum()),
                "sum_recommended_extra": float(rec.sum()),
                "sum_other_costs": float(other_costs.sum()),
                "sum_repair_overpay": float(repair_overpay.sum()),
                "sum_extra_payout": float(extra_payout.sum()),
                "n_paid_gt0": int(paid_flag.sum()),
                "share_paid_gt0": float(paid_flag.mean() * 100),
                "n_recommended_and_paid": int((rec_flag & paid_flag).sum()),
                "sum_recommended_paid": float(rec.loc[paid_flag].sum()),
                "sum_recommended_unpaid": float(rec.loc[~paid_flag].sum()),
                "descriptive_only": True,
            }
        )
    return pd.DataFrame(rows)


def _payment_descriptives(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean/median СуммаПлатежа по группам; Иные затраты > 0."""
    rows: list[dict[str, Any]] = []
    for group in ("control", "model"):
        part = frame.loc[frame["_group"].eq(group)]
        n = len(part)
        paid = part["_paid_to_date"] if n else pd.Series(dtype=float)
        rows.append(
            {
                "metric": "СуммаПлатежа",
                "segment": group,
                "filter": "all",
                "n": n,
                "mean": float(paid.mean()) if n else np.nan,
                "median": float(paid.median()) if n else np.nan,
            }
        )

    with_extra = frame.loc[frame["_model_payout_amount"].gt(0)]
    for group in ("control", "model", "all"):
        if group == "all":
            part = with_extra
        else:
            part = with_extra.loc[with_extra["_group"].eq(group)]
        n = len(part)
        extra = part["_model_payout_amount"] if n else pd.Series(dtype=float)
        rows.append(
            {
                "metric": "Иные затраты",
                "segment": group,
                "filter": "Иные затраты > 0",
                "n": n,
                "mean": float(extra.mean()) if n else np.nan,
                "median": float(extra.median()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _itt_path_shares(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Доли и числа соглашений / претензий / ФУ / суда на ITT-инцидентах."""
    agr = frame["_agreement"].fillna(False).astype(bool)
    pret = (
        (
            frame["_path_pretension"]
            if "_path_pretension" in frame.columns
            else frame["_psr_pretension"].fillna(0).gt(0)
        )
        .fillna(False)
        .astype(bool)
    )
    fu = (
        (
            frame["_path_fu"]
            if "_path_fu" in frame.columns
            else frame["_psr_fu"].fillna(0).gt(0)
        )
        .fillna(False)
        .astype(bool)
    )
    court = (
        (
            frame["_path_court"]
            if "_path_court" in frame.columns
            else frame["_psr_court"].fillna(0).gt(0)
        )
        .fillna(False)
        .astype(bool)
    )

    def _row(label: str, mask: pd.Series) -> dict[str, Any]:
        n = int(mask.sum())
        return {
            "segment": label,
            "n": n,
            "n_agreement": int(agr[mask].sum()) if n else 0,
            "n_pretension": int(pret[mask].sum()) if n else 0,
            "n_fu": int(fu[mask].sum()) if n else 0,
            "n_court": int(court[mask].sum()) if n else 0,
            "agreement_share": float(agr[mask].mean()) if n else np.nan,
            "pretension_share": float(pret[mask].mean()) if n else np.nan,
            "fu_incident_share": float(fu[mask].mean()) if n else np.nan,
            "court_incident_share": float(court[mask].mean()) if n else np.nan,
        }

    rows = [
        _row("control", frame["_group"].eq("control")),
        _row("model", frame["_group"].eq("model")),
    ]
    by_label = {row["segment"]: row for row in rows}
    a, b = by_label["model"], by_label["control"]
    lift_pp: dict[str, Any] = {
        "segment": "lift_pp (model - control)",
        "n": np.nan,
        "n_agreement": np.nan,
        "n_pretension": np.nan,
        "n_fu": np.nan,
        "n_court": np.nan,
    }
    lift_rel: dict[str, Any] = {
        "segment": "lift_rel (model / control - 1)",
        "n": np.nan,
        "n_agreement": np.nan,
        "n_pretension": np.nan,
        "n_fu": np.nan,
        "n_court": np.nan,
    }
    for col in (
        "agreement_share",
        "pretension_share",
        "fu_incident_share",
        "court_incident_share",
    ):
        xa, xb = a[col], b[col]
        lift_pp[col] = (
            float(xa - xb) if pd.notna(xa) and pd.notna(xb) else np.nan
        )
        lift_rel[col] = (
            float(xa / xb - 1.0)
            if pd.notna(xa) and pd.notna(xb) and xb
            else np.nan
        )
    path = pd.DataFrame(rows + [lift_pp, lift_rel])

    filial_rows: list[dict[str, Any]] = []
    for filial, part in frame.groupby("_filial", observed=True):
        agr_f = part["_agreement"].fillna(False).astype(bool)
        pret_f = (
            (
                part["_path_pretension"]
                if "_path_pretension" in part.columns
                else part["_psr_pretension"].fillna(0).gt(0)
            )
            .fillna(False)
            .astype(bool)
        )
        fu_f = (
            (
                part["_path_fu"]
                if "_path_fu" in part.columns
                else part["_psr_fu"].fillna(0).gt(0)
            )
            .fillna(False)
            .astype(bool)
        )
        court_f = (
            (
                part["_path_court"]
                if "_path_court" in part.columns
                else part["_psr_court"].fillna(0).gt(0)
            )
            .fillna(False)
            .astype(bool)
        )
        for label in ("control", "model"):
            mask = part["_group"].eq(label)
            n = int(mask.sum())
            filial_rows.append(
                {
                    "filial": filial,
                    "segment": label,
                    "n": n,
                    "n_agreement": int(agr_f[mask].sum()) if n else 0,
                    "n_pretension": int(pret_f[mask].sum()) if n else 0,
                    "n_fu": int(fu_f[mask].sum()) if n else 0,
                    "n_court": int(court_f[mask].sum()) if n else 0,
                    "agreement_share": float(agr_f[mask].mean())
                    if n
                    else np.nan,
                    "pretension_share": float(pret_f[mask].mean())
                    if n
                    else np.nan,
                    "fu_incident_share": float(fu_f[mask].mean())
                    if n
                    else np.nan,
                    "court_incident_share": float(court_f[mask].mean())
                    if n
                    else np.nan,
                }
            )
    filial = pd.DataFrame(filial_rows)
    if not filial.empty:
        filial["segment"] = pd.Categorical(
            filial["segment"], categories=["control", "model"], ordered=True
        )
        filial = filial.sort_values(["filial", "segment"]).reset_index(
            drop=True
        )
    return path, filial


def _money_cell(part: pd.DataFrame) -> dict[str, float]:
    """Средние/суммы выплат и использование рекомендации на срезе."""
    n = len(part)
    if n == 0:
        return {
            "mean_paid": np.nan,
            "sum_paid": 0.0,
            "sum_recommended": 0.0,
            "sum_extra_payout": 0.0,
            "sum_recommended_used": 0.0,
            "sum_over_recommended": 0.0,
        }
    paid = part["_paid_to_date"]
    rec = part["_recommended_extra"]
    payout = part["_model_payout_amount"]
    extra_payout = part["_extra_payout_amount"]
    used = np.minimum(payout.to_numpy(dtype=float), rec.to_numpy(dtype=float))
    over = np.maximum(
        payout.to_numpy(dtype=float) - rec.to_numpy(dtype=float), 0.0
    )
    return {
        "mean_paid": float(paid.mean()),
        "sum_paid": float(paid.sum()),
        "sum_recommended": float(rec.sum()),
        "sum_extra_payout": float(extra_payout.sum()),
        "sum_recommended_used": float(used.sum()),
        "sum_over_recommended": float(over.sum()),
    }


def _instrument_class_label(model_rec: bool, rules: bool) -> str:
    """Взаимоисключающий класс рычагов доплаты."""
    if model_rec and rules:
        return INSTRUMENT_MODEL_RULES
    if model_rec:
        return INSTRUMENT_MODEL
    if rules:
        return INSTRUMENT_RULES
    return INSTRUMENT_NONE


def _attach_agreement_instruments(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Применение инструмента + класс рычага на инциденте.

    Классы (кроме ремонта):
    - model, result=1, other>0, other<=recommendation → модель;
    - model, result=1, other>recommendation → модель + правила;
    - result=0 (или control) и other>0 → правила;
    - иначе (в т.ч. result=1 и other=0) → без инструментов.

    Ремонтная форма — отдельная категория «ремонт»: разница СТОА/ЕМР
    (``Разница_СТОА_ЕМР``) не участвует в классах инструментов; в
    витринную доплату она складывается с ``Иные затраты``.
    Для неремонтных инцидентов ``_emr_recommended_amount`` — ЕМР+20 из
    ``ПереплатаЕМР+(безКВ)``, ``_director_recommended_amount`` — Лимит
    директора из ``СогласованнаяСуммаКВ``; фактическая доплата — ``Иные
    затраты`` (уже входит в ``Выплата``).
    """
    work = frame.copy()
    warnings: list[str] = []
    emr_amt_col = resolve_column(work, "emr20_overpay")
    dir_amt_col = resolve_column(work, "director_limit_amount")

    work["_is_repair"] = repair_form_mask(work).fillna(False).astype(bool)
    if emr_amt_col is not None:
        source_emr = (
            _to_numeric(work[emr_amt_col]).fillna(0.0).clip(lower=0.0)
        )
    else:
        source_emr = pd.Series(0.0, index=work.index)
        warnings.append(
            "Нет колонки ПереплатаЕМР+(безКВ) — "
            "Σ рекомендуемого ЕМР в классах = 0."
        )
    if dir_amt_col is not None:
        source_director = (
            _to_numeric(work[dir_amt_col]).fillna(0.0).clip(lower=0.0)
        )
    else:
        source_director = pd.Series(0.0, index=work.index)
        warnings.append(
            "Нет колонки СогласованнаяСуммаКВ — "
            "Σ рекомендуемой доплаты в классах = 0."
        )

    if "_has_other_costs" in work.columns:
        has_other_costs = bool(work["_has_other_costs"].astype(bool).any())
    else:
        has_other_costs = (
            "_model_payout_amount" in work.columns
            or resolve_column(work, "other_costs") is not None
        )
    if "_model_payout_amount" in work.columns:
        other_costs = _to_numeric(work["_model_payout_amount"])
    else:
        other_costs_col = resolve_column(work, "other_costs")
        if other_costs_col is not None:
            other_costs = _to_numeric(work[other_costs_col])
        else:
            other_costs = pd.Series(0.0, index=work.index)
    if not has_other_costs:
        warnings.append(
            "Нет колонки «Иные затраты» — доплата/инструмент = 0, "
            "классы инструментов не определяются."
        )
    other_costs = other_costs.fillna(0.0).clip(lower=0.0)
    if "_recommended_extra" in work.columns:
        recommended = _to_numeric(work["_recommended_extra"])
    else:
        recommended_col = resolve_column(work, "recommended")
        recommended = (
            _to_numeric(work[recommended_col])
            if recommended_col is not None
            else pd.Series(0.0, index=work.index)
        )
    recommended = recommended.fillna(0.0).clip(lower=0.0)
    if "_result" in work.columns:
        result = _to_numeric(work["_result"])
    else:
        result_col = resolve_column(work, "result_check")
        result = (
            _to_numeric(work[result_col])
            if result_col is not None
            else pd.Series(np.nan, index=work.index)
        )

    is_repair = work["_is_repair"]
    non_repair = ~is_repair
    work["_emr_recommended_amount"] = np.where(
        non_repair.to_numpy(dtype=bool),
        source_emr.to_numpy(dtype=float),
        0.0,
    )
    work["_repair_overpay_amount"] = np.where(
        is_repair.to_numpy(dtype=bool),
        source_emr.to_numpy(dtype=float),
        0.0,
    )
    work["_extra_payout_amount"] = (
        other_costs.to_numpy(dtype=float)
        + work["_repair_overpay_amount"].to_numpy(dtype=float)
    )
    work["_director_recommended_amount"] = np.where(
        non_repair.to_numpy(dtype=bool),
        source_director.to_numpy(dtype=float),
        0.0,
    )

    is_model_result = result.eq(1) & non_repair & has_other_costs
    class_model = is_model_result & other_costs.gt(0)
    class_rules = (
        non_repair
        & has_other_costs
        & (
            (~result.eq(1) & other_costs.gt(0))
            | (is_model_result & other_costs.gt(recommended))
        )
    )
    # Исторический флаг исполнения рекомендации для compliance/ITT:
    # результат модели есть, рекомендация и доплата ненулевые.
    model_rec = (
        non_repair
        & other_costs.gt(0)
        & result.eq(1)
        & recommended.gt(0)
    )
    work["_instrument_applied"] = non_repair & other_costs.gt(0)
    work["_model_rec"] = model_rec
    work["_rules"] = class_rules
    labels = [
        INSTRUMENT_REPAIR
        if repair
        else _instrument_class_label(bool(m), bool(r))
        for repair, m, r in zip(
            is_repair.tolist(),
            class_model.tolist(),
            class_rules.tolist(),
            strict=True,
        )
    ]
    work["_instrument_class"] = labels
    return work, warnings


def _sample_loss_ids(
    sub: pd.DataFrame,
    *,
    k: int = 5,
    seed: int,
) -> str:
    """До k случайных номеров убытков из ячейки (после схлопа — split «; »)."""
    if sub.empty or "_loss" not in sub.columns:
        return ""
    ids: list[str] = []
    for raw in sub["_loss"].astype("string").fillna(""):
        for part in str(raw).split(";"):
            tok = part.strip()
            if tok and tok.casefold() != "nan":
                ids.append(tok)
    uniq = list(dict.fromkeys(ids))
    if not uniq:
        return ""
    rng = np.random.default_rng(int(seed) % (2**32))
    if len(uniq) <= k:
        picked = uniq
    else:
        picked = [str(x) for x in rng.choice(uniq, size=k, replace=False)]
    return "; ".join(picked)


def _instrument_attention_filials(filial: pd.DataFrame) -> pd.DataFrame:
    """Филиалы: доля «без инструментов», gap = control − model (оба знака)."""
    if filial.empty:
        return pd.DataFrame()
    none = filial.loc[
        filial["instrument"].astype(str).eq(INSTRUMENT_NONE)
    ].copy()
    if none.empty:
        return pd.DataFrame()
    wide = none.pivot_table(
        index="filial",
        columns="segment",
        values=["share_of_incidents_pct", "n", "n_incidents"],
        aggfunc="first",
    )
    if wide.empty:
        return pd.DataFrame()
    # flatten MultiIndex columns
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    for col in (
        "share_of_incidents_pct_control",
        "share_of_incidents_pct_model",
        "n_control",
        "n_model",
        "n_incidents_control",
        "n_incidents_model",
    ):
        if col not in wide.columns:
            wide[col] = np.nan
    out = wide.reset_index()
    out["gap_pp"] = (
        out["share_of_incidents_pct_control"]
        - out["share_of_incidents_pct_model"]
    )
    # Оставляем оба знака: gap_pp > 0 — модель чаще назначает инструменты,
    # gap_pp < 0 — реже.
    out = out.loc[
        out["share_of_incidents_pct_model"].notna()
        & out["share_of_incidents_pct_control"].notna()
    ].copy()
    out = out.sort_values("gap_pp", ascending=False)
    return out.rename(
        columns={
            "share_of_incidents_pct_control": "share_none_control_pct",
            "share_of_incidents_pct_model": "share_none_model_pct",
            "n_control": "n_none_control",
            "n_model": "n_none_model",
        }
    )[
        [
            "filial",
            "share_none_control_pct",
            "share_none_model_pct",
            "gap_pp",
            "n_none_control",
            "n_none_model",
            "n_incidents_control",
            "n_incidents_model",
        ]
    ]


def _agreement_instrument_tables(
    frame: pd.DataFrame,
    *,
    sample_losses: int = 5,
    sample_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Соглашения × класс рычага: доли от всех инцидентов и деньги.

    Доли: n класса / N всех инцидентов сегмента (с соглашениями и без).
    Строка «без соглашения» дополняет до 100%. Деньги — по соглашениям
    (классы инструментов) и отдельно по ремонту: Доплата = Иные затраты +
    Разница_СТОА_ЕМР.
    """
    empty = pd.DataFrame()
    if "_instrument_class" not in frame.columns:
        return empty, empty, empty, empty

    work = frame.copy()
    work["_is_agr"] = work["_agreement"].fillna(False).astype(bool)
    if not bool(work["_is_agr"].any()):
        return empty, empty, empty, empty

    def _class_mask(part: pd.DataFrame, cls: str) -> pd.Series:
        is_repair = (
            part["_is_repair"].fillna(False).astype(bool)
            if "_is_repair" in part.columns
            else pd.Series(False, index=part.index)
        )
        if cls == INSTRUMENT_REPAIR:
            return is_repair
        if cls == INSTRUMENT_NO_AGREEMENT:
            return ~part["_is_agr"] & ~is_repair
        return (
            part["_is_agr"]
            & ~is_repair
            & part["_instrument_class"].eq(cls)
        )

    def _share_rows(
        part: pd.DataFrame,
        *,
        segment: str,
    ) -> list[dict[str, Any]]:
        base_n = len(part)
        rows: list[dict[str, Any]] = []
        for cls in INSTRUMENT_SHARE_ORDER:
            mask = _class_mask(part, cls)
            n = int(mask.sum())
            rows.append(
                {
                    "segment": segment,
                    "instrument": cls,
                    "n": n,
                    "n_incidents": base_n,
                    "share_of_incidents_pct": (
                        float(100.0 * n / base_n) if base_n else np.nan
                    ),
                    "n_with_model_payout": int(
                        part.loc[mask, "_model_payout_amount"].gt(0).sum()
                    )
                    if n
                    and cls != INSTRUMENT_NO_AGREEMENT
                    and "_model_payout_amount" in part.columns
                    else 0,
                }
            )
        return rows

    share_rows = _share_rows(work, segment="all")
    for seg in ("control", "model"):
        share_rows.extend(
            _share_rows(work.loc[work["_group"].eq(seg)], segment=seg)
        )
    shares = pd.DataFrame(share_rows)

    agr = work.loc[work["_is_agr"]]
    repair_mask = (
        work["_is_repair"].fillna(False).astype(bool)
        if "_is_repair" in work.columns
        else pd.Series(False, index=work.index)
    )
    money_rows: list[dict[str, Any]] = []
    for seg in ("all", "control", "model"):
        part = agr if seg == "all" else agr.loc[agr["_group"].eq(seg)]
        for cls in INSTRUMENT_CLASS_ORDER:
            sub = part.loc[part["_instrument_class"].eq(cls)]
            money_rows.append(
                {
                    "segment": seg,
                    "instrument": cls,
                    "n": len(sub),
                    "sum_recommended": float(sub["_recommended_extra"].sum())
                    if len(sub)
                    else 0.0,
                    "sum_extra_payout": float(
                        sub["_extra_payout_amount"].sum()
                    )
                    if len(sub)
                    else 0.0,
                    "sum_emr_recommended": float(
                        sub["_emr_recommended_amount"].sum()
                    )
                    if len(sub)
                    else 0.0,
                    "sum_director_recommended": float(
                        sub["_director_recommended_amount"].sum()
                    )
                    if len(sub)
                    else 0.0,
                }
            )
        repair_part = (
            work if seg == "all" else work.loc[work["_group"].eq(seg)]
        )
        repair_part = repair_part.loc[
            repair_mask.reindex(repair_part.index).fillna(False)
        ]
        money_rows.append(
            {
                "segment": seg,
                "instrument": INSTRUMENT_REPAIR,
                "n": len(repair_part),
                "sum_recommended": float(
                    repair_part["_recommended_extra"].sum()
                )
                if len(repair_part)
                else 0.0,
                "sum_extra_payout": float(
                    repair_part["_extra_payout_amount"].sum()
                )
                if len(repair_part)
                else 0.0,
                "sum_emr_recommended": float(
                    repair_part["_emr_recommended_amount"].sum()
                )
                if len(repair_part)
                else 0.0,
                "sum_director_recommended": float(
                    repair_part["_director_recommended_amount"].sum()
                )
                if len(repair_part)
                else 0.0,
            }
        )
    money = pd.DataFrame(money_rows)

    filial_rows: list[dict[str, Any]] = []
    for filial, fpart in work.groupby("_filial", dropna=False):
        filial_s = str(filial)
        for seg in ("control", "model"):
            spart = fpart.loc[fpart["_group"].eq(seg)]
            n_base = len(spart)
            for cls in INSTRUMENT_SHARE_ORDER:
                mask = _class_mask(spart, cls)
                n = int(mask.sum())
                sub = spart.loc[mask]
                cell_seed = sample_seed + zlib.adler32(
                    f"{filial_s}|{seg}|{cls}".encode()
                )
                filial_rows.append(
                    {
                        "filial": filial_s,
                        "segment": seg,
                        "instrument": cls,
                        "n": n,
                        "n_incidents": n_base,
                        "share_of_incidents_pct": (
                            float(100.0 * n / n_base) if n_base else np.nan
                        ),
                        "sample_losses": _sample_loss_ids(
                            sub,
                            k=sample_losses,
                            seed=cell_seed,
                        ),
                        "sum_extra_payout": float(
                            sub["_extra_payout_amount"].sum()
                        )
                        if n and cls != INSTRUMENT_NO_AGREEMENT
                        else 0.0,
                        "sum_emr_recommended": float(
                            sub["_emr_recommended_amount"].sum()
                        )
                        if n and cls != INSTRUMENT_NO_AGREEMENT
                        else 0.0,
                        "sum_director_recommended": float(
                            sub["_director_recommended_amount"].sum()
                        )
                        if n and cls != INSTRUMENT_NO_AGREEMENT
                        else 0.0,
                    }
                )
    filial = pd.DataFrame(filial_rows)
    attention = _instrument_attention_filials(filial)
    return shares, money, filial, attention


def _agreement_funnel_tables(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Воронка: обычное соглашение / с доплатой / без; вызов модели; деньги.

    Обычное соглашение = есть соглашение и инструмент не применялся
    (_instrument_applied = 0: класс без инструментов и фактической доплаты
    нет).
    Группа 2 = не обычное соглашение (без соглашения или с инструментом).
    """
    n_all = len(frame)
    agr = frame["_agreement"].fillna(False).astype(bool)
    topup = frame["_instrument_applied"].fillna(False).astype(bool)
    ordinary = agr & ~topup
    with_topup = agr & topup
    no_agr = ~agr
    group2 = ~ordinary
    called = frame["_model_called"].fillna(False).astype(bool)

    funnel_rows: list[dict[str, Any]] = []

    def add_funnel(
        layer: str,
        stage: str,
        mask: pd.Series,
        *,
        base_n: int,
    ) -> None:
        n = int(mask.sum())
        funnel_rows.append(
            {
                "layer": layer,
                "stage": stage,
                "n": n,
                "share_of_base_pct": (
                    float(100.0 * n / base_n) if base_n else np.nan
                ),
            }
        )

    add_funnel(
        "all",
        "все заявленные инциденты",
        pd.Series(True, index=frame.index),
        base_n=n_all,
    )
    add_funnel(
        "split",
        "обычное соглашение (без доплаты)",
        ordinary,
        base_n=n_all,
    )
    add_funnel(
        "split",
        "соглашение с доплатой",
        with_topup,
        base_n=n_all,
    )
    add_funnel("split", "без соглашения", no_agr, base_n=n_all)
    add_funnel(
        "split", "без обычного соглашения (группа 2)", group2, base_n=n_all
    )

    n_g2 = int(group2.sum())
    add_funnel(
        "group2_call",
        "группа 2 · вызывали модель",
        group2 & called,
        base_n=n_g2,
    )
    add_funnel(
        "group2_call",
        "группа 2 · не вызывали модель",
        group2 & ~called,
        base_n=n_g2,
    )

    called_g2 = group2 & called
    n_called_g2 = int(called_g2.sum())
    for result_val, label in (
        (RESULT_OUT_OF_MODEL, "ответ −100 (не в пилоте / ручеек)"),
        (0, "ответ 0 (нет ПСР)"),
        (1, "ответ 1 (есть ПСР)"),
    ):
        add_funnel(
            "group2_answer",
            f"группа 2 · вызывали · {label}",
            called_g2 & frame["_result"].eq(result_val),
            base_n=n_called_g2,
        )

    money_specs: list[tuple[str, str, pd.Series]] = [
        ("split", "обычное соглашение (без доплаты)", ordinary),
        ("split", "соглашение с доплатой", with_topup),
        ("split", "без соглашения", no_agr),
        ("group2_call", "группа 2 · вызывали модель", group2 & called),
        ("group2_call", "группа 2 · не вызывали модель", group2 & ~called),
        (
            "group2_answer",
            "группа 2 · вызывали · ответ −100",
            called_g2 & frame["_result"].eq(RESULT_OUT_OF_MODEL),
        ),
        (
            "group2_answer",
            "группа 2 · вызывали · ответ 0",
            called_g2 & frame["_result"].eq(0),
        ),
        (
            "group2_answer",
            "группа 2 · вызывали · ответ 1",
            called_g2 & frame["_result"].eq(1),
        ),
    ]
    money_rows: list[dict[str, Any]] = []
    for layer, stage, mask in money_specs:
        part = frame.loc[mask]
        money_rows.append(
            {
                "layer": layer,
                "stage": stage,
                "n": len(part),
                **_money_cell(part),
            }
        )

    return pd.DataFrame(funnel_rows), pd.DataFrame(money_rows)


def _sample_size_guidance(effects: pd.DataFrame) -> pd.DataFrame:
    """Во сколько раз вырастить N, чтобы 95% CI ITT не содержал 0.

    Приближение: полуширина CI сжимается как 1/√k при росте выборки в k раз
    (та же доля model/control и тот же эффект на инцидент).
    """
    if effects.empty or "ult" not in set(effects["horizon"].astype(str)):
        return pd.DataFrame()
    row = effects.loc[effects["horizon"].astype(str).eq("ult")].iloc[0]
    effect = float(row["effect_per_case"])
    ci_low = float(row["ci_low"]) if pd.notna(row.get("ci_low")) else np.nan
    ci_high = float(row["ci_high"]) if pd.notna(row.get("ci_high")) else np.nan
    n_now = (
        float(row["n_weighted"]) if pd.notna(row.get("n_weighted")) else np.nan
    )
    half = (
        (ci_high - ci_low) / 2.0
        if pd.notna(ci_low) and pd.notna(ci_high)
        else np.nan
    )
    already = bool(pd.notna(ci_low) and ci_low > 0)
    if already:
        multiplier = 1.0
        note = "95% CI уже выше 0 — текущего N достаточно по этому критерию."
    elif not pd.notna(effect) or effect <= 0:
        multiplier = np.nan
        note = (
            "Точечный ITT ≤ 0: рост N сам по себе не сделает CI выше 0 "
            "(нужен устойчивый положительный эффект)."
        )
    elif not pd.notna(half) or half <= 0:
        multiplier = np.nan
        note = "Нет валидного bootstrap CI — оценку роста N посчитать нельзя."
    else:
        # нужно effect − half/√k > 0 → k > (half/effect)^2
        multiplier = float((half / effect) ** 2)
        note = (
            "При том же ITT и доле model/control: N_need = N * k, "
            "чтобы нижняя граница 95% CI стала > 0 (приближение 1/sqrt(N))."
        )
    n_need = (
        float(n_now * multiplier)
        if pd.notna(n_now) and pd.notna(multiplier)
        else np.nan
    )
    return pd.DataFrame(
        [
            {
                "horizon": "ult",
                "n_current": n_now,
                "effect_per_case": effect,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_halfwidth": half,
                "already_excludes_0": already,
                "n_multiplier": multiplier,
                "n_needed": n_need,
                "note": note,
            }
        ]
    )


def _attention_filials(
    filial_paths: pd.DataFrame,
    filial_effects: pd.DataFrame,
) -> pd.DataFrame:
    """Филиалы с agreement(control)>agreement(model) или отрицательным ITT."""
    rows: list[dict[str, Any]] = []
    agreement_gap: dict[str, float] = {}
    if not filial_paths.empty and {
        "filial",
        "segment",
        "agreement_share",
    }.issubset(filial_paths.columns):
        pivot = (
            filial_paths.pivot_table(
                observed=False,
                index="filial",
                columns="segment",
                values="agreement_share",
                aggfunc="first",
            )
            .rename_axis(None, axis=1)
            .reset_index()
        )
        for row in pivot.to_dict("records"):
            filial = str(row["filial"])
            control = row.get("control", np.nan)
            model = row.get("model", np.nan)
            if pd.notna(control) and pd.notna(model):
                agreement_gap[filial] = float(control) - float(model)

    if filial_effects.empty:
        return pd.DataFrame(
            columns=[
                "filial",
                "agreement_share_control",
                "agreement_share_model",
                "agreement_gap_pp",
                "negative_effect_horizons",
                "min_effect_control_minus_model",
                "flags",
            ]
        )

    for filial, part in filial_effects.groupby("filial", dropna=False):
        filial_key = str(filial)
        gap = agreement_gap.get(filial_key, np.nan)
        effects = {
            str(row["horizon"]): float(row["effect_control_minus_model"])
            for row in part.to_dict("records")
            if pd.notna(row.get("effect_control_minus_model"))
        }
        negative = [h for h, value in effects.items() if value < 0]
        flags: list[str] = []
        if pd.notna(gap) and gap > 0:
            flags.append("agreement_control_gt_model")
        if negative:
            flags.append("negative_itt")
        if not flags:
            continue
        control_share = np.nan
        model_share = np.nan
        if filial_key in agreement_gap or not filial_paths.empty:
            match = filial_paths.loc[
                filial_paths["filial"].astype(str).eq(filial_key)
            ]
            if not match.empty:
                control_row = match.loc[
                    match["segment"].astype(str).eq("control")
                ]
                model_row = match.loc[match["segment"].astype(str).eq("model")]
                if not control_row.empty:
                    control_share = float(
                        control_row.iloc[0]["agreement_share"]
                    )
                if not model_row.empty:
                    model_share = float(model_row.iloc[0]["agreement_share"])
        rows.append(
            {
                "filial": filial_key,
                "agreement_share_control": control_share,
                "agreement_share_model": model_share,
                "agreement_gap_pp": gap,
                "negative_effect_horizons": ", ".join(negative)
                if negative
                else "",
                "min_effect_control_minus_model": (
                    min(effects.values()) if effects else np.nan
                ),
                "flags": ", ".join(flags),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "filial",
                "agreement_share_control",
                "agreement_share_model",
                "agreement_gap_pp",
                "negative_effect_horizons",
                "min_effect_control_minus_model",
                "flags",
            ]
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["flags", "filial"])
        .reset_index(drop=True)
    )


def _sensitivity(
    frame: pd.DataFrame,
    priors: GroupRetroPriors,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for discount_rate in (0.08, 0.12, 0.16):
        for residual_share in (0.00, 0.07, 0.15):
            outcomes = _add_outcomes(
                frame,
                priors,
                residual_share=residual_share,
                discount_rate=discount_rate,
            )
            _, _, effects = _summaries(outcomes)
            for row in effects.to_dict("records"):
                rows.append(
                    {
                        "discount_rate": discount_rate,
                        "residual_share": residual_share,
                        "horizon": row["horizon"],
                        "effect_per_case": row["effect_per_case"],
                    }
                )
    return pd.DataFrame(rows)


def _seasonal_scaling(
    retro_df: pd.DataFrame,
    current: pd.DataFrame,
    priors: TerminalRetroPriors,
    effects: pd.DataFrame,
    compliance_effects: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    warnings: list[str] = []
    date_col = _resolve_retro_date(retro_df)
    filial_col = _required_existing(
        retro_df, RETRO_FILIAL_CANDIDATES, "FILIAL"
    )
    if date_col is None:
        raise KeyError("Нет даты ретро для сезонной экстраполяции")
    dates = pd.to_datetime(retro_df[date_col], errors="coerce")
    pilot_norm = {value.casefold() for value in priors.pilot.filials}
    is_pilot = _normalize_text(retro_df[filial_col]).isin(pilot_norm)
    season_source = pd.DataFrame(
        {
            "date": dates,
            "is_pilot": is_pilot,
        }
    ).dropna(subset=["date"])
    pilot_source = season_source.loc[season_source["is_pilot"]].copy()
    pilot_source["year"] = pilot_source["date"].dt.year
    pilot_source["month"] = pilot_source["date"].dt.month
    complete_years = [
        int(year)
        for year, part in pilot_source.groupby("year")
        if part["month"].nunique() == 12
    ]
    if complete_years:
        pilot_source = pilot_source.loc[
            pilot_source["year"].isin(complete_years)
        ]
    else:
        warnings.append(
            "Для сезонности нет полного ретро-года; "
            "использованы все доступные годы."
        )
    seasonal_counts = (
        pilot_source.groupby(["year", "month"])
        .size()
        .rename("n_month")
        .reset_index()
    )
    annual_counts = (
        pilot_source.groupby("year").size().rename("n_year").reset_index()
    )
    seasonal_counts = seasonal_counts.merge(
        annual_counts, on="year", how="left"
    )
    seasonal_counts["share"] = (
        seasonal_counts["n_month"] / seasonal_counts["n_year"]
    )
    shares = seasonal_counts.groupby("month")["share"].mean()
    shares = shares.reindex(range(1, 13), fill_value=0.0)
    if shares.sum() <= 0:
        raise ValueError("Не удалось рассчитать сезонные доли")
    shares = shares / shares.sum()

    observed_dates = current["_application_date"].dropna()
    observed_start = observed_dates.min().normalize()
    observed_end = observed_dates.max().normalize()
    coverage = {month: 0.0 for month in range(1, 13)}
    for period in pd.period_range(observed_start, observed_end, freq="M"):
        month_start = max(observed_start, period.start_time.normalize())
        month_end = min(observed_end, period.end_time.normalize())
        observed_days = max(0, (month_end - month_start).days + 1)
        coverage[period.month] += observed_days / period.days_in_month
    seasonal_exposure = sum(
        coverage[month] * float(shares.loc[month]) for month in range(1, 13)
    )
    if seasonal_exposure <= 0:
        raise ValueError("Сезонная экспозиция равна нулю")

    n_observed = len(current)
    n_model_obs = int(current["_group"].eq("model").sum())
    share_model = float(current["_group"].eq("model").mean())
    n_pilot_eligible_year = n_observed / seasonal_exposure
    n_model_year_current = share_model * n_pilot_eligible_year
    n_model_year_full = n_pilot_eligible_year

    volume_source = season_source.assign(year=season_source["date"].dt.year)
    if complete_years:
        volume_source = volume_source.loc[
            volume_source["year"].isin(complete_years)
        ]
    counts = (
        volume_source.groupby(["year", "is_pilot"])
        .size()
        .unstack(fill_value=0)
    )
    pilot_annual = float(counts.get(True, pd.Series(dtype=float)).mean())
    nonpilot_annual = float(counts.get(False, pd.Series(dtype=float)).mean())
    volume_ratio = nonpilot_annual / pilot_annual if pilot_annual > 0 else 0.0
    amount_col = _required_existing(
        retro_df,
        ("TARGET_FREQ_AMOUNT",),
        "TARGET_FREQ_AMOUNT",
    )
    amount = _to_numeric(retro_df[amount_col]).fillna(0.0).clip(lower=0.0)
    valid_filial = retro_df[filial_col].notna()
    pilot_mean_psr = float(amount[is_pilot].mean())
    nonpilot_mean_psr = float(amount[~is_pilot & valid_filial].mean())
    risk_ratio = (
        nonpilot_mean_psr / pilot_mean_psr if pilot_mean_psr > 0 else 0.0
    )
    network_multiplier = 1.0 + volume_ratio * risk_ratio

    seasonal_rows = [
        {
            "month": month,
            "retro_share": float(shares.loc[month]),
            "observed_coverage": coverage[month],
            "exposure_contribution": coverage[month]
            * float(shares.loc[month]),
        }
        for month in range(1, 13)
    ]
    effect_idx = effects.set_index("horizon")
    effect_map = effect_idx["effect_per_case"].to_dict()
    ci_low_map = (
        effect_idx["ci_low"].to_dict()
        if "ci_low" in effect_idx.columns
        else {}
    )
    ci_high_map = (
        effect_idx["ci_high"].to_dict()
        if "ci_high" in effect_idx.columns
        else {}
    )
    compliance_map = compliance_effects.set_index("horizon")[
        "effect_per_case"
    ].to_dict()
    annual_rows = []
    for horizon in ("ult",):
        effect = float(effect_map[horizon])
        effect_100 = float(compliance_map[horizon])
        # Экономия от назначения в model: ITT × число model-кейсов (не N_obs).
        scale_window = float(n_model_obs)
        scale_pilot_current = n_model_year_current
        scale_pilot_full = n_model_year_full
        scale_network_current = n_model_year_current * network_multiplier
        scale_network_full = n_model_year_full * network_multiplier
        ci_low = float(ci_low_map.get(horizon, np.nan))
        ci_high = float(ci_high_map.get(horizon, np.nan))
        annual_rows.append(
            {
                "horizon": horizon,
                "effect_per_case": effect,
                "effect_100_compliance": effect_100,
                "seasonal_exposure": seasonal_exposure,
                "N_obs": float(n_observed),
                "N_model_obs": float(n_model_obs),
                "share_model": share_model,
                "N_pilot_eligible_year": n_pilot_eligible_year,
                "N_pilot_model_year_current": n_model_year_current,
                "N_pilot_model_year_full": n_model_year_full,
                "volume_ratio_nonpilot": volume_ratio,
                "risk_ratio_nonpilot": risk_ratio,
                "network_multiplier": network_multiplier,
                "annual_window": effect * scale_window,
                "annual_window_ci_low": ci_low * scale_window,
                "annual_window_ci_high": ci_high * scale_window,
                "annual_pilot_current": effect * scale_pilot_current,
                "annual_pilot_full": effect * scale_pilot_full,
                "annual_pilot_full_ci_low": ci_low * scale_pilot_full,
                "annual_pilot_full_ci_high": ci_high * scale_pilot_full,
                "effect_per_case_nonpilot": effect * risk_ratio,
                "annual_network_current": effect * scale_network_current,
                "annual_network_current_ci_low": ci_low
                * scale_network_current,
                "annual_network_current_ci_high": ci_high
                * scale_network_current,
                "annual_network_full": effect * scale_network_full,
                "annual_network_full_ci_low": ci_low * scale_network_full,
                "annual_network_full_ci_high": ci_high * scale_network_full,
                "annual_network_full_compliance": (
                    effect_100 * scale_network_full
                ),
            }
        )
    return pd.DataFrame(annual_rows), pd.DataFrame(seasonal_rows), warnings


def _data_quality(
    frame: pd.DataFrame,
    contract: dict[str, str],
) -> pd.DataFrame:
    rows_per_loss = frame.groupby("_loss", dropna=False).size()
    duplicate_losses = rows_per_loss.gt(1)
    payment = frame["_paid_to_date"]
    unique_loss_payment = (
        frame[["_loss", "_paid_to_date"]]
        .drop_duplicates()["_paid_to_date"]
        .sum()
    )
    multiple_psr = (
        frame[["_psr_pretension", "_psr_fu", "_psr_court"]].gt(0).sum(axis=1)
        > 1
    )
    metrics = {
        "n_rows": len(frame),
        "n_unique_losses": frame["_loss"].nunique(dropna=False),
        "n_unique_incidents": frame["_incident"].nunique(dropna=False),
        "unit_is_incident": True,
        "mean_losses_per_incident": float(frame["_n_losses_collapsed"].mean())
        if "_n_losses_collapsed" in frame.columns
        else 1.0,
        "losses_with_multiple_rows": int(duplicate_losses.sum()),
        "extra_rows_vs_one_row_per_loss": int(
            (rows_per_loss - 1).clip(lower=0).sum()
        ),
        "exact_duplicate_rows": int(frame.duplicated(keep=False).sum()),
        "payment_raw_sum": float(payment.sum()),
        "payment_possible_inflation": float(
            payment.sum() - unique_loss_payment
        ),
        "payment_minus_to_pay_sum": float(
            (frame["_paid_to_date"] - frame["_to_pay"]).sum()
        ),
        "payment_to_pay_mismatch_rows": int(
            frame["_paid_to_date"].ne(frame["_to_pay"]).sum()
        ),
        "missing_payment": int(frame["_paid_missing"].sum()),
        "missing_od": int(frame["_od_missing"].sum()),
        "rows_with_multiple_psr_components": int(multiple_psr.sum()),
        "observed_psr_gt_paid": int(
            frame["_observed_psr"].gt(frame["_paid_to_date"]).sum()
        ),
        "max_age_days": int(frame["_age_days"].max()),
        "observation_start": frame["_application_date"]
        .min()
        .date()
        .isoformat(),
        "observation_end": frame["_application_date"].max().date().isoformat(),
        "n_model": int(frame["_group"].eq("model").sum()),
        "n_control": int(frame["_group"].eq("control").sum()),
        "n_filials": frame["_filial"].nunique(dropna=False),
    }
    rows = [{"metric": key, "value": value} for key, value in metrics.items()]
    rows.extend(
        {
            "metric": f"column:{key}",
            "value": value,
        }
        for key, value in contract.items()
    )
    return pd.DataFrame(rows)


def estimate_agreement_instruments(
    monitoring_df: pd.DataFrame,
    *,
    t_calc: str | pd.Timestamp | None = None,
) -> AgreementInstrumentsResult:
    """Только соглашения × рычаги доплаты — без ретро, ITT и bootstrap.

    Тот же контракт выборки, что у полного мониторинга (дедуп, схлоп,
    pilot без Арх/Марийска, model/control), но без Yult и годовых сценариев.
    """
    current, contract, warnings = _prepare_monitoring_contract(
        monitoring_df,
        t_calc=t_calc,
    )
    (
        agreement_instruments,
        agreement_instruments_money,
        agreement_instruments_by_filial,
        agreement_instruments_attention,
    ) = _agreement_instrument_tables(current)
    if agreement_instruments.empty:
        warnings.append(
            "Нет строк для классов соглашений "
            "(нет соглашений или пустая ITT-выборка)."
        )
    if not agreement_instruments_attention.empty:
        warnings.append(
            "Филиалы: доля «без инструментов» (gap control − model): "
            + ", ".join(
                agreement_instruments_attention["filial"].astype(str).tolist()
            )
        )
    calc_date = (
        pd.Timestamp(t_calc).normalize()
        if t_calc is not None
        else pd.Timestamp.today().normalize()
    )
    return AgreementInstrumentsResult(
        frame=current,
        agreement_instruments=agreement_instruments,
        agreement_instruments_money=agreement_instruments_money,
        agreement_instruments_by_filial=agreement_instruments_by_filial,
        agreement_instruments_attention=agreement_instruments_attention,
        contract=contract,
        t_calc=calc_date,
        warnings=warnings,
    )


def estimate_monitoring_effect(
    monitoring_df: pd.DataFrame,
    retro_df: pd.DataFrame,
    *,
    t_calc: str | pd.Timestamp | None = None,
    residual_share: float = 0.07,
    discount_rate: float = 0.12,
    lookback_years: float | None = 2.0,
    retro_as_of: str | pd.Timestamp | None = RETRO_AS_OF_DEFAULT,
    bootstrap_iterations: int = 1000,
    bootstrap_compliance_iterations: int = 200,
    bootstrap_seed: int = 42,
    bootstrap_n_jobs: int | None = -1,
) -> MonitoringEffectResult:
    """Выполнить ITT, compliance-сценарии, CI и сезонную экстраполяцию."""
    priors = compute_terminal_priors(
        retro_df,
        pilot_filials=PILOT_FILIALS,
        lookback_years=lookback_years,
        as_of=retro_as_of,
    )
    return _estimate_monitoring_effect(
        monitoring_df,
        retro_df,
        priors=priors,
        t_calc=t_calc,
        residual_share=residual_share,
        discount_rate=discount_rate,
        lookback_years=lookback_years,
        retro_as_of=retro_as_of,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_compliance_iterations=bootstrap_compliance_iterations,
        bootstrap_seed=bootstrap_seed,
        bootstrap_n_jobs=bootstrap_n_jobs,
    )


def _estimate_monitoring_effect(
    monitoring_df: pd.DataFrame,
    retro_df: pd.DataFrame,
    *,
    priors: TerminalRetroPriors,
    t_calc: str | pd.Timestamp | None = None,
    residual_share: float = 0.07,
    discount_rate: float = 0.12,
    lookback_years: float | None = 2.0,
    retro_as_of: str | pd.Timestamp | None = RETRO_AS_OF_DEFAULT,
    bootstrap_iterations: int = 1000,
    bootstrap_compliance_iterations: int = 200,
    bootstrap_seed: int = 42,
    bootstrap_n_jobs: int | None = -1,
) -> MonitoringEffectResult:
    """Та же оценка с заранее рассчитанными терминальными priors."""
    if not 0 <= residual_share <= 1:
        raise ValueError("residual_share должен быть в [0, 1]")
    if discount_rate <= -1:
        raise ValueError("discount_rate должен быть больше -1")

    current, contract, warnings = _prepare_monitoring_contract(
        monitoring_df,
        t_calc=t_calc,
    )
    pilot_filials = PILOT_FILIALS
    current = _add_outcomes(
        current,
        priors.pilot,
        residual_share=residual_share,
        discount_rate=discount_rate,
    )
    group_summary, filial_effects, effects = _summaries(current)

    ci, bootstrap_samples = _bootstrap_ci(
        current,
        retro_df,
        pilot_filials=pilot_filials,
        lookback_years=lookback_years,
        as_of=retro_as_of,
        residual_share=residual_share,
        discount_rate=discount_rate,
        iterations=bootstrap_iterations,
        seed=bootstrap_seed,
        progress_desc="bootstrap ITT",
        n_jobs=bootstrap_n_jobs,
    )
    effects = effects.merge(ci, on="horizon", how="left")

    compliance_a = _compliance_a(current)
    recommended_extra_summary = _recommended_extra_summary(current)
    payment_descriptives = _payment_descriptives(current)
    sample_size_guidance = _sample_size_guidance(effects)
    agreement_funnel, agreement_funnel_money = _agreement_funnel_tables(
        current
    )
    (
        agreement_instruments,
        agreement_instruments_money,
        agreement_instruments_by_filial,
        agreement_instruments_attention,
    ) = _agreement_instrument_tables(current)
    if not agreement_instruments_attention.empty:
        warnings.append(
            "Филиалы: доля «без инструментов» (gap control − model): "
            + ", ".join(
                agreement_instruments_attention["filial"].astype(str).tolist()
            )
        )
    current_100 = _add_outcomes(
        current,
        priors.pilot,
        residual_share=residual_share,
        discount_rate=discount_rate,
        compliance_100=True,
    )
    _, _, compliance_b = _summaries(current_100, suffix="_100")
    compliance_b["scenario"] = "100% compliance for model result=1"
    compliance_ci, bootstrap_compliance_samples = _bootstrap_ci(
        current,
        retro_df,
        pilot_filials=pilot_filials,
        lookback_years=lookback_years,
        as_of=retro_as_of,
        residual_share=residual_share,
        discount_rate=discount_rate,
        iterations=bootstrap_compliance_iterations,
        seed=bootstrap_seed + 1,
        compliance_100=True,
        progress_desc="bootstrap compliance-100",
        n_jobs=bootstrap_n_jobs,
    )
    compliance_b = compliance_b.merge(compliance_ci, on="horizon", how="left")

    sensitivity = _sensitivity(current, priors.pilot)
    annual, seasonality, season_warnings = _seasonal_scaling(
        retro_df,
        current,
        priors,
        effects,
        compliance_b,
    )
    warnings.extend(season_warnings)
    for group_priors in (priors.pilot, priors.nonpilot):
        if group_priors.n_positive < 30:
            warnings.append(
                f"В ретро-группе {group_priors.group} только "
                f"{group_priors.n_positive} положительных ПСР (<30)."
            )
    warnings.append(
        "Масштабирование на сеть является сценарным, а не экспериментальным."
    )
    missing_strata = set(current["_filial"].astype(str)) - set(
        filial_effects.dropna(subset=["effect_control_minus_model"])[
            "filial"
        ].astype(str)
    )
    if missing_strata:
        warnings.append(
            "Без пары model/control и исключены из ITT-взвешивания филиалы: "
            + ", ".join(sorted(missing_strata))
        )
    data_quality = _data_quality(current, contract)
    quality = data_quality.set_index("metric")["value"].to_dict()
    if int(quality["observed_psr_gt_paid"]) > 0:
        warnings.append(
            "Есть строки, где observed_PSR больше СуммаПлатежа; "
            "проверьте состав кассового факта."
        )
    if int(quality["losses_with_multiple_rows"]) > 0:
        warnings.append(
            "Есть повторяющиеся номера убытков. "
            "Они не удалены согласно контракту."
        )
    if int(quality["payment_to_pay_mismatch_rows"]) > 0:
        warnings.append(
            "СуммаПлатежа отличается от СуммаКВыплате хотя бы в одной строке; "
            "в outcome используется только СуммаПлатежа."
        )

    path_raw, filial_raw = _itt_path_shares(current)
    path_shares = shares_as_percent(path_raw)
    filial_paths = shares_as_percent(filial_raw)
    attention = _attention_filials(filial_paths, filial_effects)
    if not attention.empty:
        warnings.append(
            "Филиалы на внимании "
            "(agreement control>model и/или отрицательный ITT): "
            + ", ".join(attention["filial"].astype(str).tolist())
        )

    calc_date = (
        pd.Timestamp(t_calc).normalize()
        if t_calc is not None
        else pd.Timestamp.today().normalize()
    )
    return MonitoringEffectResult(
        frame=current_100,
        priors=priors,
        effect_summary=effects,
        group_summary=group_summary,
        filial_effects=filial_effects,
        compliance_a=compliance_a,
        compliance_b=compliance_b,
        sensitivity=sensitivity,
        annual_summary=annual,
        seasonality=seasonality,
        data_quality=data_quality,
        path_shares=path_shares,
        filial_path_shares=filial_paths,
        attention_filials=attention,
        recommended_extra_summary=recommended_extra_summary,
        payment_descriptives=payment_descriptives,
        sample_size_guidance=sample_size_guidance,
        agreement_funnel=agreement_funnel,
        agreement_funnel_money=agreement_funnel_money,
        agreement_instruments=agreement_instruments,
        agreement_instruments_money=agreement_instruments_money,
        agreement_instruments_by_filial=agreement_instruments_by_filial,
        agreement_instruments_attention=agreement_instruments_attention,
        contract=contract,
        t_calc=calc_date,
        discount_rate=discount_rate,
        residual_share=residual_share,
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_compliance_iterations=bootstrap_compliance_iterations,
        bootstrap_samples=bootstrap_samples,
        bootstrap_compliance_samples=bootstrap_compliance_samples,
        warnings=warnings,
    )


__all__ = [
    "COURT_FEE_DEFAULT",
    "FU_FEE_DEFAULT",
    "HORIZONS",
    "HORIZON_SPECS",
    "PILOT_FILIALS",
    "RESULT_OUT_OF_MODEL",
    "RETRO_AS_OF_DEFAULT",
    "ULTIMATE_HORIZON_DAYS",
    "VITRINA_TABLE_DEFAULT",
    "AgreementInstrumentsResult",
    "GroupRetroPriors",
    "MonitoringEffectResult",
    "TerminalRetroPriors",
    "aggregate_monitoring_by_loss",
    "build_synthetic_claims_excel",
    "collapse_monitoring_to_incident",
    "compute_terminal_priors",
    "estimate_agreement_instruments",
    "estimate_monitoring_effect",
    "filter_retro_lookback",
    "format_money",
    "load_monitoring_frame",
]
