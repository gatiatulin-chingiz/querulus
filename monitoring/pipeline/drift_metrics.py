"""PSI/KL/JS и статистики дрейфа: независимый расчёт.

Почему свой модуль (найдено аудитом 2026-12-01):

* ``compute_probs()`` в ``outboxml.datadrift`` кладёт последним "бином" СРЕДНЕЕ
  признака (``data.sum() / N``), а не долю NaN. Сравнение средних попадает в
  PSI: для денежного признака без дрейфа PSI = 1288 при корректных ~0.4,
  потому что вклад ``(μ_train − μ_prod)·ln(μ_train/μ_prod)`` растёт с
  масштабом значений.
* NaN-дрейф не виден: доля пропусков только разбавляет среднее.
* ``np.histogram`` по рёбрам train отбрасывает prod вне диапазона train.
* KL/JS строятся на другом разбиении (``n=e``) и на "вероятностях", сумма
  которых ≠ 1 (KL=206 и JS>ln2 на одинаковых распределениях).

Здесь: квантильные рёбра train с ±inf на краях + отдельный NaN-бин;
число бинов адаптируется к меньшей выборке (иначе сотня бинов на ~100
prod-строках даёт PSI из одних пустых бинов); вероятности сглаживаются
(α=0.5), поэтому суммы = 1, а KL/JS конечны и JS ≤ ln2.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_EPS = 1e-6
_NAN_LABEL = "<NaN>"
_ALPHA = 0.5
_MIN_BINS = 10
_SAMPLES_PER_BIN = 20

# pd.cut-интервал: train в памяти — pd.Interval ("(0.0, 45.0]"), model_output
# в JSON — строка того же вида, но форматирование краёв может отличаться
# ("(0, 45]" vs "(0.0, 45.0]"). Приводим обе стороны к одному виду.
_INTERVAL_RE = re.compile(
    r"^\s*([\[(])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([\])])\s*$"
)


def _fmt_edge(value: Any) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else repr(number)


def _canonical_label(value: Any) -> Any:
    """Interval / "(0.0, 45.0]" → единый "(0, 45]" (или значение как есть)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return np.nan
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Interval):
        left = "[" if value.closed in ("left", "both") else "("
        right = "]" if value.closed in ("right", "both") else ")"
        return (
            f"{left}{_fmt_edge(value.left)}, {_fmt_edge(value.right)}{right}"
        )
    if isinstance(value, str):
        match = _INTERVAL_RE.match(value)
        if match:
            left, lo, hi, right = match.groups()
            return f"{left}{_fmt_edge(lo)}, {_fmt_edge(hi)}{right}"
        return value
    return str(value)


def _label_series(series: pd.Series) -> pd.Series:
    """Канонические метки категорий + ``<NaN>`` вместо пропусков."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    return series.map(_canonical_label).astype("string").fillna(_NAN_LABEL)


# =============================================================================
# Подготовка выборок
# =============================================================================


def _looks_numeric(series: pd.Series) -> bool:
    """Числа в object-колонке после JSON-разворота — не категории."""
    if pd.api.types.is_numeric_dtype(series.dtype):
        return True
    values = series.dropna()
    if values.empty:
        return False
    try:
        pd.to_numeric(values)
    except (TypeError, ValueError):
        return False
    return True


def _is_categorical(series: pd.Series, explicit: bool) -> bool:
    if explicit:
        return True
    if isinstance(series.dtype, pd.CategoricalDtype):
        return True
    return not _looks_numeric(series)


def _smooth(counts: np.ndarray, n: int, alpha: float = _ALPHA) -> np.ndarray:
    """Additive smoothing: пустые бины получают массу, суммы = 1."""
    bins = len(counts)
    if bins == 0:
        return np.array([])
    if n <= 0:
        return np.full(bins, 1.0 / bins)
    return (counts + alpha) / (n + alpha * bins)


def _effective_bins(train: pd.Series, prod: pd.Series, n_bins: int) -> int:
    """Не больше одного бина на ~20 наблюдений меньшей выборки."""
    smaller = min(
        pd.to_numeric(train, errors="coerce").notna().sum(),
        pd.to_numeric(prod, errors="coerce").notna().sum(),
    )
    if smaller <= 0:
        return _MIN_BINS
    return int(min(n_bins, max(_MIN_BINS, smaller // _SAMPLES_PER_BIN)))


def _cat_shares(
    train: pd.Series, prod: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Доли значений по объединению категорий train∪prod (NaN — метка)."""
    tr = _label_series(train)
    pr = _label_series(prod)
    cats = sorted(set(tr.unique()) | set(pr.unique()))
    p = tr.value_counts().reindex(cats, fill_value=0).to_numpy(dtype=float)
    q = pr.value_counts().reindex(cats, fill_value=0).to_numpy(dtype=float)
    return _smooth(p, len(tr)), _smooth(q, len(pr))


def _numeric_edges(train: pd.Series, n_bins: int) -> np.ndarray:
    """Квантили train с ±inf: prod вне диапазона не теряется."""
    values = pd.to_numeric(train, errors="coerce").dropna()
    values = values[np.isfinite(values)].to_numpy(dtype=float)
    if values.size == 0 or n_bins < 1:
        return np.array([-np.inf, np.inf])
    if np.unique(values).size == 1:
        value = values[0]
        return np.unique([-np.inf, value, np.nextafter(value, np.inf), np.inf])
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if edges.size < 2:
        return np.array([-np.inf, np.inf])
    return edges


def _numeric_shares(series: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Доли по бинам + отдельный бин доли NaN; сумма = 1."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    counts, _ = np.histogram(values[~np.isnan(values)], bins=edges)
    nan_count = int(np.isnan(values).sum())
    return _smooth(np.append(counts, nan_count).astype(float), len(values))


# =============================================================================
# Дивергенции
# =============================================================================


def psi(p: np.ndarray, q: np.ndarray) -> float:
    """PSI = Σ (q−p)·ln(q/p); нули закрываются eps, NaN-бин — обычный бин."""
    p = np.clip(np.asarray(p, dtype=float), _EPS, None)
    q = np.clip(np.asarray(q, dtype=float), _EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p‖q); p=0 вклад не даёт, q=0 закрывается eps."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    if not mask.any():
        return 0.0
    q_safe = np.clip(q[mask], _EPS, None)
    return float(np.sum(p[mask] * np.log(p[mask] / q_safe)))


def js(p: np.ndarray, q: np.ndarray) -> float:
    """JS-дивергенция (симметричная, ≤ ln 2)."""
    p = np.clip(np.asarray(p, dtype=float), _EPS, None)
    q = np.clip(np.asarray(q, dtype=float), _EPS, None)
    p = p / p.sum()
    q = q / q.sum()
    m = (p + q) / 2.0
    return float(
        0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
    )


# =============================================================================
# Метрики по фичам
# =============================================================================


def compute_metrics(
    x_train: pd.DataFrame,
    x_prod: pd.DataFrame,
    *,
    n_bins: int = 100,
    categorical_columns: Iterable[str] = (),
) -> tuple[pd.DataFrame, dict[Any, str]]:
    """PSI/KL/JS по общим колонкам; тип — по dtype или явному списку.

    Возвращает (DataFrame[col, PSI, KL, JS] в порядке колонок train,
    types_dict {col: "NUMERICAL"|"CATEGORICAL"}).
    """
    cat_set = {str(c) for c in categorical_columns}
    rows: list[tuple[Any, float, float, float]] = []
    types: dict[Any, str] = {}
    for col in x_train.columns:
        if col not in x_prod.columns:
            continue
        train = x_train[col]
        prod = x_prod[col]
        if isinstance(train, pd.DataFrame) or isinstance(prod, pd.DataFrame):
            logger.error(
                "drift metrics skipped duplicate column || col=%s", col
            )
            continue
        categorical = _is_categorical(
            train, str(col) in cat_set
        ) or _is_categorical(prod, str(col) in cat_set)
        types[col] = "CATEGORICAL" if categorical else "NUMERICAL"
        try:
            if categorical:
                p, q = _cat_shares(train, prod)
            else:
                edges = _numeric_edges(
                    train, _effective_bins(train, prod, n_bins)
                )
                p = _numeric_shares(train, edges)
                q = _numeric_shares(prod, edges)
            rows.append((col, psi(p, q), kl(p, q), js(p, q)))
        except (
            Exception
        ) as exc:  # как review(): колонка пропускается, расчёт живёт
            logger.error("drift metrics failed || col=%s || %s", col, exc)
    return pd.DataFrame(rows, columns=["col", "PSI", "KL", "JS"]), types


# =============================================================================
# Статистики по декодированным значениям (labels)
# =============================================================================


def _py_scalar(value: Any) -> Any:
    """numpy-скаляр → Python без ``np.float32(0.9)`` в отчёте."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return float(f"{value:.7g}")
    return value


def _mode(series: pd.Series) -> Any:
    values = series.mode(dropna=False)
    return _py_scalar(values.iloc[0]) if len(values) else None


def _mean(series: pd.Series, categorical: bool) -> float:
    if categorical:
        return float("nan")
    values = pd.to_numeric(series, errors="coerce")
    return float(values.mean()) if values.notna().any() else float("nan")


def _diff_str(left: pd.Series, right: pd.Series, limit: int) -> str:
    uniq_left = {_py_scalar(v) for v in left.unique() if not pd.isna(v)}
    uniq_right = {_py_scalar(v) for v in right.unique() if not pd.isna(v)}
    diff = sorted(uniq_left - uniq_right, key=str)
    return str(diff)[:limit]


def _column_stats(
    base: pd.Series,
    control: pd.Series,
    *,
    categorical: bool,
    dif_len: int,
) -> dict[str, Any]:
    return {
        "TYPE": "CATEGORICAL" if categorical else "NUMERICAL",
        "NaN_train": base.isna().mean(),
        "NaN_test": control.isna().mean(),
        "uniq_train": base.nunique(dropna=False),
        "uniq_test": control.nunique(dropna=False),
        "mode_train": _mode(base),
        "mode_test": _mode(control),
        "mean_train": _mean(base, categorical),
        "mean_test": _mean(control, categorical),
        "dif_train": _diff_str(base, control, dif_len),
        "dif_test": _diff_str(control, base, dif_len),
    }


_STAT_COLUMNS = (
    "TYPE",
    "NaN_train",
    "NaN_test",
    "uniq_train",
    "uniq_test",
    "mode_train",
    "mode_test",
    "mean_train",
    "mean_test",
    "dif_train",
    "dif_test",
)


def decoded_stats(
    out: pd.DataFrame,
    base: pd.DataFrame,
    control: pd.DataFrame,
    *,
    categorical_columns: Iterable[str] = (),
    types: dict[Any, str] | None = None,
    dif_len: int = 100,
) -> pd.DataFrame:
    """TYPE/NaN/uniq/mode/mean/dif по декодированным значениям.

    ``out`` — результат compute_metrics (колонка ``col`` задаёт порядок).
    """
    types = types or {}
    cat_set = {str(c) for c in categorical_columns}
    stats: list[dict[str, Any]] = []
    for col in out["col"]:
        if col not in base.columns or col not in control.columns:
            stats.append({})
            continue
        categorical = col in cat_set or types.get(col) == "CATEGORICAL"
        try:
            stats.append(
                _column_stats(
                    base[col],
                    control[col],
                    categorical=categorical,
                    dif_len=dif_len,
                )
            )
        except Exception as exc:
            logger.error("drift stats failed || col=%s || %s", col, exc)
            stats.append({})
    frame = pd.DataFrame(stats, columns=list(_STAT_COLUMNS))
    return pd.concat([out.reset_index(drop=True), frame], axis=1)
