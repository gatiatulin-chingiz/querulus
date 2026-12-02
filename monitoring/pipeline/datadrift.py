"""DataDrift: Hive reference (main+second) + Oracle маршруты → Querulus_DataDrift.

Источники:
  * train — Hive raw → ``train_filter`` → ``prepare_dataset`` (clf+rg),
    как у сервиса; для rg дополнительно ``sev_target_range``
    (``TARGET_SEV.between(1, 1.5e6)`` для main; иначе ``column_target > 0``);
  * prod — Oracle ``spr_uu_json_log``, маршруты ``_DRIFT_ROUTES``:
      - ``input`` — сырой JSON запроса ОИСУУ → SPR (список словарей);
        фильтры prod-строк (филиал по названиям, GIBDD) и
        ``prepare_dataset`` clf/rg — та же закодированная плоскость, что train;
      - ``model`` — уже закодированный output ответа модели
        (main/second_response.df.output), без повторного prepare;
  * PSI/KL/JS — движок из ``config.DEFAULT_DRIFT_ENGINE`` (env ``DRIFT_ENGINE``):
    ``native`` — ``pipeline.drift_metrics`` (квантильные бины + NaN-бин);
    ``mldataworker`` — ``mldataworker.datadrift.DataDrift`` тем же вызовом,
    что архивный ``MonitoringManager`` (архив datadrift_*_calc/main.py):
    ``DataDrift(...).report(X_train, X_test)``; если в сборке только новый
    API — ``review(DataContext)``. Числа движков несравнимы — при
    переключении чистить историю таблицы;
  * история — скользящие окна ``_DRIFT_WINDOW_DAYS`` дней по ``time_stamp``:
    PSI точки на дату D — на prod-строках ``D-13 … D`` (``date`` = последний
    день окна), поэтому в Grafana видно, как дрифт менялся. Сегодняшний
    (неполный) день и дни, уже лежащие в таблице по всем моделям,
    пропускаются; guard (date/model_name/track) не даёт дублей;
  * ``dif_*`` / ``mode_*`` — после decode code→label по ``replace``
    из pickle (человекочитаемо; cats: strip+casefold);
  * фичи — из pickle ``model_config`` (или override ``config.features``),
    shared clf∩rg → ``*__rg`` как в integration; ∩ train ∩ prod;
    пропуски → ALERT в логе.

Pickle: ``model_config`` для prepare + обратного ``replace``
(``pipeline/models/`` или ``DRIFT_MODELS_DIR``).

Своп main/second моделей: меняются только slot/stem/hive/pickle в
``DEFAULT_DRIFT_MODELS`` — маршруты и код от slot не зависят.

Kerberos: ``kinit`` в DAG до ``make automl``.
Synthetic — ``local/synthetic/run_datadrift.py``.
"""
from __future__ import annotations

import logging
import os
import pickle
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

_PIPELINE_ROOT = Path(__file__).resolve().parent
if str(_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_ROOT))
import _bootstrap_path  # noqa: F401 — monorepo + standalone GitLab clone

from pipeline.config import FILIALS
from pipeline.settings import Settings, load_settings
from pipeline.db import (
    connect_oracle,
    expand_querulus_model_output,
    expand_querulus_request_features,
    query_spr_uu_json_log,
)
from pipeline.write_sql import get_engine, write_append_guarded

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("datadrift")

# Мета-колонки не участвуют в PSI (это ярлыки модели/трека, не фичи)
META_COLS = {"stem", "slot", "track", "run_date", "model_label", "model_name", "model_version"}
# Pickle stem → [clf, rg]; см. pipeline/models/README.md
_DEFAULT_MODELS_DIR = _PIPELINE_ROOT / "models"

# ГИБДД-заявки не идут в дрифт. Колонка одна на всех маршрутах — в коде,
# в config только филиалы. В output 0/1 → decode code→label по pickle.
_GIBDD_COL = "EVENT_CREATED_BY_GIBDD_FLAG"
_GIBDD_EXCLUDE = ("Да",)
# Колонка филиала тоже общая для всех маршрутов: в config только список.
_FILIAL_COL = "FILIAL"

# Скользящее окно точки дрифта, дней; дата точки = последний день окна.
_DRIFT_WINDOW_DAYS = 14

# Маршруты spr_uu_json_log → отдельный track в Querulus_DataDrift:
#   input — сырой JSON запроса ОИСУУ → prepare_dataset (clf/rg), как train;
#   model_output — уже закодированный df.output ответа модели.
_DRIFT_ROUTES: tuple[dict, ...] = (
    {
        "track": "input",
        "kind": "input",
        "system_from": "ОИСУУ",
        "system_to": "SPR_UU::QUERULUS",
    },
    {
        "track": "model_output",
        "kind": "model",
        "system_from": "MODEL::UU_QUERULUS",
        "system_to": "SPR_UU::QUERULUS",
    },
)

# Порядок колонок отчёта как в archive MonitoringReport
ARCHIVE_COLS = [
    "model_name",
    "model_version",
    "date",
    "col",
    "TYPE",
    "PSI",
    "KL",
    "JS",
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
]


def _is_categorical_replace(replace: dict | None) -> bool:
    """Категориальная фича: в replace нет ``_TYPE_: _NUM_``."""
    if not replace:
        return False
    try:
        from outboxml.core.enums import FeatureEngineering

        return replace.get(FeatureEngineering.feature_type) != FeatureEngineering.numerical
    except ImportError:
        return replace.get("_TYPE_") != "_NUM_"


def _prefer_category_label(current: Any, candidate: Any) -> Any:
    """При коллизии code→label предпочитаем человекочитаемую строку, не цифру."""
    cur_s, cand_s = str(current), str(candidate)
    cur_digit = cur_s.isdigit()
    cand_digit = cand_s.isdigit()
    if cur_digit and not cand_digit:
        return candidate
    return current


def _float32_variant(value: float) -> float | None:
    """prepare отдаёт WoE как float32: -0.4 ↔ -0.4000000059604645."""
    try:
        cast = float(np.float32(value))
    except (OverflowError, ValueError):
        return None
    return cast if cast != value else None


def _lookup_variants(value: Any) -> list[Any]:
    """Эквивалентные ключи для lookup: 1 ↔ 1.0 ↔ "1" (JSON/pickle расходятся)."""
    keys: list[Any] = [value]
    if isinstance(value, bool):
        return keys
    if isinstance(value, (int, np.integer)):
        return [int(value), float(value)]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number.is_integer():
            keys.append(int(number))
        cast = _float32_variant(number)
        if cast is not None:
            keys.append(cast)
        return keys
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return keys
        keys.append(number)
        if number.is_integer():
            keys.append(int(number))
        cast = _float32_variant(number)
        if cast is not None:
            keys.append(cast)
    return keys


def _invert_categorical_replace(replace: dict) -> dict[Any, Any]:
    """``{label: code}`` → ``{code: label}`` (+ int/float-ключи для lookup)."""
    inv: dict[Any, Any] = {}
    for label, code in replace.items():
        if isinstance(label, str) and label.startswith("_"):
            continue
        if code is None or (isinstance(code, float) and np.isnan(code)):
            continue
        for key in _lookup_variants(code):
            if key in inv:
                inv[key] = _prefer_category_label(inv[key], label)
            else:
                inv[key] = label
    return inv


def _extend_inverse_with_mapping(inv: dict[Any, Any], mapping: Any) -> dict[Any, Any]:
    """Добавить в inverse-карту закодированные значения ``woe_cat`` → label.

    ``prepare`` для ``woe_cat`` делает ``series.map(mapping)``, поэтому в
    output модели (и в train-плоскости) FILIAL/GIBDD лежат WoE-числами.
    Ключ mapping — код из ``replace`` (или сам label, если replace пуст).
    """
    if not isinstance(mapping, dict) or not mapping:
        return inv
    for key, encoded in mapping.items():
        if encoded is None:
            continue
        try:
            if pd.isna(encoded):
                continue
        except (TypeError, ValueError):
            pass
        matched = any(k in inv for k in _lookup_variants(key))
        label = _decode_category_value(key, inv) if matched else key
        for enc_key in _lookup_variants(encoded):
            if enc_key in inv:
                inv[enc_key] = _prefer_category_label(inv[enc_key], label)
            else:
                inv[enc_key] = label
    return inv


def _build_label_map(feat: Any) -> dict[Any, Any]:
    """inverse-карта feature: код→label и (для woe_cat) WoE→label."""
    inv = _invert_categorical_replace(getattr(feat, "replace", None) or {})
    encoding = str(getattr(feat, "encoding", "") or "")
    if encoding == "WoE_cat_to_num":
        inv = _extend_inverse_with_mapping(inv, getattr(feat, "mapping", None))
    return inv


def build_category_label_maps(clf_cfg: Any, rg_cfg: Any) -> dict[str, dict[Any, Any]]:
    """col → (plane value → label) из clf+rg ``model_config``; shared → ``*__rg``."""
    maps: dict[str, dict[Any, Any]] = {}
    clf_names: set[str] = set()
    for feat in getattr(clf_cfg, "features", None) or []:
        name = getattr(feat, "name", None)
        if not name or not _is_categorical_replace(
            getattr(feat, "replace", None)
        ) and str(getattr(feat, "encoding", "") or "") != "WoE_cat_to_num":
            continue
        inv = _build_label_map(feat)
        if inv:
            maps[name] = inv
            clf_names.add(name)
    for feat in getattr(rg_cfg, "features", None) or []:
        name = getattr(feat, "name", None)
        if not name or not _is_categorical_replace(
            getattr(feat, "replace", None)
        ) and str(getattr(feat, "encoding", "") or "") != "WoE_cat_to_num":
            continue
        inv = _build_label_map(feat)
        if not inv:
            continue
        key = f"{name}__rg" if name in clf_names else name
        maps[key] = inv
    return maps


def features_from_model_configs(clf_cfg: Any, rg_cfg: Any) -> list[str]:
    """Имена фич после combine clf+rg: shared → ``*__rg`` (как output сервиса)."""
    names: list[str] = []
    seen: set[str] = set()
    clf_names: set[str] = set()
    for feat in getattr(clf_cfg, "features", None) or []:
        name = getattr(feat, "name", None)
        if not name or name in META_COLS or name in seen:
            continue
        name = str(name)
        seen.add(name)
        clf_names.add(name)
        names.append(name)
    for feat in getattr(rg_cfg, "features", None) or []:
        name = getattr(feat, "name", None)
        if not name or name in META_COLS:
            continue
        name = str(name)
        key = f"{name}__rg" if name in clf_names else name
        if key in seen:
            continue
        seen.add(key)
        names.append(key)
    return names


def _decode_category_value(value: Any, inv: dict[Any, Any] | None) -> Any:
    """Код → label по inverse replace; без map / неизвестный код — как есть."""
    if inv is None or value is None:
        return value
    try:
        if pd.isna(value):
            return value
    except (TypeError, ValueError):
        pass
    raw = value.item() if hasattr(value, "item") else value
    if raw in inv:
        return inv[raw]
    if isinstance(raw, str):
        try:
            number = float(raw)
        except ValueError:
            number = None
        if number is not None:
            for key in _lookup_variants(number):
                if key in inv:
                    return inv[key]
    if isinstance(raw, (float, np.floating)) and float(raw).is_integer():
        as_int = int(raw)
        if as_int in inv:
            return inv[as_int]
    if isinstance(raw, (int, np.integer)):
        as_float = float(raw)
        if as_float in inv:
            return inv[as_float]
    return raw


def decode_category_columns(
    df: pd.DataFrame,
    label_maps: dict[str, dict[Any, Any]],
) -> pd.DataFrame:
    """Раскодировать категориальные колонки (code→label) → string для dif/mode."""
    if df.empty or not label_maps:
        return df
    out = df.copy()
    for col, inv in label_maps.items():
        if col not in out.columns or not inv:
            continue
        out[col] = out[col].map(lambda v, m=inv: _decode_category_value(v, m))
        out[col] = out[col].astype("string")
    return out


def _drift_metrics(
    x_train: pd.DataFrame,
    x_prod: pd.DataFrame,
    *,
    n_bins: int = 100,
    categorical_columns: Iterable[str] = (),
    engine: str = "native",
) -> tuple[pd.DataFrame, dict[Any, str]]:
    """PSI/KL/JS — native (``pipeline.drift_metrics``) или mldataworker."""
    if str(engine).strip().lower() == "mldataworker":
        return _mldataworker_drift_metrics(
            x_train,
            x_prod,
            n_bins=n_bins,
            categorical_columns=categorical_columns,
        )
    from pipeline.drift_metrics import compute_metrics

    return compute_metrics(
        x_train,
        x_prod,
        n_bins=n_bins,
        categorical_columns=categorical_columns,
    )


_MDW_SOURCE_LOGGED = False


def _import_mldataworker() -> type:
    """``mldataworker.datadrift.DataDrift`` — только настоящий пакет (контур).

    Установленная локально копия называется ``outboxml`` (fork с дефектом
    PSI), поэтому подмена ``mldataworker`` → ``outboxml`` отвергается.
    """
    global _MDW_SOURCE_LOGGED
    try:
        import mldataworker
    except ImportError as exc:
        raise RuntimeError(
            "DRIFT_ENGINE=mldataworker, но пакет mldataworker не установлен "
            "(ставить --no-deps из VSK PyPI, см. make venv)"
        ) from exc
    try:
        from mldataworker.datadrift import DataDrift
    except ImportError as exc:
        raise RuntimeError(
            "mldataworker установлен, но mldataworker.datadrift не "
            "импортируется — не хватает его зависимостей (tqdm и т.п., "
            "см. pipeline/requirements.txt)"
        ) from exc
    name = str(getattr(mldataworker, "__name__", ""))
    if name != "mldataworker":
        raise RuntimeError(
            f"mldataworker подменён пакетом {name!r}: для дрифта нужен "
            "настоящий mldataworker"
        )
    if not _MDW_SOURCE_LOGGED:
        logger.info(
            "mldataworker.DataDrift || version=%s || file=%s",
            getattr(mldataworker, "__version__", "?"),
            getattr(sys.modules.get("mldataworker.datadrift"), "__file__", "?"),
        )
        _MDW_SOURCE_LOGGED = True
    return DataDrift


def _mldataworker_drift_metrics(
    x_train: pd.DataFrame,
    x_prod: pd.DataFrame,
    *,
    n_bins: int = 100,
    categorical_columns: Iterable[str] = (),
) -> tuple[pd.DataFrame, dict[Any, str]]:
    """PSI/KL/JS — ``mldataworker.datadrift.DataDrift``.

    В контуре API — ``report`` (так архивный ``MonitoringManager``);
    в новом wheel — ``review(DataContext)``.
    """
    DataDrift = _import_mldataworker()
    cats = [
        c
        for c in categorical_columns
        if c in x_train.columns and c in x_prod.columns
    ]
    x_train_c = x_train.copy()
    x_prod_c = x_prod.copy()
    types: dict[Any, str] = {
        col: "CATEGORICAL" if col in cats else "NUMERICAL"
        for col in x_train_c.columns
    }
    # общий LabelEncoder на train∪prod: transform новых prod-категорий не падает
    for col in cats:
        joined = pd.concat(
            [x_train_c[col].astype("string"), x_prod_c[col].astype("string")],
            ignore_index=True,
        ).fillna("<NA>")
        codes = pd.factorize(joined, sort=False)[0]
        n_train = len(x_train_c)
        x_train_c[col] = codes[:n_train]
        x_prod_c[col] = codes[n_train:]

    lib = DataDrift(n_bins=n_bins, full_calc=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        if hasattr(lib, "report"):
            result = lib.report(x_train_c, x_prod_c)
        else:
            from mldataworker.monitoring_result import DataContext

            result = lib.review(DataContext(X_train=x_train_c, X_test=x_prod_c))
    if not {"PSI", "KL", "JS"}.intersection(result.columns):
        result = result.T
    result = result.reset_index().rename(columns={"index": "col"})
    for metric in ("PSI", "KL", "JS"):
        if metric in result.columns:
            result[metric] = pd.to_numeric(result[metric], errors="coerce")
    return result, types


def _decoded_stats(
    out: pd.DataFrame,
    base: pd.DataFrame,
    control: pd.DataFrame,
    *,
    categorical_columns: Iterable[str] = (),
    types: dict[Any, str] | None = None,
    dif_len: int = 100,
) -> pd.DataFrame:
    """TYPE и статистики — ``drift_metrics`` по decode-значениям (labels)."""
    from pipeline.drift_metrics import decoded_stats

    return decoded_stats(
        out,
        base,
        control,
        categorical_columns=categorical_columns,
        types=types,
        dif_len=dif_len,
    )


def _feature_frame(df: pd.DataFrame, features: Iterable[str]) -> pd.DataFrame:
    # Дубли меток (напр. rename X→X__rg при уже существующей X__rg) ломают
    # report()/review(): df[col] вернёт DataFrame без .dtype. Берём первое вхождение.
    dup = df.columns[df.columns.duplicated()].unique().tolist()
    if dup:
        logger.warning(
            "duplicate columns in frame || %s — оставлено первое вхождение", dup
        )
        df = df.loc[:, ~df.columns.duplicated()]
    cols = [c for c in features if c in df.columns]
    return df[cols].copy()


def _missing_feature_reason(
    col: str,
    train: pd.DataFrame,
    prod: pd.DataFrame,
) -> str:
    in_train = col in train.columns
    in_prod = col in prod.columns
    if not in_train and not in_prod:
        return "absent_train+prod"
    if not in_train:
        return "absent_train"
    if not in_prod:
        return "absent_prod"
    return "absent"


def placeholder_drift_rows(
    missing: Iterable[str],
    *,
    train: pd.DataFrame,
    prod: pd.DataFrame,
    stem: str,
    track: str,
    model_name: str,
    model_version: str,
    model_label: str,
    run_date: date,
) -> pd.DataFrame:
    """Строки в Querulus_DataDrift для фич обучения без PSI (нет в train/prod)."""
    rows: list[dict[str, Any]] = []
    for col in missing:
        if not col or col in META_COLS:
            continue
        reason = _missing_feature_reason(col, train, prod)
        row = {
            "model_name": model_name or stem,
            "date": run_date,
            "col": col,
            "TYPE": "MISSING",
            "PSI": np.nan,
            "KL": np.nan,
            "JS": np.nan,
            "NaN_train": np.nan,
            "NaN_test": np.nan,
            "uniq_train": np.nan,
            "uniq_test": np.nan,
            "mode_train": None,
            "mode_test": None,
            "mean_train": np.nan,
            "mean_test": np.nan,
            "dif_train": reason,
            "dif_test": reason,
            "stem": stem,
            "track": track,
        }
        if model_version:
            row["model_version"] = model_version
        if model_label:
            row["model_label"] = model_label
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def compute_datadrift(
    train: pd.DataFrame,
    prod: pd.DataFrame,
    features: Iterable[str],
    *,
    stem: str = "main",
    track: str = "cf",
    model_name: str = "",
    model_version: str = "",
    model_label: str = "",
    run_date: date | None = None,
    missing_features: Iterable[str] | None = None,
    train_labels: pd.DataFrame | None = None,
    prod_labels: pd.DataFrame | None = None,
    categorical_columns: Iterable[str] | None = None,
    engine: str = "native",
) -> pd.DataFrame:
    """PSI/KL/JS (engine: native|mldataworker) на encoded; ``dif_*`` из labels."""
    run_date = run_date or datetime.now().date()
    feat_list = [c for c in features if c not in META_COLS]
    parts: list[pd.DataFrame] = []

    x_train = _feature_frame(train, feat_list)
    x_prod = _feature_frame(prod, feat_list)
    x_base = _feature_frame(
        train_labels if train_labels is not None else train, feat_list
    )
    x_control = _feature_frame(
        prod_labels if prod_labels is not None else prod, feat_list
    )
    if feat_list and not x_train.empty and not x_prod.empty:
        metrics, lib_types = _drift_metrics(
            x_train,
            x_prod,
            categorical_columns=categorical_columns or (),
            engine=engine,
        )
        if not metrics.empty:
            skipped = [c for c in feat_list if c not in set(metrics["col"])]
            if skipped:
                logger.warning(
                    "datadrift lib skipped features || stem=%s track=%s || cols=%s",
                    stem,
                    track,
                    skipped,
                )
            out = _decoded_stats(
                metrics,
                x_base,
                x_control,
                categorical_columns=categorical_columns or (),
                types=lib_types,
            )
            out["date"] = run_date
            out["model_name"] = model_name or stem
            out["stem"] = stem
            out["track"] = track
            if model_version:
                out["model_version"] = model_version
            if model_label:
                out["model_label"] = model_label
            if "TYPE" not in out.columns:
                out["TYPE"] = "NUMERICAL"
            out["TYPE"] = out["TYPE"].fillna("NUMERICAL")

            for c in (
                "PSI",
                "KL",
                "JS",
                "NaN_train",
                "NaN_test",
                "mean_train",
                "mean_test",
            ):
                if c in out.columns:
                    out[c] = pd.to_numeric(out[c], errors="coerce")
            for c in ("uniq_train", "uniq_test"):
                if c in out.columns:
                    out[c] = pd.to_numeric(out[c], errors="coerce")

            def _to_python(v):
                return v.item() if isinstance(v, np.generic) else v

            out = out.apply(lambda s: s.map(_to_python))
            parts.append(out)

    placeholders = placeholder_drift_rows(
        missing_features or (),
        train=train,
        prod=prod,
        stem=stem,
        track=track,
        model_name=model_name or stem,
        model_version=model_version,
        model_label=model_label,
        run_date=run_date,
    )
    if not placeholders.empty:
        parts.append(placeholders)

    if not parts:
        return pd.DataFrame()

    preferred = ARCHIVE_COLS + ["stem", "track", "model_label"]
    out = pd.concat(parts, ignore_index=True)
    cols = [c for c in preferred if c in out.columns]
    out = out[cols]
    if "PSI" in out.columns:
        return out.sort_values(
            "PSI", ascending=False, na_position="last"
        ).reset_index(drop=True)
    return out.reset_index(drop=True)


def compute_datadrift_by_meta(
    train: pd.DataFrame,
    prod: pd.DataFrame,
    features: list[str],
    *,
    run_date: date | None = None,
    engine: str = "native",
) -> pd.DataFrame:
    """If stem/track present — per group; else one block."""
    run_date = run_date or datetime.now().date()
    has_meta = {"stem", "track"}.issubset(prod.columns)
    if not has_meta:
        stem = (
            str(train["stem"].iloc[0])
            if "stem" in train.columns and len(train)
            else "main"
        )
        track = (
            str(train["track"].iloc[0])
            if "track" in train.columns and len(train)
            else "cf"
        )
        label = (
            str(train["model_label"].iloc[0])
            if "model_label" in train.columns and len(train)
            else stem
        )
        return compute_datadrift(
            train,
            prod,
            features,
            stem=stem,
            track=track,
            model_name=stem,
            model_version=stem,
            model_label=label,
            run_date=run_date,
            engine=engine,
        )

    parts = []
    keys = prod[["stem", "track"]].drop_duplicates()
    for _, row in keys.iterrows():
        stem = str(row["stem"])
        track = str(row["track"])
        prod_g = prod[(prod["stem"] == stem) & (prod["track"] == track)]
        if "stem" in train.columns and "track" in train.columns:
            train_g = train[(train["stem"] == stem) & (train["track"] == track)]
            if train_g.empty:
                train_g = train
        else:
            train_g = train
        label = ""
        if "model_label" in prod_g.columns and len(prod_g):
            label = str(prod_g["model_label"].iloc[0])
        parts.append(
            compute_datadrift(
                train_g,
                prod_g,
                features,
                stem=stem,
                track=track,
                model_name=stem,
                model_version=stem,
                model_label=label,
                run_date=run_date,
                engine=engine,
            )
        )
    if not parts:
        return compute_datadrift(train, prod, features, run_date=run_date, engine=engine)
    return pd.concat(parts, ignore_index=True)


# --- extract (prod) ------------------------------------------------------------


def apply_train_filter(
    df: pd.DataFrame,
    train_filter: dict | None,
    *,
    stem: str = "",
) -> pd.DataFrame:
    """Срез Hive-train для datadrift по ``model['train_filter']``.

    * дата: ``date_col`` (дефолт PAYMENT_ORDER_DATE_TIME), start/end inclusive;
    * филиалы: ``filial_col`` isin, сравнение через ``casefold``.
    Пустой/отсутствующий filter → df без изменений. Не используется в fin_effect.
    """
    if not train_filter:
        return df
    if df.empty:
        return df

    out = df
    n0 = len(out)
    date_col = str(train_filter.get("date_col") or "PAYMENT_ORDER_DATE_TIME")
    date_start = str(train_filter.get("date_start") or "").strip()
    date_end = str(train_filter.get("date_end") or "").strip()
    if date_start or date_end:
        if date_col not in out.columns:
            logger.warning(
                "train_filter date ignored || stem=%s || missing col=%s",
                stem,
                date_col,
            )
        else:
            d = pd.to_datetime(out[date_col], errors="coerce")
            mask = pd.Series(True, index=out.index)
            if date_start:
                mask &= d >= pd.Timestamp(date_start)
            if date_end:
                # inclusive end (как pandas Series.between)
                mask &= d <= pd.Timestamp(date_end)
            out = out.loc[mask].copy()
            logger.info(
                "train_filter date || stem=%s || col=%s || [%s .. %s] || rows %s → %s",
                stem,
                date_col,
                date_start or "-",
                date_end or "-",
                n0,
                len(out),
            )
            n0 = len(out)

    filial_col = str(train_filter.get("filial_col") or "FILIAL")
    filials = tuple(train_filter.get("filials") or ())
    if filials:
        if filial_col not in out.columns:
            logger.warning(
                "train_filter filial ignored || stem=%s || missing col=%s",
                stem,
                filial_col,
            )
        else:
            wanted = {str(f).strip().casefold() for f in filials if str(f).strip()}
            series = out[filial_col].astype("string").fillna("").map(
                lambda v: str(v).strip().casefold()
            )
            out = out.loc[series.isin(wanted)].copy()
            logger.info(
                "train_filter filial || stem=%s || col=%s || n_filials=%s || rows %s → %s",
                stem,
                filial_col,
                len(wanted),
                n0,
                len(out),
            )

    return out


class _DriftConfigUnpickler(pickle.Unpickler):
    """Unpickle ``[clf, rg]`` без catboost/xgboost/outboxml.models.

    Веса модели не нужны — только ``model_config`` для prepare_dataset.
    Контурные pickle ссылаются на ``mldataworker.*``; классы сопоставляются
    с ``outboxml.*`` здесь, без глобальной подмены ``sys.modules``, —
    ``mldataworker`` остаётся настоящим пакетом для дрифта.
    """

    _MODULE_ALIASES = {"mldataworker": "outboxml"}

    _STUB_PREFIXES = (
        "catboost",
        "xgboost",
        "lightgbm",
        "outboxml.models",
        "mldataworker.models",
        "outboxml.data_subsets",
        "mldataworker.data_subsets",
        "outboxml.datasets_manager",
        "mldataworker.datasets_manager",
        "sklearn",
        "statsmodels",
        "patsy",
    )

    @staticmethod
    def _stub(name: str) -> type:
        """Заглушка без ``__slots__`` — нужен ``__dict__`` для __setstate__."""

        class _Stub:
            def __init__(self, *args, **kwargs):  # noqa: ANN001, ARG002
                pass

            def __setstate__(self, state):  # noqa: ANN001
                if isinstance(state, dict):
                    self.__dict__.update(state)
                else:
                    self._state = state

        _Stub.__name__ = name
        _Stub.__qualname__ = name
        return _Stub

    @classmethod
    def _alias_module(cls, module: str) -> str:
        for old, new in cls._MODULE_ALIASES.items():
            if module == old or module.startswith(old + "."):
                return new + module[len(old):]
        return module

    def find_class(self, module: str, name: str):  # noqa: ANN201
        if any(module == p or module.startswith(p + ".") for p in self._STUB_PREFIXES):
            return self._stub(name)
        aliased = self._alias_module(module)
        try:
            return super().find_class(aliased, name)
        except ImportError as exc:
            if aliased != module:
                raise ImportError(
                    f"unpickle {module}.{name}: для prepare_dataset нужны "
                    "outboxml + pydantic (+ optbinning). outboxml ставится "
                    "--no-deps — см. pipeline/requirements.txt"
                ) from exc
            raise


def models_dir() -> Path:
    """Каталог `{stem}.pickle`: env DRIFT_MODELS_DIR или pipeline/models/."""
    override = os.environ.get("DRIFT_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    return _DEFAULT_MODELS_DIR


def resolve_pickle_path(stem: str, *, pickle_override: str = "") -> Path:
    """Путь к `{stem}.pickle` (или явный override из config)."""
    if pickle_override.strip():
        path = Path(pickle_override.strip())
        if not path.is_absolute():
            path = models_dir() / path
        return path
    return models_dir() / f"{stem}.pickle"


def _model_config_from_result(item: Any):
    from outboxml.core.pydantic_models import ModelConfig

    if isinstance(item, dict):
        return ModelConfig.model_validate(item["model_config"])
    cfg = getattr(item, "model_config", None)
    if cfg is None:
        raise TypeError(
            f"неизвлечён model_config из {type(item).__name__} "
            "(ожидался dict с model_config или DSManagerResult)"
        )
    return ModelConfig.model_validate(cfg)


def _rename_rg_shared_columns(
    clf_columns: Iterable[str], rg: pd.DataFrame
) -> pd.DataFrame:
    """Shared clf∩rg имена в rg → ``*__rg`` (как output сервиса)."""
    clf_set = set(clf_columns)
    shared = [c for c in rg.columns if c in clf_set]
    if not shared:
        return rg
    return rg.rename(columns={c: f"{c}__rg" for c in shared})


def _filter_target_range(
    df: pd.DataFrame,
    *,
    target_col: str,
    value_range: tuple[float, float] | None = None,
    stem: str = "",
) -> pd.DataFrame:
    """Срез train для regression: ``value_range`` inclusive, иначе ``target_col > 0``."""
    col = str(target_col or "").strip()
    if not col:
        return df
    if col not in df.columns:
        logger.warning(
            "rg target filter skipped || stem=%s || missing col=%s",
            stem,
            col,
        )
        return df
    y = pd.to_numeric(df[col], errors="coerce")
    n0 = len(df)
    if value_range:
        lo, hi = value_range
        out = df.loc[y.between(lo, hi)].copy()
        logger.info(
            "train_filter rg %s between [%s .. %s] || stem=%s || rows %s → %s || shape=%s",
            col,
            lo,
            hi,
            stem,
            n0,
            len(out),
            tuple(out.shape),
        )
    else:
        out = df.loc[y > 0].copy()
        logger.info(
            "train_filter rg %s > 0 || stem=%s || rows %s → %s || shape=%s",
            col,
            stem,
            n0,
            len(out),
            tuple(out.shape),
        )
    return out


def load_model_pair(stem: str, *, pickle_override: str = "") -> tuple[Any, Any]:
    """Загрузить ``[clf, rg]`` из pickle сервиса (только config, без ML-весов)."""
    path = resolve_pickle_path(stem, pickle_override=pickle_override)
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет pickle для datadrift: {path}. "
            f"Положите {{stem}}.pickle в {models_dir()} "
            "(см. pipeline/models/README.md) или задайте DRIFT_MODELS_DIR."
        )
    with open(path, "rb") as f:
        group = _DriftConfigUnpickler(f).load()
    if not isinstance(group, (list, tuple)) or len(group) < 2:
        raise ValueError(
            f"{path.name}: ожидается [clf, rg], получено {type(group).__name__}"
        )
    logger.info(
        "pickle loaded (config-only) || stem=%s || path=%s", stem, path
    )
    return group[0], group[1]


def _normalize_categorical_replace_keys(cfg: Any) -> Any:
    """Ключи ``replace`` → UPPER: prepare() апперкейсит значения до lookup.

    ``to_str()`` в ``prepare_categorical_feature_series`` делает ``.upper()``,
    поэтому lower/title-ключи в pickle не матчатся и все значения уходят в
    ``default`` — категориальный дрейф маскировался бы (PSI≈0). Сами метки
    в label_maps не трогаем (человекочитаемый регистр).
    """
    features: list[Any] = []
    changed = False
    for feat in getattr(cfg, "features", None) or []:
        replace = getattr(feat, "replace", None)
        if isinstance(replace, dict) and any(
            isinstance(k, str) and k != k.upper() for k in replace
        ):
            normalized = {
                k.upper() if isinstance(k, str) else k: v
                for k, v in replace.items()
            }
            if len(normalized) != len(replace):
                logger.warning(
                    "replace keys collide after .upper() || col=%s || keys=%s",
                    getattr(feat, "name", ""),
                    list(replace)[:10],
                )
            feat = feat.model_copy(update={"replace": normalized})
            changed = True
            logger.info(
                "replace keys upper || col=%s || n=%s",
                getattr(feat, "name", ""),
                len(normalized),
            )
        features.append(feat)
    if not changed:
        return cfg
    return cfg.model_copy(update={"features": features})


def _prepare_with_config(
    data: pd.DataFrame,
    cfg: Any,
    *,
    stem: str,
    stage: str,
) -> pd.DataFrame:
    """``prepare_dataset`` с сохранёнными encoding из ``model_config`` (без fit)."""
    from outboxml.core.data_prepare import prepare_dataset

    cfg = _normalize_categorical_replace_keys(cfg)

    out = prepare_dataset(
        group_name=stem,
        data=data,
        train_ind=None,
        test_ind=None,
        model_config=cfg,
        check_prepared=False,
        calc_corr=False,
        save_data=False,
        log=True,
        raise_on_encoding_error=False,
    ).data
    logger.info(
        "prepare_dataset done || stem=%s || stage=%s || rows=%s || cols=%s",
        stem,
        stage,
        len(out),
        len(out.columns),
    )
    return out


def prepare_train_like_service(
    train_raw: pd.DataFrame,
    *,
    stem: str,
    clf: Any,
    rg: Any,
    train_filter: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hive → ``prepare_dataset`` clf + rg.

    Возвращает ``(clf_prep, rg_prep)`` раздельно: у rg выборка короче
    (``sev_target_range`` из ``train_filter``, иначе ``column_target > 0``),
    row-align как у scoring не нужен для PSI.
    Имена shared в rg уже с суффиксом ``__rg``.
    """
    clf_cfg = _model_config_from_result(clf)
    rg_cfg = _model_config_from_result(rg)
    base = train_raw.copy()
    logger.info(
        "prepare_dataset train || stem=%s || rows=%s || cols_in=%s",
        stem,
        len(base),
        len(base.columns),
    )
    clf_prep = _prepare_with_config(base.copy(), clf_cfg, stem=stem, stage="train:clf")
    target_col = str(getattr(rg_cfg, "column_target", None) or "TARGET_SEV")
    sev_range = (train_filter or {}).get("sev_target_range")
    rg_base = _filter_target_range(
        base,
        target_col=target_col,
        value_range=sev_range,
        stem=stem,
    )
    if rg_base.empty:
        logger.warning(
            "rg train empty after target filter || stem=%s || col=%s || range=%s",
            stem,
            target_col,
            sev_range or "> 0",
        )
    rg_prep = _prepare_with_config(
        rg_base.copy(), rg_cfg, stem=stem, stage="train:rg"
    )
    rg_prep = _rename_rg_shared_columns(clf_prep.columns, rg_prep)
    logger.info(
        "prepare_dataset train done || stem=%s || clf_cols=%s || rg_cols=%s || "
        "clf_rows=%s || rg_rows=%s",
        stem,
        len(clf_prep.columns),
        len(rg_prep.columns),
        len(clf_prep),
        len(rg_prep),
    )
    return clf_prep, rg_prep


def _ensure_feature_columns(
    df: pd.DataFrame,
    cfg: Any,
    *,
    stem: str,
    track: str,
) -> pd.DataFrame:
    """Добавить отсутствующие feature-колонки как NaN (чтобы prepare не упал).

    Входной JSON ОИСУУ обычно содержит весь набор; если чего-то нет —
    пишем ALERT и считаем колонку пропуском. Relative-фичи (``RATIO``)
    здесь не проверяем: их считает prepare из numerator/denominator.
    """
    missing: list[str] = []
    names: list[str] = []
    for feat in getattr(cfg, "features", None) or []:
        name = getattr(feat, "name", None)
        if name:
            names.append(str(name))
    for rel in getattr(cfg, "relative_features", None) or []:
        for attr in ("numerator", "denominator"):
            value = getattr(rel, attr, None)
            if value:
                names.append(str(value))
    for name in names:
        if name not in df.columns and name not in missing:
            missing.append(name)
    for name in missing:
        df[name] = pd.NA
    if missing:
        logger.warning(
            "ALERT prod feature columns absent → NaN || stem=%s || track=%s || "
            "n=%s || cols=%s",
            stem,
            track,
            len(missing),
            missing,
        )
    return df


def prepare_prod_like_service(
    prod_raw: pd.DataFrame,
    *,
    stem: str,
    clf: Any,
    rg: Any,
    track: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сырой JSON запроса → ``prepare_dataset`` clf + rg (как train).

    Тот же encode, что у train (``feature.replace`` из pickle), поэтому PSI
    на сопоставимой плоскости без вырожденных нулей. Shared в rg → ``__rg``.
    """
    clf_cfg = _model_config_from_result(clf)
    rg_cfg = _model_config_from_result(rg)
    base = prod_raw.copy()
    _ensure_feature_columns(base, clf_cfg, stem=stem, track=track)
    _ensure_feature_columns(base, rg_cfg, stem=stem, track=track)
    logger.info(
        "prepare_dataset prod raw || stem=%s || track=%s || rows=%s || cols_in=%s",
        stem,
        track,
        len(base),
        len(base.columns),
    )
    clf_prep = _prepare_with_config(
        base.copy(), clf_cfg, stem=stem, stage=f"prod:{track}:clf"
    )
    rg_prep = _prepare_with_config(
        base.copy(), rg_cfg, stem=stem, stage=f"prod:{track}:rg"
    )
    rg_prep = _rename_rg_shared_columns(clf_prep.columns, rg_prep)
    logger.info(
        "prepare_dataset prod raw done || stem=%s || track=%s || "
        "clf.shape=%s || rg.shape=%s",
        stem,
        track,
        tuple(clf_prep.shape),
        tuple(rg_prep.shape),
    )
    return clf_prep, rg_prep


def load_reference_dataset(settings: Settings, *, hive_table: str) -> pd.DataFrame:
    """Обучающая выборка одной модели — только Hive (без parquet-fallback)."""
    table = hive_table.strip()
    if not table:
        raise ValueError(
            "Hive table empty for drift model. "
            "Set hive in DEFAULT_DRIFT_MODELS (pipeline/config.py)."
        )

    from pipeline.hadoop_extractor import HadoopExtractor

    # локальный parquet-кэш после hdfs get — уникальное имя на таблицу
    safe = table.replace(".", "_").replace("/", "_")
    logger.info("reference ← Hive %s", table)
    df = HadoopExtractor(
        source=table,
        to_df=f"querulus_hive_reference_{safe}.parquet",
        app_name="querulus_datadrift",
    ).extract_dataset()
    logger.info(
        "Hive reference loaded || table=%s || shape=%s",
        table,
        tuple(df.shape),
    )
    return df


def _log_dates(raw: pd.DataFrame) -> pd.Series:
    """Дата лога из ``time_stamp`` (Oracle отдаёт колонки в lower); NaT → None."""
    if raw.empty or "time_stamp" not in raw.columns:
        return pd.Series(dtype="object")
    return pd.to_datetime(raw["time_stamp"], errors="coerce").dt.date


def _key_date(value: Any) -> str:
    """Дата ключа guard в одном формате: DB может отдать date или datetime."""
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value)


def _existing_drift_keys(engine: Engine, settings: Settings) -> set[tuple[str, str, str]]:
    """Ключи (date, model_name, track) уже записанных строк Querulus_DataDrift."""
    sql = text(
        f"SELECT [date], [model_name], [track] "
        f"FROM [{settings.schema}].[{settings.table_drift}]"
    )
    try:
        df = pd.read_sql(sql, con=engine)
    except Exception as exc:  # noqa: BLE001 — таблицу создаёт ensure_monitoring_tables
        logger.warning("datadrift: существующие ключи недоступны (%s)", exc)
        return set()
    return {
        (_key_date(row["date"]), str(row["model_name"]), str(row["track"]))
        for _, row in df.iterrows()
    }


def _window_slices(
    raw: pd.DataFrame,
    dates: pd.Series,
    *,
    existing: set[tuple[str, str, str]],
    track: str,
    model_names: Iterable[str],
    today: date,
    window_days: int = _DRIFT_WINDOW_DAYS,
) -> list[tuple[date, pd.DataFrame]]:
    """Скользящее окно ``window_days`` дней: точка дрифта на последний день.

    Точка ``D`` считается на логах ``D-(window-1) … D`` включительно; в
    начале истории окно усечено до первого дня логов. Кандидаты — дни, в
    которые есть логи. Пропускаем сегодня (день неполный — иначе guard
    зафиксирует его недосчитанным) и дни, где уже есть строки всех
    моделей: guard их всё равно не перезапишет.
    """
    if dates.empty:
        return []
    names = [str(m) for m in model_names if m]
    dated = dates.dropna()
    if dated.empty:
        return []
    span = timedelta(days=max(int(window_days), 1) - 1)
    slices: list[tuple[date, pd.DataFrame]] = []
    for run_date in sorted(dated.unique()):
        if run_date >= today:
            continue
        if names and all(
            (run_date.isoformat(), name, track) in existing for name in names
        ):
            continue
        mask = (dated >= run_date - span) & (dated <= run_date)
        slices.append((run_date, raw.loc[dated.index[mask]]))
    return slices


def _fetch_route_logs(settings: Settings, route: dict) -> pd.DataFrame:
    """Логи spr_uu_json_log одного маршрута (вся история по маршруту)."""
    track = str(route.get("track") or route.get("kind") or "")
    conn = connect_oracle(settings)
    try:
        raw = query_spr_uu_json_log(
            conn,
            system_from=str(route.get("system_from") or ""),
            system_to=str(route.get("system_to") or ""),
        )
    finally:
        conn.close()
    logger.info(
        "Oracle route || track=%s || %s → %s || shape=%s",
        track,
        route.get("system_from"),
        route.get("system_to"),
        tuple(raw.shape),
    )
    if raw.empty:
        logger.warning(
            "Oracle route empty || track=%s || %s → %s",
            track,
            route.get("system_from"),
            route.get("system_to"),
        )
    return raw


def apply_prod_filter(
    df: pd.DataFrame,
    *,
    stem: str = "",
    track: str = "",
    label_maps: dict[str, dict[Any, Any]] | None = None,
) -> pd.DataFrame:
    """Фильтры prod-строк: ГИБДД и список филиалов (``FILIALS`` из config.py).

    * пустые строки → NA;
    * GIBDD: всегда исключаем ``_GIBDD_EXCLUDE`` (в input — «Да»; в output —
      0/1, поэтому при несовпадении пробуем decode code→label по ``label_maps``);
    * филиал: оставить ``FILIALS`` по названиям ``_FILIAL_COL``; если не совпало
      (encoded output) — decode FILIAL по ``label_maps`` и повторное сравнение.
    """
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(
            lambda v: pd.NA if isinstance(v, str) and v == "" else v
        )

    def _norm(series: pd.Series) -> pd.Series:
        return series.astype("string").map(
            lambda v: str(v).strip().casefold() if pd.notna(v) else ""
        )

    def _label_map(col: str) -> dict[Any, Any] | None:
        if not label_maps:
            return None
        return label_maps.get(col) or label_maps.get(f"{col}__rg")

    def _decoded_norm(col: str) -> pd.Series | None:
        inv = _label_map(col)
        if not inv:
            return None
        decoded = decode_category_columns(out[[col]], {col: inv})
        return _norm(decoded[col])

    if _GIBDD_COL in out.columns:
        wanted = {e.strip().casefold() for e in _GIBDD_EXCLUDE}
        mask = _norm(out[_GIBDD_COL]).isin(wanted)
        mode = "labels"
        if not mask.any():
            decoded = _decoded_norm(_GIBDD_COL)
            if decoded is not None:
                mask = decoded.isin(wanted)
                mode = "decoded"
            else:
                logger.warning(
                    "ALERT prod_filter gibdd not applied || stem=%s track=%s || "
                    "нет label-карты для %s, значения не совпали с %s || "
                    "uniq=%s || shape=%s",
                    stem,
                    track,
                    _GIBDD_COL,
                    _GIBDD_EXCLUDE,
                    list(out[_GIBDD_COL].dropna().unique())[:5],
                    tuple(out.shape),
                )
        n0 = len(out)
        out = out.loc[~mask].copy()
        logger.info(
            "prod_filter gibdd || stem=%s track=%s || %s exclude %s || "
            "match=%s || rows %s → %s",
            stem,
            track,
            _GIBDD_COL,
            _GIBDD_EXCLUDE,
            mode,
            n0,
            len(out),
        )
    else:
        logger.warning(
            "prod_filter gibdd skipped || stem=%s track=%s || missing col=%s",
            stem,
            track,
            _GIBDD_COL,
        )

    filials = FILIALS
    if filials and _FILIAL_COL in out.columns:
        wanted = {f.casefold() for f in filials}
        series = _norm(out[_FILIAL_COL])
        mask = series.isin(wanted)
        mode = "labels"
        if not mask.any():
            # model output: FILIAL уже закодирован (17, ...) — decode code→label
            decoded = _decoded_norm(_FILIAL_COL)
            if decoded is not None:
                series = decoded
                mask = decoded.isin(wanted)
                mode = "decoded"
        n0 = len(out)
        if mask.any():
            out = out.loc[mask].copy()
            logger.info(
                "prod_filter filial || stem=%s track=%s || n_filials=%s || "
                "match=%s || rows %s → %s",
                stem,
                track,
                len(wanted),
                mode,
                n0,
                len(out),
            )
        else:
            logger.warning(
                "ALERT prod_filter filial not applied || stem=%s track=%s || "
                "значения %s не совпали с названиями ни напрямую, ни после "
                "decode (нет карты / иное кодирование) || sample=%s || shape=%s",
                stem,
                track,
                _FILIAL_COL,
                list(out[_FILIAL_COL].dropna().unique())[:5],
                tuple(out.shape),
            )
    elif filials:
        logger.warning(
            "prod_filter filial skipped || stem=%s track=%s || missing col=%s",
            stem,
            track,
            _FILIAL_COL,
        )
    logger.info(
        "prod_filter done || stem=%s track=%s || shape=%s",
        stem,
        track,
        tuple(out.shape),
    )
    return out


def _prod_features_for_model(
    raw: pd.DataFrame,
    *,
    slot: str,
    stem: str,
    track: str = "",
    label_maps: dict[str, dict[Any, Any]] | None = None,
) -> pd.DataFrame:
    """Разворот ``*.df.output`` для slot + фильтры prod-строк.

    ``label_maps`` — code→label из pickle: по ним фильтры (FILIAL, GIBDD)
    сравнивают названия с закодированными значениями output.
    """
    if raw.empty:
        return raw
    prod = expand_querulus_model_output(raw, slot=slot, stem=stem)
    if prod.empty:
        logger.warning(
            "prod output empty || slot=%s stem=%s track=%s "
            "(нет main/second_response.df.output)",
            slot,
            stem,
            track,
        )
        return prod
    prod = apply_prod_filter(
        prod,
        stem=stem,
        track=track,
        label_maps=label_maps,
    )
    logger.info(
        "prod output || slot=%s stem=%s track=%s || shape=%s",
        slot,
        stem,
        track,
        tuple(prod.shape),
    )
    return prod


def _prod_rg_plane(
    prod: pd.DataFrame,
    train_rg: pd.DataFrame,
    *,
    stem: str = "",
    track: str = "",
) -> pd.DataFrame:
    """rg-плоскость prod для model-маршрута: shared clf∩rg → ``*__rg``.

    В output модели shared-фичи лежат под базовым именем, а в train_rg —
    с ``__rg``. Если output УЖЕ содержит ``X__rg``, rename ``X → X__rg``
    дал бы дубликат метки — такую колонку не трогаем.
    """
    bases = [
        c[: -len("__rg")]
        for c in train_rg.columns
        if c.endswith("__rg") and c[: -len("__rg")] in prod.columns
    ]
    already = [b for b in bases if f"{b}__rg" in prod.columns]
    rename = {b: f"{b}__rg" for b in bases if b not in already}
    if already:
        logger.info(
            "prod output rg plane || stem=%s track=%s || __rg уже в output, "
            "rename не нужен || n=%s",
            stem,
            track,
            len(already),
        )
    if rename:
        logger.info(
            "prod output rg plane || stem=%s track=%s || __rg renamed=%s",
            stem,
            track,
            len(rename),
        )
    return prod.rename(columns=rename)


def _prod_features_for_input(
    raw: pd.DataFrame,
    *,
    stem: str,
    track: str = "",
) -> pd.DataFrame:
    """Сырые фичи запроса ОИСУУ (JSON list[dict]) + фильтры prod-строк."""
    if raw.empty:
        return raw
    prod = expand_querulus_request_features(raw)
    logger.info(
        "prod input expanded || stem=%s track=%s || logs=%s → rows=%s || shape=%s",
        stem,
        track,
        len(raw),
        len(prod),
        tuple(prod.shape),
    )
    if prod.empty:
        logger.warning(
            "prod input empty || stem=%s track=%s (нет dict-записей в JSON)",
            stem,
            track,
        )
        return prod
    prod = apply_prod_filter(prod, stem=stem, track=track)
    logger.info(
        "prod input || stem=%s track=%s || shape=%s",
        stem,
        track,
        tuple(prod.shape),
    )
    return prod


def resolve_drift_features(
    configured: Iterable[str],
    train: pd.DataFrame,
    prod: pd.DataFrame,
    *,
    stem: str,
    source: str = "config",
    train_extra: pd.DataFrame | None = None,
    prod_extra: pd.DataFrame | None = None,
) -> tuple[list[str], list[str]]:
    """Вернуть ``(usable, missing)``; missing → строки с пустым PSI в таблице.

    ``train_extra`` / ``prod_extra`` — вторая плоскость (rg: ``__rg``-колонки),
    чтобы shared-фичи не считались отсутствующими.
    """
    wanted = [c for c in configured if c and c not in META_COLS]
    if not wanted:
        raise ValueError(
            f"Empty features for stem={stem!r} (source={source}). "
            "Проверьте pickle model_config.features или config.features."
        )

    train_cols = set(train.columns)
    if train_extra is not None:
        train_cols |= set(train_extra.columns)
    prod_cols = set(prod.columns)
    if prod_extra is not None:
        prod_cols |= set(prod_extra.columns)
    missing_train = [c for c in wanted if c not in train_cols]
    missing_prod = [c for c in wanted if c not in prod_cols]
    if missing_train:
        logger.warning(
            "ALERT datadrift feature NOT IN TRAIN || stem=%s || source=%s || "
            "n=%s || cols=%s",
            stem,
            source,
            len(missing_train),
            missing_train,
        )
    if missing_prod:
        logger.warning(
            "ALERT datadrift feature NOT IN PROD || stem=%s || source=%s || "
            "n=%s || cols=%s",
            stem,
            source,
            len(missing_prod),
            missing_prod,
        )

    features = [c for c in wanted if c in train_cols and c in prod_cols]
    missing = [c for c in wanted if c not in features]
    if missing:
        logger.warning(
            "ALERT datadrift features MISSING → row with empty PSI || "
            "stem=%s || source=%s || wanted=%s || used=%s || missing=%s || cols=%s",
            stem,
            source,
            len(wanted),
            len(features),
            len(missing),
            missing,
        )
    else:
        logger.info(
            "datadrift features ok || stem=%s || source=%s || n=%s",
            stem,
            source,
            len(features),
        )
    return features, missing


def _load_train_state(
    settings: Settings,
    model: dict[str, Any],
) -> dict[str, Any] | None:
    """Hive train + pickle для одной модели (считается один раз на прогон).

    Модели main/second в ``DEFAULT_DRIFT_MODELS``; маршруты от slot/stem
    не зависят — своп = замена slot/stem/hive/pickle + train_filter.
    """
    slot = str(model.get("slot", "main") or "main")
    stem = str(model.get("stem", "") or "")
    hive = str(model.get("hive", "") or "")
    logger.info("datadrift model || slot=%s stem=%s hive=%s", slot, stem, hive)

    train_raw = load_reference_dataset(settings, hive_table=hive)
    logger.info(
        "datadrift train Hive || stem=%s || shape=%s",
        stem,
        tuple(train_raw.shape),
    )
    train_raw = apply_train_filter(
        train_raw,
        model.get("train_filter"),
        stem=stem,
    )
    logger.info(
        "datadrift train after filter || stem=%s || shape=%s",
        stem,
        tuple(train_raw.shape),
    )
    if train_raw.empty:
        logger.warning(
            "skip model || slot=%s stem=%s — train empty after train_filter",
            slot,
            stem,
        )
        return None

    pickle_override = str(model.get("pickle") or "")
    clf, rg = load_model_pair(stem, pickle_override=pickle_override)
    clf_cfg = _model_config_from_result(clf)
    rg_cfg = _model_config_from_result(rg)
    label_maps = build_category_label_maps(clf_cfg, rg_cfg)
    train_clf, train_rg = prepare_train_like_service(
        train_raw,
        stem=stem,
        clf=clf,
        rg=rg,
        train_filter=model.get("train_filter"),
    )
    logger.info(
        "datadrift train prepared || stem=%s || clf.shape=%s || rg.shape=%s || "
        "cat_cols=%s",
        stem,
        tuple(train_clf.shape),
        tuple(train_rg.shape),
        sorted(c for c in label_maps if c in train_clf.columns or c in train_rg.columns),
    )

    explicit = model.get("features")
    if explicit:
        wanted = list(explicit)
        feat_source = "config"
    else:
        wanted = features_from_model_configs(clf_cfg, rg_cfg)
        feat_source = "pickle.model_config"
        logger.info(
            "datadrift features ← pickle || stem=%s || n=%s || cols=%s",
            stem,
            len(wanted),
            wanted,
        )

    clf_feat_names = {
        str(f.name)
        for f in (getattr(clf_cfg, "features", None) or [])
        if getattr(f, "name", None)
    }
    return {
        "slot": slot,
        "stem": stem,
        "clf": clf,
        "rg": rg,
        "clf_cfg": clf_cfg,
        "rg_cfg": rg_cfg,
        "label_maps": label_maps,
        "train_clf": train_clf,
        "train_rg": train_rg,
        "train_clf_labels": decode_category_columns(train_clf, label_maps),
        "train_rg_labels": decode_category_columns(train_rg, label_maps),
        "wanted": wanted,
        "feat_source": feat_source,
        "clf_name": str(getattr(clf_cfg, "name", "") or f"{stem}_clf"),
        "rg_name": str(getattr(rg_cfg, "name", "") or f"{stem}_rg"),
        "clf_feat_names": clf_feat_names,
    }


def _drift_parts_for_route(
    state: dict[str, Any],
    prod_clf: pd.DataFrame,
    prod_rg: pd.DataFrame,
    *,
    track: str,
    restrict_to: Iterable[str] | None = None,
    run_date: date | None = None,
    engine: str = "native",
) -> list[pd.DataFrame]:
    """PSI/KL/JS для одной модели на одной prod-плоскости (clf + rg части).

    ``run_date`` — день среза логов (``date`` в таблице); None — сегодня.
    ``restrict_to`` — колонки, реально пришедшие в запросе (input-трек):
    FE-фичи считает сервис, в ОИСУУ→SPR их нет, drift по NaN-заглушкам
    бессмыслен.
    """
    stem = state["stem"]
    train_clf, train_rg = state["train_clf"], state["train_rg"]
    label_maps = state["label_maps"]

    wanted = list(state["wanted"])
    excluded: list[str] = []
    if restrict_to is not None:
        present = {str(c) for c in restrict_to}
        kept: list[str] = []
        for col in wanted:
            base = str(col)
            if base.endswith("__rg"):
                base = base[: -len("__rg")]
            (kept if base in present else excluded).append(str(col))
        wanted = kept
    if excluded:
        logger.info(
            "datadrift input features limited || stem=%s || track=%s || kept=%s || "
            "not_in_request=%s",
            stem,
            track,
            len(wanted),
            excluded,
        )

    prod_labels_clf = decode_category_columns(prod_clf, label_maps)
    prod_labels_rg = decode_category_columns(prod_rg, label_maps)

    features, missing = resolve_drift_features(
        wanted,
        train_clf,
        prod_clf,
        stem=stem,
        source=state["feat_source"],
        train_extra=train_rg,
        prod_extra=prod_rg,
    )
    # missing → к какой внутренней модели относится фича (__rg = shared в rg)
    clf_missing = [c for c in missing if c in state["clf_feat_names"]]
    rg_missing = [c for c in missing if c not in state["clf_feat_names"]]

    clf_feats = [c for c in features if c in train_clf.columns]
    rg_feats = [c for c in features if c in train_rg.columns]
    # в prod-плоскости этого маршрута колонки может не быть — тогда в missing
    clf_missing += [c for c in clf_feats if c not in prod_clf.columns]
    clf_feats = [c for c in clf_feats if c in prod_clf.columns]
    rg_missing += [c for c in rg_feats if c not in prod_rg.columns]
    rg_feats = [c for c in rg_feats if c in prod_rg.columns]

    common = dict(
        stem=stem,
        track=track,
        categorical_columns=label_maps.keys(),
        engine=engine,
    )
    parts: list[pd.DataFrame] = []
    if clf_feats:
        parts.append(
            compute_datadrift(
                train_clf,
                prod_clf,
                clf_feats,
                model_name=state["clf_name"],
                missing_features=clf_missing,
                train_labels=state["train_clf_labels"],
                prod_labels=prod_labels_clf,
                run_date=run_date,
                **common,
            )
        )
    elif clf_missing:
        parts.append(
            compute_datadrift(
                train_clf,
                prod_clf,
                (),
                model_name=state["clf_name"],
                missing_features=clf_missing,
                run_date=run_date,
                **common,
            )
        )
    if rg_feats:
        parts.append(
            compute_datadrift(
                train_rg,
                prod_rg,
                rg_feats,
                model_name=state["rg_name"],
                missing_features=rg_missing,
                train_labels=state["train_rg_labels"],
                prod_labels=prod_labels_rg,
                run_date=run_date,
                **common,
            )
        )
    elif rg_missing:
        parts.append(
            compute_datadrift(
                train_rg,
                prod_rg,
                (),
                model_name=state["rg_name"],
                missing_features=rg_missing,
                run_date=run_date,
                **common,
            )
        )
    logger.info(
        "datadrift route done || track=%s || stem=%s || features=%s || "
        "missing=%s || clf_feats=%s || rg_feats=%s || rows=%s",
        track,
        stem,
        len(features),
        len(missing),
        len(clf_feats),
        len(rg_feats),
        sum(len(p) for p in parts),
    )
    return [p for p in parts if not p.empty]


def main() -> int:
    """Точка входа: маршруты Oracle × модели (Hive train) → append в Motor.

    ``_DRIFT_ROUTES`` задаёт:
      * какими маршрутами spr_uu_json_log читать prod
        (``system_from`` / ``system_to``);
      * как развернуть JSON (``kind``: input | model);
      * ``track`` — значение в таблице (маршрут).

    История: логи маршрута режутся на скользящие окна
    ``_DRIFT_WINDOW_DAYS`` дней по ``time_stamp``; PSI точки на дату D — на
    prod-строках ``D-13 … D``; сегодняшний день и уже записанные дни
    пропускаются (guard: date/model_name/track).

    Фильтры prod-строк (`apply_prod_filter`) — в этом модуле.
    """
    settings = load_settings()
    if not settings.drift_models:
        raise ValueError("DEFAULT_DRIFT_MODELS is empty in pipeline/config.py")

    routes = _DRIFT_ROUTES
    logger.info(
        "datadrift ← Hive×%s models × Oracle×%s routes → %s.%s || engine=%s",
        len(settings.drift_models),
        len(routes),
        settings.schema,
        settings.table_drift,
        settings.drift_engine,
    )

    states: list[dict[str, Any]] = []
    for model in settings.drift_models:
        state = _load_train_state(settings, model)
        if state is not None:
            states.append(state)
    if not states:
        logger.warning("No train data — skip datadrift write")
        return 0

    parts: list[pd.DataFrame] = []
    engine = get_engine(settings.grafana_sqlalchemy_url)
    existing = _existing_drift_keys(engine, settings)
    today = datetime.now().date()
    for route in routes:
        track = str(route.get("track") or route.get("kind") or "")
        kind = str(route.get("kind") or "model").strip().lower()
        raw = _fetch_route_logs(settings, route)
        if raw.empty:
            logger.warning("skip route || track=%s — no Oracle logs", track)
            continue
        dates = _log_dates(raw)
        if dates.empty:
            logger.warning(
                "skip route || track=%s — no time_stamp for drift history", track
            )
            continue
        for state in states:
            slot, stem = state["slot"], state["stem"]
            window_slices = _window_slices(
                raw,
                dates,
                existing=existing,
                track=track,
                model_names=(state["clf_name"], state["rg_name"]),
                today=today,
            )
            if not window_slices:
                logger.info(
                    "datadrift history || track=%s || stem=%s || no new days",
                    track,
                    stem,
                )
                continue
            logger.info(
                "datadrift history || track=%s || stem=%s || window=%sd "
                "|| points=%s || %s → %s",
                track,
                stem,
                _DRIFT_WINDOW_DAYS,
                len(window_slices),
                window_slices[0][0],
                window_slices[-1][0],
            )
            for run_date, day_raw in window_slices:
                if kind == "input":
                    prod_raw = _prod_features_for_input(
                        day_raw,
                        stem=stem,
                        track=track,
                    )
                    if prod_raw.empty:
                        logger.warning(
                            "skip model on route || slot=%s stem=%s track=%s "
                            "date=%s — no prod input rows",
                            slot,
                            stem,
                            track,
                            run_date,
                        )
                        continue
                    prod_clf, prod_rg = prepare_prod_like_service(
                        prod_raw,
                        stem=stem,
                        clf=state["clf"],
                        rg=state["rg"],
                        track=track,
                    )
                    route_kwargs = {"restrict_to": set(prod_raw.columns)}
                else:
                    prod = _prod_features_for_model(
                        day_raw,
                        slot=slot,
                        stem=stem,
                        track=track,
                        label_maps=state["label_maps"],
                    )
                    if prod.empty:
                        logger.warning(
                            "skip model on route || slot=%s stem=%s track=%s "
                            "date=%s — no prod output rows",
                            slot,
                            stem,
                            track,
                            run_date,
                        )
                        continue
                    prod_clf = prod
                    prod_rg = _prod_rg_plane(
                        prod,
                        state["train_rg"],
                        stem=stem,
                        track=track,
                    )
                    route_kwargs = {}
                parts.extend(
                    _drift_parts_for_route(
                        state,
                        prod_clf,
                        prod_rg,
                        track=track,
                        run_date=run_date,
                        engine=settings.drift_engine,
                        **route_kwargs,
                    )
                )

    if not parts:
        logger.warning("Empty datadrift report")
        return 0
    report = pd.concat(parts, ignore_index=True)
    n = write_append_guarded(
        report,
        engine=engine,
        table=settings.table_drift,
        schema=settings.schema,
        guard_cols=["date", "model_name", "track"],
    )
    over = int((report["PSI"] > settings.psi_threshold).sum()) if "PSI" in report else 0
    logger.info(
        "datadrift done || rows_written=%s || models=%s || routes=%s || "
        "psi_over_threshold=%s",
        n,
        len(states),
        [str(r.get("track") or r.get("kind")) for r in routes],
        over,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
