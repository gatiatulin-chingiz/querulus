"""Константы пайплайна (модели, train-фильтры, таблицы Motor, пороги).

Сборка runtime-настроек из env — ``pipeline.settings.load_settings``.
"""

from __future__ import annotations

SCHEMA = "agrafana"
TABLE_ERRORS = "Querulus_errors"
TABLE_DRIFT = "Querulus_DataDrift"
TABLE_FIN_EFFECT = "Querulus_FinEffect"

# =============================================================================
# РЕДАКТИРОВАТЬ ПРИ СМЕНЕ МОДЕЛИ / ДАТАСЕТА — ТОЛЬКО ЗДЕСЬ
# =============================================================================
#
# DataDrift:
#   hive, train_filter, pickle/{stem}.pickle (фичи + decode),
#   rg: sev_target_range из train_filter (иначе column_target > 0),
#   DEFAULT_PSI_THRESHOLD, DEFAULT_DRIFT_ENGINE
#   (Oracle-маршруты и prod-фильтры — в pipeline/datadrift.py)
# FinEffect:
#   hive у slot=main (без train_filter); витрина/PILOT_FILIALS — не здесь
# Errors / alert:
#   DEFAULT_ERRORS_*, DEFAULT_EMAIL_RECEIVERS
#
# main: окно как config_cf_3 / выгрузка X_train ансамбля
# second: окно как config_prod.json (UU 2.0.0) separation.train_period
#
# Своп main/second: меняются только slot/stem/hive/pickle (+train_filter)
# в DEFAULT_DRIFT_MODELS — код маршрутов от slot не зависит.


FILIALS = (
    "Архангельский",
    "Владимирский",
    "Кемеровский",
    "Курский",
    "Магнитогорский",
    "Марийский",
    "Мурманский",
    "Омский",
    "Пермский",
    "Петропавловск-Камчатский",
    "Уфимский",
    "Ярославский",
)

_TRAIN_FILTER_MAIN = {
    "date_col": "PAYMENT_ORDER_DATE_TIME",
    "date_start": "2022-01-01",
    "date_end": "2024-05-31",
    "filial_col": "FILIAL",
    "filials": FILIALS,
    # rg-срез: TARGET_SEV.between(1, 1.5e6) inclusive
    "sev_target_range": (1, 1_500_000),
}

_TRAIN_FILTER_SECOND = {
    "date_col": "PAYMENT_ORDER_DATE_TIME",
    "date_start": "2022-01-01",
    "date_end": "2025-02-09",
    "filial_col": "FILIAL",
    "filials": FILIALS,
}

DEFAULT_DRIFT_MODELS: tuple[dict, ...] = (
    {
        "slot": "main",
        "stem": "querulus_ansamble_2026_04_18_v1",
        "hive": "models.querulus_ansamble_2026_04_18_v1",
        "train_filter": dict(_TRAIN_FILTER_MAIN),
    },
    {
        "slot": "second",
        "stem": "UU_querulus_2026_11_05_12_44_24",
        "hive": "models.UU_querulus_2026_11_05_12_44_24",
        "train_filter": dict(_TRAIN_FILTER_SECOND),
    },
)

DEFAULT_PSI_THRESHOLD = 0.3

# Движок PSI/KL/JS:
#   "native"       — pipeline.drift_metrics (квантильные бины + NaN-бин);
#   "mldataworker" — библиотечный mldataworker.datadrift.DataDrift.
# Значения разных движков несравнимы — при переключении чистить историю.
DEFAULT_DRIFT_ENGINE = "mldataworker"

DEFAULT_ERRORS_LOOKBACK_DAYS = 14
DEFAULT_ERRORS_MODEL_KINDS: tuple[str, ...] = ("Сутяжность",)

DEFAULT_EMAIL_RECEIVERS = ("Gatyatulin@vsk.ru",)

# Адресный скоуп weekly-письма: пустой кортеж = без ограничения.
# Drift-строки фильтруются по пересечению непустых списков
# (stem И model_name И track). Пример: DEFAULT_ALERT_TRACKS = ("input",).
# Внимание: одно значение — кортеж с запятой: ("input",), иначе это строка.
DEFAULT_ALERT_STEMS: tuple[str, ...] = ()
DEFAULT_ALERT_MODEL_NAMES: tuple[str, ...] = ()
DEFAULT_ALERT_TRACKS: tuple[str, ...] = ()
