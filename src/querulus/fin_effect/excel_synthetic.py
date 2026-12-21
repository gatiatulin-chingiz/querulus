"""Синтетическая Excel-витрина для smoke-тестов мониторинга."""

from __future__ import annotations

import numpy as np
import pandas as pd

RESULT_OUT_OF_MODEL = -100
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


def build_synthetic_claims_excel(
    n_rows: int = 300,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Сохранить совместимость synthetic-источника загрузчика мониторинга."""
    if n_rows < 20:
        raise ValueError("n_rows должен быть не меньше 20")
    rng = np.random.default_rng(seed)
    result = rng.choice([RESULT_OUT_OF_MODEL, 0, 1], size=n_rows)
    model_payout = (result == 1) & (rng.random(n_rows) < 0.6)
    rules_only_payout = (result != 1) & (rng.random(n_rows) < 0.15)
    instrument_applied = model_payout | rules_only_payout
    agreement = rng.random(n_rows) < 0.5
    declared_extra = rng.random(n_rows) < 0.25
    today = pd.Timestamp.today().normalize()
    psr = np.where(
        rng.random(n_rows) < 0.08, rng.uniform(1_000, 30_000, n_rows), 0.0
    )

    frame = pd.DataFrame(
        {
            "Убыток": [f"SYN-{index:06d}" for index in range(n_rows)],
            "НомерИнцидент": [
                f"INC-{index // 2:06d}" for index in range(n_rows)
            ],
            "Филиал": rng.choice(PILOT_FILIALS, size=n_rows),
            "ФормаВозмещения": np.where(agreement, "Соглашение", "Денежная"),
            "УбытокСтатус": "Первичный",
            "ТипОбъектаАвтотранспорт": 1,
            "РезультатПроверки": result,
            "СуммаПлатежа": rng.uniform(30_000, 250_000, n_rows),
            "СуммаКВыплате": rng.uniform(30_000, 250_000, n_rows),
            "СуммаОсновногоДолгаЗаявлено": rng.uniform(
                20_000,
                300_000,
                n_rows,
            ),
            "Сумма рекомендованная к доплате по модулю": np.where(
                result == 1,
                rng.uniform(10_000, 80_000, n_rows),
                0.0,
            ),
            "Иные затраты": np.where(
                instrument_applied,
                rng.uniform(5_000, 60_000, n_rows),
                0.0,
            ),
            "Выплата по модели": model_payout.astype(int),
            "Заключено соглашение": agreement.astype(int),
            # вызов чаще у model; часть control тоже «вызывали» (ответ −100)
            "ВызовМодельСутяжность": np.where(
                result != RESULT_OUT_OF_MODEL,
                1,
                (rng.random(n_rows) < 0.35).astype(int),
            ),
            "Дата вызова модели сутяжности": today
            - pd.to_timedelta(
                rng.integers(0, 120, n_rows),
                unit="D",
            ),
            "ДатаЗаявления": today
            - pd.to_timedelta(
                rng.integers(0, 120, n_rows),
                unit="D",
            ),
            "ДатаУрегулирования": today
            - pd.to_timedelta(
                rng.integers(0, 120, n_rows),
                unit="D",
            ),
            "Cумма выплаты по претензии": psr,
            "Сумма выплат по ФУ": 0.0,
            "Сумма выплаты по суду": 0.0,
            # рычаги доплаты: ЕМР+ / лимит директора (для классов соглашений)
            "ЕМР+20": ((rng.random(n_rows) < 0.12) & agreement).astype(int),
            "ПереплатаЕМР+(безКВ)": 0.0,
            "Выплата из лимитов директоров филиалов": (
                (rng.random(n_rows) < 0.10) & agreement
            ).astype(int),
            "СогласованнаяСуммаКВ": 0.0,
            # признак применения инструмента доплаты
            "ДополнительныеВыплатыЗаявлено_Иные затраты": np.where(
                declared_extra,
                rng.uniform(1_000, 50_000, n_rows),
                0.0,
            ),
        }
    )
    frame["СуммаКВыплате"] = frame["СуммаПлатежа"]
    frame["ПереплатаЕМР+(безКВ)"] = np.where(
        frame["ЕМР+20"].eq(1),
        rng.uniform(3_000, 40_000, n_rows),
        0.0,
    )
    frame["СогласованнаяСуммаКВ"] = np.where(
        frame["Выплата из лимитов директоров филиалов"].eq(1),
        rng.uniform(5_000, 50_000, n_rows),
        0.0,
    )
    return frame
