"""Local-only: synthetic monitoring/retro → pipeline fin_effect + write."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SYNTH = Path(__file__).resolve().parent
_MONITORING = _SYNTH.parents[1]
if str(_MONITORING) not in sys.path:
    sys.path.insert(0, str(_MONITORING))

from pipeline.fin_effect import (  # noqa: E402
    FILIAL_ALL,
    PILOT_FILIALS,
    WIDE_COLS,
    FinEffectJob,
    _finalize_wide,
    _read_run_config,
    build_wide_frame,
    compute_fin_effect_snapshot,
)
from pipeline.settings import load_settings  # noqa: E402
from pipeline.stream_check import run_stream_check  # noqa: E402
from pipeline.write_sql import get_engine, write_replace_weeks  # noqa: E402
from querulus.fin_effect.excel_monitoring import (  # noqa: E402
    RESULT_OUT_OF_MODEL,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("local.fin_effect")

_MAIN_MODELS = (
    {
        "stem": "querulus_ansamble_2026_04_18_v1",
        "label": "querulus_ansamble_2026_04_18_v1",
        "seed": 42,
    },
)


def _build_monitoring_claims(*, n_rows: int, seed: int) -> pd.DataFrame:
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
            "Убыток": [
                incident_id if index % 2 == 0 else f"{incident_id}-B"
                for index, incident_id in enumerate(
                    f"SYN-{idx // 2:06d}" for idx in range(n_rows)
                )
            ],
            "НомерИнцидент": [
                f"SYN-{index // 2:06d}" for index in range(n_rows)
            ],
            "Филиал": rng.choice(PILOT_FILIALS, size=n_rows),
            "ФормаВозмещения": np.where(agreement, "Соглашение", "Денежная"),
            "УбытокСтатус": "Первичный",
            "ТипОбъектаАвтотранспорт": 1,
            "РезультатПроверки": result,
            "СуммаПлатежа": rng.uniform(30_000, 250_000, n_rows),
            "СуммаКВыплате": rng.uniform(30_000, 250_000, n_rows),
            "СуммаОсновногоДолгаЗаявлено": rng.uniform(
                20_000, 300_000, n_rows
            ),
            "Сумма рекомендованная к доплате по модулю": np.where(
                result == 1, rng.uniform(10_000, 80_000, n_rows), 0.0
            ),
            "Иные затраты": np.where(
                instrument_applied, rng.uniform(5_000, 60_000, n_rows), 0.0
            ),
            "Выплата по модели": model_payout.astype(int),
            "Заключено соглашение": agreement.astype(int),
            "ВызовМодельСутяжность": np.where(
                result != RESULT_OUT_OF_MODEL,
                1,
                (rng.random(n_rows) < 0.35).astype(int),
            ),
            "Дата вызова модели сутяжности": today
            - pd.to_timedelta(rng.integers(0, 120, n_rows), unit="D"),
            "ДатаЗаявления": today
            - pd.to_timedelta(rng.integers(0, 120, n_rows), unit="D"),
            "Cумма выплаты по претензии": psr,
            "Сумма выплат по ФУ": 0.0,
            "Сумма выплаты по суду": 0.0,
            "ЕМР+20": ((rng.random(n_rows) < 0.12) & agreement).astype(int),
            "ПереплатаЕМР+(безКВ)": 0.0,
            "Выплата из лимитов директоров филиалов": (
                (rng.random(n_rows) < 0.10) & agreement
            ).astype(int),
            "СогласованнаяСуммаКВ": 0.0,
            "ДополнительныеВыплатыЗаявлено_Иные затраты": np.where(
                declared_extra,
                rng.uniform(1_000, 50_000, n_rows),
                0.0,
            ),
        }
    )
    frame["СуммаКВыплате"] = frame["СуммаПлатежа"]
    frame["ПереплатаЕМР+(безКВ)"] = np.where(
        frame["ЕМР+20"].eq(1), rng.uniform(3_000, 40_000, n_rows), 0.0
    )
    frame["СогласованнаяСуммаКВ"] = np.where(
        frame["Выплата из лимитов директоров филиалов"].eq(1),
        rng.uniform(5_000, 50_000, n_rows),
        0.0,
    )
    return frame


def _build_synthetic_retro(*, n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nonpilot = (
        "Московский",
        "Санкт-Петербургский",
        "Казанский",
        "Новосибирский",
    )
    filials = list(PILOT_FILIALS) + list(nonpilot)
    end = pd.Timestamp("2025-06-30")
    start = end - pd.DateOffset(years=2)
    days = (end - start).days
    dates = start + pd.to_timedelta(
        rng.integers(0, max(days, 1), n_rows), unit="D"
    )
    amount = rng.uniform(20_000, 200_000, n_rows)
    return pd.DataFrame(
        {
            "FILIAL": rng.choice(filials, size=n_rows),
            "LOSS_DATE": dates,
            "TARGET_FREQ_AMOUNT": amount,
            "RECOVEREDMAINDEBT_LAST_INST_SUM": amount
            * rng.uniform(0.3, 0.9, n_rows),
            "Сумма_взыскано_по_ФУ": np.where(
                rng.random(n_rows) < 0.1, amount * 0.2, 0.0
            ),
            "Суммы_взыскано_по_иску": np.where(
                rng.random(n_rows) < 0.05, amount * 0.3, 0.0
            ),
        }
    )


def build_synthetic_frames(
    *, n_monitoring: int = 400, n_retro: int = 800, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    monitoring = _build_monitoring_claims(n_rows=n_monitoring, seed=seed)
    today = pd.Timestamp.today().normalize()
    pilot_start = pd.Timestamp("2026-04-20")
    span = max((today - pilot_start).days, 30)
    rng = np.random.default_rng(seed)
    monitoring["ДатаЗаявления"] = pilot_start + pd.to_timedelta(
        rng.integers(0, span, len(monitoring)), unit="D"
    )
    monitoring["Дата вызова модели сутяжности"] = monitoring["ДатаЗаявления"]
    monitoring["ДатаУрегулирования"] = monitoring["ДатаЗаявления"]
    retro = _build_synthetic_retro(n_rows=n_retro, seed=seed + 1)
    return monitoring, retro


def main() -> int:
    data_dir = Path(os.environ.get("SYNTHETIC_DATA_DIR", str(_SYNTH / "data")))
    data_dir.mkdir(parents=True, exist_ok=True)
    mon_path = data_dir / "fin_effect_monitoring.csv"
    retro_path = data_dir / "fin_effect_retro.csv"
    settings = load_settings()

    jobs: list[FinEffectJob] = []
    for i, model in enumerate(_MAIN_MODELS):
        if i == 0 and mon_path.is_file() and retro_path.is_file():
            monitoring = pd.read_csv(mon_path)
            retro = pd.read_csv(retro_path)
        else:
            monitoring, retro = build_synthetic_frames(seed=int(model["seed"]))
            if i == 0:
                monitoring.to_csv(mon_path, index=False)
                retro.to_csv(retro_path, index=False)
        jobs.append(
            FinEffectJob(
                monitoring_df=monitoring.copy(),
                retro_df=retro.copy(),
                stem=model["stem"],
                model_label=model["label"],
            )
        )

    results = [compute_fin_effect_snapshot(job) for job in jobs]
    frames = [build_wide_frame(res) for res in results]
    wide = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=WIDE_COLS)
    )
    wide = _finalize_wide(wide)
    engine = get_engine(settings.grafana_sqlalchemy_url)
    # Как на контуре: проверка ручейка идёт в шаге fin_effect и до записи,
    # иначе пустой wide (мертвый control) остался бы без сигнала.
    stream_rows = run_stream_check(
        settings,
        engine=engine,
        since=_read_run_config().pilot_start,
        vitrina=jobs[0].monitoring_df,
    )
    if wide.empty:
        logger.warning(
            "Empty fin_effect wide report || stream rows=%s", stream_rows
        )
        return 0
    n = write_replace_weeks(
        wide,
        engine=engine,
        table=settings.table_fin_effect,
        schema=settings.schema,
        key_cols=["stem", "slot", "filial"],
        week_col="week_start",
    )
    logger.info(
        "local synthetic fin_effect done || rows=%s || (все)=%s || stream=%s",
        n,
        int((wide["filial"] == FILIAL_ALL).sum()),
        stream_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
