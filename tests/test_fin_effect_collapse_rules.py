"""Правила схлопывания убытков в инцидент из «Как группировать инцидент»."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from querulus.fin_effect import excel_monitoring as calculation  # noqa: E402
from querulus.fin_effect.excel_explore import analytics_base_mask  # noqa: E402

LOSS = "Убыток"
INCIDENT = "НомерИнцидент"
RESULT = "РезультатПроверки"
CALL = "ВызовМодельСутяжность"
CALL_DATE = "Дата вызова модели сутяжности"
APPLICATION = "ДатаЗаявления"
PAYMENT = "СуммаПлатежа"
RECOMMENDED = "Сумма рекомендованная к доплате по модели"
AGREEMENT = "Заключено соглашение"
MODEL_PAYOUT = "Выплата по модели"
WEAR = "СтоимостьСУчетомИзноса"
REPAIR = "СуммаРемонтаБезУчётаИзноса"
MINIMIZATION = "ИтоговыйПроцентМинимизации"
PSR_PRETENSION = "Cумма выплаты по претензии"
STATUS = "УбытокСтатус"
ZONE = "ЗонаУрегулирования"
PRETENSION_TYPE = "ТипПретензии"
WRITEOFF = "УбытокСписан_НеПредоставлениеТСнаОсмотр"
REFUND = "ФормаВозмещения"
AGREEMENT = "Заключено соглашение"


def _row(loss, *, incident="I1", result=0, call_date="2026-01-05", **extra):
    row = {
        INCIDENT: incident,
        LOSS: loss,
        RESULT: result,
        CALL: 1,
        CALL_DATE: call_date,
        APPLICATION: "2026-01-01",
        PAYMENT: 100.0,
        RECOMMENDED: 10.0,
        AGREEMENT: 0,
        MODEL_PAYOUT: 0,
        WEAR: 0.0,
        MINIMIZATION: 0.0,
        ZONE: "Z1",
        PRETENSION_TYPE: "A",
    }
    row.update(extra)
    return row


def _aggregate(frame, **kwargs):
    return calculation.aggregate_monitoring_by_loss(
        frame,
        loss_col=LOSS,
        incident_col=INCIDENT,
        result_col=RESULT,
        call_col=CALL,
        call_date_col=CALL_DATE,
        application_col=APPLICATION,
        **kwargs,
    )


def _collapse(frame, **kwargs):
    refund_col = kwargs.pop("refund_col", None)
    shared = {
        key: kwargs[key]
        for key in (
            "amount_cols",
            "status_col",
            "recommended_col",
            "psr_amount_cols",
        )
        if key in kwargs
    }
    aggregated, _ = _aggregate(frame, refund_col=refund_col, **shared)
    return calculation.collapse_monitoring_to_incident(
        aggregated,
        incident_col=INCIDENT,
        loss_col=LOSS,
        result_col=RESULT,
        refund_col=refund_col,
        call_col=CALL,
        call_date_col=CALL_DATE,
        application_col=APPLICATION,
        **kwargs,
    )[0]


class LossAggregationTests(unittest.TestCase):
    def test_rows_of_one_loss_sum_amounts_before_incident(self):
        frame = pd.DataFrame(
            [
                _row("L1", call_date="2026-01-05", **{PAYMENT: 100.0}),
                _row("L1", call_date="2026-01-09", **{PAYMENT: 200.0}),
            ]
        )
        aggregated, removed = _aggregate(frame)
        self.assertEqual(removed, 1)
        self.assertEqual(len(aggregated), 1)
        self.assertEqual(aggregated[PAYMENT].iloc[0], 300.0)
        # Result и дата вызова — из строки с минимальной датой вызова.
        self.assertEqual(aggregated[RESULT].iloc[0], 0)
        self.assertEqual(
            pd.Timestamp(aggregated[CALL_DATE].iloc[0]),
            pd.Timestamp("2026-01-05"),
        )


class IncidentCollapseTests(unittest.TestCase):
    def test_first_called_loss_by_application_date_drives_model_fields(self):
        # Первый по ДатаЗаявления вызванный убыток — L3, хотя вызов L1
        # был раньше. Result и атрибуты берём из L3, рекомендацию — не SUM.
        frame = pd.DataFrame(
            [
                _row(
                    "L1",
                    result=-100,
                    call_date="2026-01-01",
                    **{
                        APPLICATION: "2026-01-03",
                        RECOMMENDED: 100.0,
                        PAYMENT: 100.0,
                        ZONE: "Z1",
                    },
                ),
                _row(
                    "L2",
                    result=None,
                    call_date=None,
                    **{
                        CALL: 0,
                        APPLICATION: "2026-01-01",
                        RECOMMENDED: 0.0,
                        PAYMENT: 50.0,
                        ZONE: "Z2",
                    },
                ),
                _row(
                    "L3",
                    result=1,
                    call_date="2026-01-05",
                    **{
                        APPLICATION: "2026-01-02",
                        RECOMMENDED: 200.0,
                        PAYMENT: 200.0,
                        ZONE: "Z3",
                    },
                ),
            ]
        )
        incident = _collapse(frame, recommended_col=RECOMMENDED).iloc[0]
        self.assertEqual(incident[RESULT], 1)
        self.assertEqual(incident[ZONE], "Z3")
        self.assertEqual(incident[RECOMMENDED], 200.0)
        self.assertEqual(incident[PAYMENT], 350.0)
        self.assertEqual(incident[LOSS], "L1; L2; L3")

    def test_flags_take_max_and_attributes_keep_first(self):
        frame = pd.DataFrame(
            [
                _row("L1", **{AGREEMENT: 1, MODEL_PAYOUT: 1, ZONE: "Z1"}),
                _row("L2", **{AGREEMENT: 1, MODEL_PAYOUT: 0, ZONE: "Z2"}),
            ]
        )
        incident = _collapse(frame).iloc[0]
        self.assertEqual(incident[AGREEMENT], 1)
        self.assertEqual(incident[MODEL_PAYOUT], 1)
        self.assertEqual(incident[ZONE], "Z1")

    def test_last_amounts_from_last_loss_by_application_date(self):
        frame = pd.DataFrame(
            [
                _row(
                    "L1",
                    **{
                        WEAR: 300.0,
                        REPAIR: 700.0,
                        APPLICATION: "2026-02-01",
                    },
                ),
                _row(
                    "L2",
                    **{
                        WEAR: 100.0,
                        REPAIR: 500.0,
                        APPLICATION: "2026-03-01",
                    },
                ),
            ]
        )
        incident = _collapse(frame).iloc[0]
        self.assertEqual(incident[WEAR], 100.0)
        self.assertEqual(incident[REPAIR], 500.0)

    def test_minimization_percent_takes_last_numeric(self):
        frame = pd.DataFrame(
            [
                _row("L1", **{MINIMIZATION: 5.0}),
                _row("L2", **{MINIMIZATION: 7.0}),
            ]
        )
        incident = _collapse(frame).iloc[0]
        self.assertEqual(incident[MINIMIZATION], 7.0)

    def test_primary_only_for_ordinary_sums_and_all_statuses_for_psr(self):
        frame = pd.DataFrame(
            [
                _row(
                    "L1",
                    **{
                        APPLICATION: "2026-01-01",
                        STATUS: "Первичный",
                        PAYMENT: 100.0,
                        PSR_PRETENSION: 0.0,
                    },
                ),
                _row(
                    "L2",
                    **{
                        APPLICATION: "2026-01-02",
                        STATUS: "Претензионный",
                        PAYMENT: 500.0,
                        PSR_PRETENSION: 500.0,
                    },
                ),
            ]
        )
        amounts = {PAYMENT, PSR_PRETENSION}
        incident = _collapse(
            frame,
            amount_cols=amounts,
            status_col=STATUS,
            psr_amount_cols={PSR_PRETENSION},
        ).iloc[0]
        self.assertEqual(incident[PAYMENT], 100.0)
        self.assertEqual(incident[PSR_PRETENSION], 500.0)
        self.assertEqual(incident[STATUS], "Первичный")

    def test_result_is_not_spread_from_sibling_losses(self):
        # Первый вызванный по ДатаЗаявления — L1 без Result. Мода/подстановка
        # из L2 запрещена: Result остаётся пустым, убыток выпадает из ITT.
        frame = pd.DataFrame(
            [
                _row(
                    "L1",
                    result=None,
                    call_date=None,
                    **{APPLICATION: "2026-01-01"},
                ),
                _row(
                    "L2",
                    result=-100,
                    call_date=None,
                    **{APPLICATION: "2026-01-02"},
                ),
            ]
        )
        incident = _collapse(frame).iloc[0]
        self.assertTrue(pd.isna(incident[RESULT]))

    def test_same_number_loss_wins_over_earlier_application_date(self):
        frame = pd.DataFrame(
            [
                _row(
                    "10",
                    incident="11",
                    result=0,
                    call_date="2026-01-01",
                    **{
                        APPLICATION: "2026-01-01",
                        ZONE: "Z10",
                        RECOMMENDED: 100.0,
                    },
                ),
                _row(
                    "11",
                    incident="11",
                    result=1,
                    call_date="2026-01-05",
                    **{
                        APPLICATION: "2026-01-02",
                        ZONE: "Z11",
                        RECOMMENDED: 200.0,
                    },
                ),
            ]
        )
        incident = _collapse(frame, recommended_col=RECOMMENDED).iloc[0]
        self.assertEqual(incident[RESULT], 1)
        self.assertEqual(incident[ZONE], "Z11")
        self.assertEqual(incident[RECOMMENDED], 200.0)

    def test_pretension_stage_agreement_is_ignored(self):
        frame = pd.DataFrame(
            [
                _row(
                    "L1",
                    **{
                        STATUS: "Первичный",
                        REFUND: "Денежная",
                        AGREEMENT: 0,
                    },
                ),
                _row(
                    "L2",
                    result=None,
                    call_date=None,
                    **{
                        CALL: 0,
                        STATUS: "Претензионный",
                        REFUND: "Соглашение",
                        AGREEMENT: 1,
                    },
                ),
            ]
        )
        incident = _collapse(frame, status_col=STATUS, refund_col=REFUND).iloc[
            0
        ]
        self.assertEqual(incident[REFUND], "Денежная")
        self.assertEqual(incident[AGREEMENT], 0)


class LossStatusTests(unittest.TestCase):
    STATUS = "УбытокСтатус"

    def test_status_prefers_primary_row_without_filtering(self):
        frame = pd.DataFrame(
            [
                _row("L1", **{self.STATUS: "Урегулирован"}),
                _row("L1", **{self.STATUS: "Первичный"}),
            ]
        )
        aggregated, removed = calculation.aggregate_monitoring_by_loss(
            frame,
            loss_col=LOSS,
            incident_col=INCIDENT,
            result_col=RESULT,
            call_col=CALL,
            call_date_col=CALL_DATE,
            application_col=APPLICATION,
            status_col=self.STATUS,
        )
        self.assertEqual(removed, 1)
        self.assertEqual(aggregated[self.STATUS].iloc[0], "Первичный")

    def test_loss_without_primary_row_stays_in_calculation(self):
        frame = pd.DataFrame([_row("L1")])
        frame[self.STATUS] = "Урегулирован"
        frame[WRITEOFF] = 0
        frame["Филиал"] = "Владимирский"
        frame["ФормаВозмещения"] = "Денежная"
        frame["ТипОбъектаАвтотранспорт"] = 1
        mask = analytics_base_mask(frame, filial_scope="pilot")
        self.assertEqual(frame.loc[mask, LOSS].tolist(), ["L1"])


class WriteoffFlagTests(unittest.TestCase):
    def _masked_losses(self, frame):
        frame["Филиал"] = "Владимирский"
        frame["ФормаВозмещения"] = "Денежная"
        frame["ТипОбъектаАвтотранспорт"] = 1
        if STATUS not in frame.columns:
            frame[STATUS] = "Первичный"
        aggregated, _ = _aggregate(frame)
        mask = analytics_base_mask(aggregated, filial_scope="pilot")
        return aggregated.loc[mask, LOSS].tolist()

    def test_only_zero_rows_survive(self):
        frame = pd.DataFrame(
            [
                _row("L1", **{WRITEOFF: 0}),
                _row("L2", **{WRITEOFF: 1}),
            ]
        )
        self.assertEqual(self._masked_losses(frame), ["L1"])

    def test_non_primary_loss_without_writeoff_stays(self):
        # Флаг списания — свойство убытка, а не денежная сумма: убыток без
        # строки «Первичный» не должен получать NaN и выпадать из базы.
        frame = pd.DataFrame([_row("L1", **{WRITEOFF: 0})])
        frame[STATUS] = "Претензионный"
        self.assertEqual(self._masked_losses(frame), ["L1"])

    def test_non_primary_written_off_loss_is_excluded(self):
        frame = pd.DataFrame([_row("L1", **{WRITEOFF: 1})])
        frame[STATUS] = "Претензионный"
        self.assertEqual(self._masked_losses(frame), [])

    def test_written_off_row_any_status_excludes_loss(self):
        frame = pd.DataFrame(
            [
                _row("L1", **{WRITEOFF: 0}),
                _row("L1", **{WRITEOFF: 1}),
            ]
        )
        frame[STATUS] = ["Первичный", "Претензионный"]
        self.assertEqual(self._masked_losses(frame), [])


if __name__ == "__main__":
    unittest.main()
