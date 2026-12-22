"""Классы инструментов, ремонт и рекомендации ЕМР/директора."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from querulus.fin_effect.excel_monitoring import (  # noqa: E402
    INSTRUMENT_MODEL,
    INSTRUMENT_MODEL_RULES,
    INSTRUMENT_NONE,
    INSTRUMENT_REPAIR,
    INSTRUMENT_RULES,
    ULTIMATE_HORIZON_DAYS,
    GroupRetroPriors,
    _add_outcomes,
    _agreement_funnel_tables,
    _agreement_instrument_tables,
    _attach_agreement_instruments,
    _money_cell,
    _recommended_extra_summary,
)


def _frame(**columns):
    sizes = [
        len(value) for value in columns.values() if hasattr(value, "__len__")
    ]
    size = max(sizes, default=1)
    base = {
        "_result": 1,
        "_model_payout_amount": 100.0,
        "_recommended_extra": 100.0,
        "ПереплатаЕМР+(безКВ)": 0.0,
        "СогласованнаяСуммаКВ": 0.0,
    }
    base.update(columns)
    for key, value in base.items():
        if not hasattr(value, "__len__"):
            base[key] = [value] * size
    return pd.DataFrame(base)


class InstrumentAppliedTests(unittest.TestCase):
    def test_classification_by_result_and_other_costs(self):
        frame = _frame(
            _result=[1, 1, 1, 0, -100, -100, 1, 1],
            _recommended_extra=[
                200.0,
                200.0,
                200.0,
                0.0,
                0.0,
                0.0,
                500.0,
                0.0,
            ],
            _model_payout_amount=[
                50.0,
                200.0,
                300.0,
                100.0,
                100.0,
                0.0,
                0.0,
                0.0,
            ],
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [
                INSTRUMENT_MODEL,
                INSTRUMENT_MODEL,
                INSTRUMENT_MODEL_RULES,
                INSTRUMENT_RULES,
                INSTRUMENT_RULES,
                INSTRUMENT_NONE,
                INSTRUMENT_NONE,
                INSTRUMENT_NONE,
            ],
        )
        self.assertEqual(
            out["_model_rec"].tolist(),
            [True, True, True, False, False, False, False, False],
        )
        self.assertEqual(
            out["_rules"].tolist(),
            [False, False, True, True, True, False, False, False],
        )
        self.assertEqual(
            out["_instrument_applied"].tolist(),
            [True, True, True, True, True, False, False, False],
        )

    def test_result_one_with_zero_topup_is_none(self):
        frame = _frame(
            _result=[1, 1],
            _recommended_extra=[200.0, 200.0],
            _model_payout_amount=[0.0, 0.0],
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_NONE, INSTRUMENT_NONE],
        )
        self.assertEqual(out["_instrument_applied"].tolist(), [False, False])

    def test_control_with_other_costs_is_rules(self):
        frame = _frame(
            _result=[-100, 1],
            _recommended_extra=[0.0, 500.0],
            _model_payout_amount=[500.0, 500.0],
            **{
                "Выплата по модели": [1, 1],
                "ДополнительныеВыплатыЗаявлено_Иные затраты": [0, 0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_RULES, INSTRUMENT_MODEL],
        )

    def test_broken_flag_and_declared_extra_are_ignored(self):
        frame = _frame(
            _result=[1, -100, 0],
            _recommended_extra=[200.0, 0.0, 0.0],
            _model_payout_amount=[0.0, 0.0, 10.0],
            **{
                "Выплата по модели": [1, 1, 0],
                "ДополнительныеВыплатыЗаявлено_Иные затраты": [
                    500.0,
                    500.0,
                    0.0,
                ],
                "ЕМР+20": [1, 1, 0],
                "Выплата из лимитов директоров филиалов": [1, 1, 0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_NONE, INSTRUMENT_NONE, INSTRUMENT_RULES],
        )

    def test_amount_rules_override_emr_flags(self):
        frame = _frame(
            _result=[1, 1],
            _recommended_extra=[500.0, 500.0],
            _model_payout_amount=[100.0, 600.0],
            **{
                "Выплата по модели": [0, 0],
                "ЕМР+20": [1, 0],
                "Выплата из лимитов директоров филиалов": [0, 0],
                "ДополнительныеВыплатыЗаявлено_Иные затраты": [0, 0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_MODEL, INSTRUMENT_MODEL_RULES],
        )

    def test_missing_other_costs_column_does_not_fall_back_to_flags(self):
        frame = pd.DataFrame(
            {
                "_result": [1, -100],
                "_recommended_extra": [200.0, 0.0],
                "_has_other_costs": [False, False],
                "_model_payout_amount": [0.0, 0.0],
                "_payout_by_model": [True, True],
                "Выплата по модели": [1, 1],
                "ДополнительныеВыплатыЗаявлено_Иные затраты": [500.0, 500.0],
                "ПереплатаЕМР+(безКВ)": [0.0, 0.0],
                "СогласованнаяСуммаКВ": [0.0, 0.0],
            }
        )
        out, warnings = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_NONE, INSTRUMENT_NONE],
        )
        self.assertEqual(out["_instrument_applied"].tolist(), [False, False])
        self.assertTrue(
            any("Иные затраты" in message for message in warnings), warnings
        )


class CombinedTopupTests(unittest.TestCase):
    """Доплата в мониторинге = Иные затраты + Разница_СТОА_ЕМР."""

    def test_combined_topup_includes_repair_difference(self):
        frame = _frame(
            _result=[1, -100, 1],
            _model_payout_amount=[100.0, 0.0, 0.0],
            **{
                "ФормаВозмещения": [
                    "Денежная",
                    "Ремонт",
                    "Ремонт по направлению",
                ],
                "ПереплатаЕМР+(безКВ)": [50.0, 700.0, 300.0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_model_payout_amount"].tolist(), [100.0, 0.0, 0.0]
        )
        self.assertEqual(
            out["_repair_overpay_amount"].tolist(), [0.0, 700.0, 300.0]
        )
        self.assertEqual(
            out["_extra_payout_amount"].tolist(), [100.0, 700.0, 300.0]
        )

    def _tables_frame(self):
        return pd.DataFrame(
            {
                "_group": ["model", "model", "control", "control"],
                "_filial": ["A", "A", "A", "A"],
                "_loss": ["1", "2", "3", "4"],
                "_agreement": [True, False, False, False],
                "_is_repair": [False, True, False, True],
                "_instrument_class": [
                    INSTRUMENT_MODEL,
                    INSTRUMENT_REPAIR,
                    INSTRUMENT_NONE,
                    INSTRUMENT_REPAIR,
                ],
                "_instrument_applied": [True, False, False, False],
                "_model_called": [True, True, False, False],
                "_result": [1, 1, -100, -100],
                "_paid_to_date": [1000.0] * 4,
                "_recommended_extra": [200.0, 0.0, 0.0, 0.0],
                "_model_payout_amount": [100.0, 0.0, 0.0, 0.0],
                "_repair_overpay_amount": [0.0, 500.0, 0.0, 300.0],
                "_extra_payout_amount": [100.0, 500.0, 0.0, 300.0],
                "_emr_recommended_amount": [50.0, 0.0, 0.0, 0.0],
                "_director_recommended_amount": [0.0, 0.0, 0.0, 0.0],
            }
        )

    def test_summary_and_money_cell_use_combined_topup(self):
        part = self._tables_frame()
        summary = _recommended_extra_summary(part).set_index("segment")
        self.assertEqual(summary.loc["control", "sum_other_costs"], 0.0)
        self.assertEqual(summary.loc["control", "sum_repair_overpay"], 300.0)
        self.assertEqual(summary.loc["control", "sum_extra_payout"], 300.0)
        self.assertEqual(summary.loc["model", "sum_other_costs"], 100.0)
        self.assertEqual(summary.loc["model", "sum_repair_overpay"], 500.0)
        self.assertEqual(summary.loc["model", "sum_extra_payout"], 600.0)

        cell = _money_cell(part)
        self.assertEqual(cell["sum_extra_payout"], 900.0)
        self.assertEqual(cell["sum_recommended_used"], 100.0)
        self.assertEqual(cell["sum_over_recommended"], 0.0)

    def test_instrument_and_funnel_money_include_repair_row(self):
        part = self._tables_frame()
        _, money, by_filial, _ = _agreement_instrument_tables(part)
        all_rows = money.loc[money["segment"].eq("all")].set_index(
            "instrument"
        )
        self.assertEqual(all_rows.loc[INSTRUMENT_MODEL, "sum_extra_payout"], 100.0)
        self.assertEqual(all_rows.loc[INSTRUMENT_REPAIR, "n"], 2)
        self.assertEqual(
            all_rows.loc[INSTRUMENT_REPAIR, "sum_extra_payout"], 800.0
        )
        model_repair = by_filial.loc[
            by_filial["segment"].eq("model")
            & by_filial["instrument"].eq(INSTRUMENT_REPAIR)
        ].iloc[0]
        self.assertEqual(model_repair["sum_extra_payout"], 500.0)

        _, funnel_money = _agreement_funnel_tables(part)
        no_agr = funnel_money.loc[
            funnel_money["stage"].str.contains("без соглашения", regex=False)
        ].iloc[0]
        self.assertEqual(no_agr["sum_extra_payout"], 800.0)


class RepairAndRecommendationTests(unittest.TestCase):
    """Ремонт — отдельная категория; рекомендации ЕМР/директора — не факт."""

    def test_repair_is_separate_and_not_topup(self):
        frame = _frame(
            _result=[1, -100, 1],
            _recommended_extra=[43205.4, 0.0, 43205.4],
            _model_payout_amount=[0.0, 0.0, 55521.0],
            **{
                "ФормаВозмещения": [
                    "Ремонт",
                    "Ремонт по направлению",
                    "Денежная",
                ],
                "ПереплатаЕМР+(безКВ)": [55521.0, 1000.0, 55521.0],
                "СогласованнаяСуммаКВ": [12000.0, 12000.0, 0.0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_REPAIR, INSTRUMENT_REPAIR, INSTRUMENT_MODEL_RULES],
        )
        self.assertEqual(
            out["_repair_overpay_amount"].tolist(), [55521.0, 1000.0, 0.0]
        )
        self.assertEqual(
            out["_emr_recommended_amount"].tolist(), [0.0, 0.0, 55521.0]
        )
        self.assertEqual(
            out["_director_recommended_amount"].tolist(), [0.0, 0.0, 0.0]
        )
        self.assertEqual(
            out["_instrument_applied"].tolist(), [False, False, True]
        )

    def test_case_11679896_recommended_emr_and_actual_topup(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[43205.40],
            _model_payout_amount=[55521.0],
            **{
                "ПереплатаЕМР+(безКВ)": [55521.0],
                "СогласованнаяСуммаКВ": [0.0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        row = out.iloc[0]
        self.assertEqual(row["_instrument_class"], INSTRUMENT_MODEL_RULES)
        self.assertEqual(row["_model_payout_amount"], 55521.0)
        self.assertEqual(row["_emr_recommended_amount"], 55521.0)
        self.assertEqual(row["_director_recommended_amount"], 0.0)

    def test_director_recommendation_is_not_actual_topup(self):
        frame = _frame(
            _result=[-100],
            _recommended_extra=[0.0],
            _model_payout_amount=[0.0],
            СогласованнаяСуммаКВ=12_000.0,
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_director_recommended_amount"].tolist(), [12_000.0]
        )
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_NONE])
        self.assertEqual(out["_instrument_applied"].tolist(), [False])


class RepairResidualTests(unittest.TestCase):
    def _priors(self):
        return GroupRetroPriors(
            group="pilot",
            filials=("A",),
            n_rows=1,
            n_positive=1,
            n_positive_with_od=1,
            p_ultimate=1.0,
            k_ultimate=1.0,
            mean_positive_psr=1000.0,
            mean_psr_all=1000.0,
            p_fu_given_psr=0.0,
            p_court_given_psr=0.0,
            fu_fee=0.0,
            court_fee=0.0,
        )

    def _frame(self):
        return pd.DataFrame(
            {
                "_od": [1000.0, 1000.0, 1000.0, 1000.0],
                "_is_repair": [True, False, False, True],
                "_agreement": [False, False, True, False],
                "_observed_psr": [0.0, 0.0, 0.0, 200.0],
                "_paid_to_date": [500.0, 500.0, 500.0, 500.0],
                "_age_days": [float(ULTIMATE_HORIZON_DAYS)] * 4,
                "_group": ["control", "control", "model", "control"],
                "_result": [-100, -100, 1, -100],
                "_model_rec": [False, False, True, False],
                "_recommended_extra": [0.0, 0.0, 0.0, 0.0],
            }
        )

    def test_repair_residual_is_zero_in_both_branches(self):
        for compliance_100 in (False, True):
            with self.subTest(compliance_100=compliance_100):
                out = _add_outcomes(
                    self._frame(),
                    self._priors(),
                    residual_share=0.07,
                    discount_rate=0.12,
                    compliance_100=compliance_100,
                )
                suffix = "_100" if compliance_100 else ""
                self.assertEqual(
                    out[f"_remaining_nominal{suffix}"].tolist(),
                    [0.0, 1000.0, 70.0, 0.0],
                )
                self.assertEqual(
                    out[f"Yult{suffix}"].tolist(),
                    [500.0, 1500.0, 570.0, 700.0],
                )



if __name__ == "__main__":
    unittest.main()
