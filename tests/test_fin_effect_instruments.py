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
    _attach_agreement_instruments,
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
