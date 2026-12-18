"""Применение инструмента по доплате и шести сценариям."""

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
    INSTRUMENT_RULES,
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
    def test_five_scenarios(self):
        frame = _frame(
            _result=[1, 1, 1, 0, -100, 1, 0, -100],
            _recommended_extra=[
                200.0,
                200.0,
                200.0,
                0.0,
                0.0,
                200.0,
                0.0,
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

    def test_unlisted_combinations_fall_back_to_rules(self):
        frame = _frame(
            _result=[1, 0, -100],
            _recommended_extra=[0.0, 100.0, 100.0],
            _model_payout_amount=[500.0, 50.0, 50.0],
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_RULES, INSTRUMENT_RULES, INSTRUMENT_RULES],
        )
        self.assertEqual(out["_model_rec"].tolist(), [False, False, False])
        self.assertEqual(
            out["_instrument_applied"].tolist(), [True, True, True]
        )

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
        self.assertEqual(out["_model_rec"].tolist(), [False, True])
        self.assertEqual(out["_instrument_applied"].tolist(), [True, True])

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
        self.assertEqual(
            out["_instrument_applied"].tolist(), [False, False, True]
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

    def test_result_alone_is_not_a_model_payout(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[500.0],
            _model_payout_amount=[0.0],
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_NONE])
        self.assertEqual(out["_instrument_applied"].tolist(), [False])

    def test_missing_other_costs_column_does_not_fall_back_to_flags(self):
        frame = pd.DataFrame(
            {
                "_result": [1, -100],
                "_recommended_extra": [200.0, 0.0],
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


class RulesMoneyTests(unittest.TestCase):
    """Деньги правил вне «Иных затрат» — часть доплаты и признак правил."""

    def test_emr_overpay_without_other_costs_is_rules(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[0.0],
            _model_payout_amount=[0.0],
            **{"ПереплатаЕМР+(безКВ)": [50_000.0]},
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_RULES])
        self.assertEqual(out["_model_rec"].tolist(), [False])
        self.assertEqual(out["_rules"].tolist(), [True])
        self.assertEqual(out["_instrument_applied"].tolist(), [True])
        self.assertEqual(out["_total_topup_amount"].tolist(), [50_000.0])

    def test_director_limit_without_other_costs_is_rules(self):
        frame = _frame(
            _result=[-100],
            _recommended_extra=[0.0],
            _model_payout_amount=[0.0],
            **{"СогласованнаяСуммаКВ": [12_000.0]},
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_RULES])
        self.assertEqual(out["_instrument_applied"].tolist(), [True])
        self.assertEqual(out["_total_topup_amount"].tolist(), [12_000.0])

    def test_model_recommendation_without_other_costs_stays_rules(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[500.0],
            _model_payout_amount=[0.0],
            **{"ПереплатаЕМР+(безКВ)": [50_000.0]},
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_RULES])
        self.assertEqual(out["_model_rec"].tolist(), [False])

    def test_rules_money_on_top_of_model_topup_is_model_plus_rules(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[500.0],
            _model_payout_amount=[100.0],
            **{
                "ПереплатаЕМР+(безКВ)": [50_000.0],
                "СогласованнаяСуммаКВ": [12_000.0],
            },
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(), [INSTRUMENT_MODEL_RULES]
        )
        self.assertEqual(out["_model_rec"].tolist(), [True])
        self.assertEqual(out["_rules"].tolist(), [True])
        self.assertEqual(out["_total_topup_amount"].tolist(), [62_100.0])

    def test_rules_money_without_model_recommendation_is_rules(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[0.0],
            _model_payout_amount=[100.0],
            **{"ПереплатаЕМР+(безКВ)": [50_000.0]},
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_RULES])

    def test_no_channels_at_all_is_none(self):
        frame = _frame(
            _result=[1],
            _recommended_extra=[500.0],
            _model_payout_amount=[0.0],
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_NONE])
        self.assertEqual(out["_instrument_applied"].tolist(), [False])
        self.assertEqual(out["_total_topup_amount"].tolist(), [0.0])


if __name__ == "__main__":
    unittest.main()
