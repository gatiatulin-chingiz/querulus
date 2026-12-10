"""Применение инструмента: сумма заявленных затрат + «Выплата по модели»."""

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

EXTRA = "ДополнительныеВыплатыЗаявлено_Иные затраты"


class InstrumentAppliedTests(unittest.TestCase):
    def test_amount_gates_instrument(self):
        frame = pd.DataFrame(
            {
                "_payout_by_model": [False, True, False, True, False],
                "ЕМР+20": [1, 0, 0, 1, 0],
                "ПереплатаЕМР+(безКВ)": [0.0] * 5,
                "Выплата из лимитов директоров филиалов": [0] * 5,
                "СогласованнаяСуммаКВ": [0.0] * 5,
                EXTRA: [0.0, 250.0, 100.0, float("nan"), 0.0],
            }
        )
        out, warnings = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [
                INSTRUMENT_NONE,
                INSTRUMENT_MODEL,
                INSTRUMENT_RULES,
                INSTRUMENT_NONE,
                INSTRUMENT_NONE,
            ],
        )
        self.assertEqual(warnings, [])

    def test_result_alone_is_not_a_model_payout(self):
        frame = pd.DataFrame(
            {"_payout_by_model": [False], "ЕМР+20": [0], EXTRA: [500.0]}
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(out["_instrument_class"].tolist(), [INSTRUMENT_RULES])

    def test_model_plus_rules(self):
        frame = pd.DataFrame(
            {"_payout_by_model": [True], "ЕМР+20": [1], EXTRA: [500.0]}
        )
        out, _ = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(), [INSTRUMENT_MODEL_RULES]
        )

    def test_missing_column_falls_back_to_flags(self):
        frame = pd.DataFrame(
            {"_payout_by_model": [True, False], "ЕМР+20": [0, 1]}
        )
        out, warnings = _attach_agreement_instruments(frame)
        self.assertEqual(
            out["_instrument_class"].tolist(),
            [INSTRUMENT_MODEL, INSTRUMENT_RULES],
        )
        self.assertTrue(
            any(EXTRA in message for message in warnings), warnings
        )


if __name__ == "__main__":
    unittest.main()
