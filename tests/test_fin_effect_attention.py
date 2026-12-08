"""Филиалы: доля «без инструментов» — оба знака gap."""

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
    INSTRUMENT_NONE,
    _instrument_attention_filials,
)


def _rows(
    filial: str,
    control: float,
    model: float,
    *,
    instrument: str = INSTRUMENT_NONE,
) -> list[dict[str, object]]:
    return [
        {
            "filial": filial,
            "segment": segment,
            "instrument": instrument,
            "n": 1,
            "n_incidents": 10,
            "share_of_incidents_pct": share,
        }
        for segment, share in (("control", control), ("model", model))
    ]


class InstrumentAttentionTests(unittest.TestCase):
    def test_keeps_positive_and_negative_gap(self):
        filial = pd.DataFrame(_rows("А", 50.0, 20.0) + _rows("Б", 10.0, 40.0))
        out = _instrument_attention_filials(filial).set_index("filial")
        self.assertEqual(out.index.tolist(), ["А", "Б"])
        self.assertAlmostEqual(out.loc["А", "gap_pp"], 30.0)
        self.assertAlmostEqual(out.loc["Б", "gap_pp"], -30.0)

    def test_ignores_other_instruments_and_missing_segment(self):
        filial = pd.DataFrame(
            _rows("А", 50.0, 20.0, instrument=INSTRUMENT_MODEL)
            + [
                {
                    "filial": "Б",
                    "segment": "control",
                    "instrument": INSTRUMENT_NONE,
                    "n": 1,
                    "n_incidents": 10,
                    "share_of_incidents_pct": 10.0,
                }
            ]
        )
        self.assertTrue(_instrument_attention_filials(filial).empty)


if __name__ == "__main__":
    unittest.main()
