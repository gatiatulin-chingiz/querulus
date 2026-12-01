"""Контракт label-карт и prod-фильтров datadrift на закодированных плоскостях.

Покрывает оставшиеся проблемы аудита 2026-12-01:
  * lower/title-ключи ``replace`` ломали prepare (все → default);
  * FILIAL/GIBDD в ``woe_cat`` не декодировались → фильтры молча пропускались;
  * коды из JSON ("1") не находились в inverse-карте.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONITORING_ROOT = PROJECT_ROOT / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))
if "pyodbc" not in sys.modules:
    sys.modules["pyodbc"] = types.ModuleType("pyodbc")

from outboxml.core.pydantic_models import (  # noqa: E402
    FeatureModelConfig,
    ModelConfig,
)

from pipeline.datadrift import (  # noqa: E402
    _GIBDD_COL,
    _FILIAL_COL,
    _normalize_categorical_replace_keys,
    _prepare_with_config,
    apply_prod_filter,
    build_category_label_maps,
    decode_category_columns,
)


def _model(features: list[FeatureModelConfig]) -> ModelConfig:
    return ModelConfig(name="test_model", features=features)


def _feature(
    name: str,
    *,
    replace: dict | None = None,
    mapping: dict | None = None,
    encoding: str | None = None,
) -> FeatureModelConfig:
    return FeatureModelConfig(
        name=name,
        default=0,
        replace=replace or {},
        mapping=mapping,
        encoding=encoding,
    )


class ReplaceKeyCaseTests(unittest.TestCase):
    def test_lowercase_keys_normalized_without_mutating_original(self):
        cfg = _model([_feature("FILIAL", replace={"Курский": 3})])
        norm = _normalize_categorical_replace_keys(cfg)
        self.assertEqual(norm.features[0].replace, {"КУРСКИЙ": 3})
        self.assertEqual(cfg.features[0].replace, {"Курский": 3})

    def test_uppercase_keys_untouched_and_idempotent(self):
        cfg = _model([_feature("FILIAL", replace={"КУРСКИЙ": 3, "_TYPE_": "_CAT_"})])
        norm = _normalize_categorical_replace_keys(cfg)
        self.assertIs(norm, cfg)

    def test_prepare_matches_lowercase_pickle_keys(self):
        cfg = _model([_feature("FILIAL", replace={"курский": 1})])
        data = pd.DataFrame({"FILIAL": ["Курский", "Гагаринский", None]})
        out = _prepare_with_config(data, cfg, stem="t", stage="unit")
        self.assertEqual(out["FILIAL"].tolist(), [1, 0, 0])


class WoeChainDecodeTests(unittest.TestCase):
    def test_woe_cat_values_decode_to_labels(self):
        gibdd = _feature(
            _GIBDD_COL,
            replace={"ДА": 1, "НЕТ": 0},
            mapping={1: -0.25, 0: 0.75},
            encoding="WoE_cat_to_num",
        )
        maps = build_category_label_maps(_model([gibdd]), _model([]))
        decoded = decode_category_columns(
            pd.DataFrame({_GIBDD_COL: [-0.25, 0.75]}), maps
        )
        self.assertEqual(decoded[_GIBDD_COL].tolist(), ["ДА", "НЕТ"])

    def test_mapping_string_keys_from_json(self):
        gibdd = _feature(
            _GIBDD_COL,
            replace={"ДА": 1, "НЕТ": 0},
            mapping={"1": -0.25, "0": 0.75},
            encoding="WoE_cat_to_num",
        )
        maps = build_category_label_maps(_model([gibdd]), _model([]))
        decoded = decode_category_columns(
            pd.DataFrame({_GIBDD_COL: [-0.25, 0.75]}), maps
        )
        self.assertEqual(decoded[_GIBDD_COL].tolist(), ["ДА", "НЕТ"])

    def test_code_plane_still_decodes(self):
        filial = _feature(
            _FILIAL_COL,
            replace={"КУРСКИЙ": 5, "ОМСКИЙ": 6},
            mapping={5: -0.1, 6: 0.2},
            encoding="WoE_cat_to_num",
        )
        maps = build_category_label_maps(_model([filial]), _model([]))
        decoded = decode_category_columns(
            pd.DataFrame({_FILIAL_COL: [5.0, "6", -0.1]}), maps
        )
        self.assertEqual(
            decoded[_FILIAL_COL].tolist(), ["КУРСКИЙ", "ОМСКИЙ", "КУРСКИЙ"]
        )

    def test_numeric_strings_in_plain_replace(self):
        filial = _feature(_FILIAL_COL, replace={"КУРСКИЙ": 5})
        maps = build_category_label_maps(_model([filial]), _model([]))
        decoded = decode_category_columns(
            pd.DataFrame({_FILIAL_COL: ["5"]}), maps
        )
        self.assertEqual(decoded[_FILIAL_COL].tolist(), ["КУРСКИЙ"])

    def test_float32_plane_values_decode_to_labels(self):
        filial = _feature(
            _FILIAL_COL,
            replace={"КУРСКИЙ": 1, "ОМСКИЙ": 2},
            mapping={1: -0.4, 2: 0.3},
            encoding="WoE_cat_to_num",
        )
        maps = build_category_label_maps(_model([filial]), _model([]))
        # prepare отдаёт float32: -0.4 → -0.4000000059604645
        decoded = decode_category_columns(
            pd.DataFrame(
                {_FILIAL_COL: pd.Series([-0.4, 0.3], dtype="float32")}
            ),
            maps,
        )
        self.assertEqual(decoded[_FILIAL_COL].tolist(), ["КУРСКИЙ", "ОМСКИЙ"])


class ProdFilterEncodedTests(unittest.TestCase):
    def _maps(self):
        gibdd = _feature(
            _GIBDD_COL,
            replace={"ДА": 1, "НЕТ": 0},
            mapping={1: -0.25, 0: 0.75},
            encoding="WoE_cat_to_num",
        )
        filial = _feature(
            _FILIAL_COL,
            replace={"КУРСКИЙ": 5, "ГАГАРИНСКИЙ": 6},
            mapping={5: -0.1, 6: 0.2},
            encoding="WoE_cat_to_num",
        )
        return build_category_label_maps(_model([gibdd, filial]), _model([]))

    def test_gibdd_excluded_on_woe_plane(self):
        prod = pd.DataFrame(
            {
                _GIBDD_COL: [-0.25, 0.75, 0.75],
                _FILIAL_COL: [-0.1, -0.1, 0.2],
            }
        )
        out = apply_prod_filter(prod, stem="t", track="model", label_maps=self._maps())
        self.assertEqual(len(out), 1)
        self.assertEqual(out[_FILIAL_COL].tolist(), [-0.1])
        self.assertNotIn(-0.25, out[_GIBDD_COL].tolist())

    def test_filial_whitelist_on_woe_plane(self):
        prod = pd.DataFrame(
            {
                _GIBDD_COL: [0.75, 0.75],
                _FILIAL_COL: [-0.1, 0.2],
            }
        )
        out = apply_prod_filter(prod, stem="t", track="model", label_maps=self._maps())
        self.assertEqual(out[_FILIAL_COL].tolist(), [-0.1])

    def test_labels_plane_unchanged(self):
        prod = pd.DataFrame(
            {
                _GIBDD_COL: ["Нет", "Да"],
                _FILIAL_COL: ["Курский", "Омский"],
            }
        )
        out = apply_prod_filter(prod, stem="t", track="input")
        self.assertEqual(out[_GIBDD_COL].tolist(), ["Нет"])


if __name__ == "__main__":
    unittest.main()
