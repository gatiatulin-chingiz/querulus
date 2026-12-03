"""Hadoop extraction contracts without a JVM or external services."""

from __future__ import annotations

import importlib.util
import inspect
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pandas as pd

EXTRACTOR_PATH = (
    Path(__file__).resolve().parents[1]
    / "monitoring"
    / "pipeline"
    / "hadoop_extractor.py"
)


class HadoopExtractorTests(unittest.TestCase):
    def setUp(self):
        self.spark = MagicMock(name="spark")
        self.builder = MagicMock(name="builder")
        self.builder.appName.return_value = self.builder
        self.builder.enableHiveSupport.return_value = self.builder
        self.builder.config.return_value = self.builder
        self.builder.getOrCreate.return_value = self.spark

        # Stub imports before loading the module, even if pyspark is installed.
        pyspark = ModuleType("pyspark")
        pyspark_sql = ModuleType("pyspark.sql")
        pyspark.sql = pyspark_sql
        pyspark_sql.SparkSession = SimpleNamespace(builder=self.builder)
        spec = importlib.util.spec_from_file_location(
            "_test_hadoop_extractor", EXTRACTOR_PATH
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules, {"pyspark": pyspark, "pyspark.sql": pyspark_sql}
        ):
            spec.loader.exec_module(module)
        self.extractor_class = module.HadoopExtractor

        self.result = pd.DataFrame({"a": [1], "b": [2], "extra": [3]})
        self.df = MagicMock(name="dataframe")
        self.df.schema = [
            SimpleNamespace(name=name) for name in self.result.columns
        ]
        self.df.toPandas.return_value = self.result
        self.spark.table.return_value = self.df
        self.spark.sql.return_value = self.df

        env = patch.dict(
            "os.environ", {"JAVA_HOME": "/mock/java", "PATH": "/mock/bin"}
        )
        env.start()
        self.addCleanup(env.stop)

    def test_requires_source_or_sql_query(self):
        with self.assertRaisesRegex(ValueError, "sql_query.*source"):
            self.extractor_class()
        self.builder.getOrCreate.assert_not_called()

    def test_removes_unused_legacy_api(self):
        extractor = self.extractor_class(source="db.reference")
        self.assertNotIn(
            "to_df", inspect.signature(self.extractor_class).parameters
        )
        self.assertFalse(hasattr(extractor, "to_df"))
        self.assertFalse(hasattr(extractor, "spark_to_pandas"))
        self.assertFalse(hasattr(extractor, "spark_to_pandas_parquet"))

    def test_table_returns_dataframe_and_stops(self):
        extractor = self.extractor_class(source="db.reference")

        result = extractor.extract_dataset()

        self.assertIs(result, self.result)
        self.spark.table.assert_called_once_with("db.reference")
        self.spark.sql.assert_not_called()
        self.df.select.assert_not_called()
        self.df.toPandas.assert_called_once_with()
        self.spark.stop.assert_called_once_with()

    def test_sql_takes_precedence_over_table(self):
        query = "SELECT a, b FROM db.reference"
        extractor = self.extractor_class(source="db.ignored", sql_query=query)

        result = extractor.extract_dataset()

        self.assertIs(result, self.result)
        self.spark.sql.assert_called_once_with(query)
        self.spark.table.assert_not_called()
        self.spark.stop.assert_called_once_with()

    def test_projection_keeps_requested_order_and_duplicates(self):
        columns = ["b", "a", "b"]
        projected_result = self.result.loc[:, columns]
        projected = self.df.select.return_value
        projected.toPandas.return_value = projected_result
        extractor = self.extractor_class(
            source="db.reference", columns=columns
        )

        result = extractor.extract_dataset()

        self.df.select.assert_called_once_with(*columns)
        self.df.toPandas.assert_not_called()
        projected.toPandas.assert_called_once_with()
        self.assertIs(result, projected_result)
        self.assertEqual(list(result.columns), columns)
        self.spark.stop.assert_called_once_with()

    def test_empty_columns_preserve_full_dataframe(self):
        extractor = self.extractor_class(source="db.reference", columns=[])

        self.assertIs(extractor.extract_dataset(), self.result)

        self.df.select.assert_not_called()
        self.spark.stop.assert_called_once_with()

    def test_missing_columns_raise_without_partial_or_full_fallback(self):
        for columns in (["a", "missing"], ["missing", "also_missing"]):
            with self.subTest(columns=columns):
                self.spark.stop.reset_mock()
                extractor = self.extractor_class(
                    source="db.reference", columns=columns
                )

                with self.assertRaises(ValueError) as caught:
                    extractor.extract_dataset()

                for name in columns:
                    if name not in self.result.columns:
                        self.assertIn(name, str(caught.exception))
                self.df.select.assert_not_called()
                self.df.toPandas.assert_not_called()
                self.spark.stop.assert_called_once_with()

    def test_table_failure_stops_session(self):
        error = RuntimeError("table failed")
        self.spark.table.side_effect = error
        extractor = self.extractor_class(source="db.reference")

        with self.assertRaises(RuntimeError) as caught:
            extractor.extract_dataset()

        self.assertIs(caught.exception, error)
        self.df.toPandas.assert_not_called()
        self.spark.stop.assert_called_once_with()

    def test_sql_failure_stops_session(self):
        error = RuntimeError("query failed")
        self.spark.sql.side_effect = error
        extractor = self.extractor_class(sql_query="SELECT * FROM missing")

        with self.assertRaises(RuntimeError) as caught:
            extractor.extract_dataset()

        self.assertIs(caught.exception, error)
        self.spark.table.assert_not_called()
        self.spark.stop.assert_called_once_with()

    def test_projection_failure_stops_session(self):
        error = RuntimeError("select failed")
        self.df.select.side_effect = error
        extractor = self.extractor_class(source="db.reference", columns=["a"])

        with self.assertRaises(RuntimeError) as caught:
            extractor.extract_dataset()

        self.assertIs(caught.exception, error)
        self.df.toPandas.assert_not_called()
        self.spark.stop.assert_called_once_with()

    def test_conversion_failure_stops_session(self):
        error = RuntimeError("conversion failed")
        self.df.toPandas.side_effect = error
        extractor = self.extractor_class(source="db.reference")

        with self.assertRaises(RuntimeError) as caught:
            extractor.extract_dataset()

        self.assertIs(caught.exception, error)
        self.spark.stop.assert_called_once_with()

    def test_spark_config_keys_and_resource_values(self):
        extractor = self.extractor_class(
            source="db.reference",
            app_name="custom-monitoring",
            metastore_jars="path:/mock/hive/lib/*",
            metastore_version="4.0.1",
        )

        extractor.extract_dataset()

        self.builder.appName.assert_called_once_with("custom-monitoring")
        self.builder.enableHiveSupport.assert_called_once_with()
        self.builder.getOrCreate.assert_called_once_with()
        self.assertEqual(
            self.builder.config.call_args_list,
            [
                call("spark.executor.memory", "8g"),
                call("spark.executor.cores", 1),
                call("spark.driver.cores", "1"),
                call("spark.driver.memory", "8g"),
                call("spark.executor.instances", "4"),
                call("spark.dynamicAllocation.enabled", "false"),
                call("spark.hadoop.hive.exec.dynamic.partition", "true"),
                call(
                    "spark.hadoop.hive.exec.dynamic.partition.mode",
                    "nonstrict",
                ),
                call("spark.sql.parquet.int96RebaseModeInWrite", "CORRECTED"),
                call("spark.sql.ansi.enabled", "false"),
                call("spark.sql.legacy.allowNonEmptyLocationInCTAS", "true"),
                call("spark.sql.hive.metastore.jars", "path:/mock/hive/lib/*"),
                call("spark.sql.hive.metastore.version", "4.0.1"),
            ],
        )
        self.spark.stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
