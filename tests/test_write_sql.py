from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

MONITORING_ROOT = Path(__file__).resolve().parents[1] / "monitoring"
if str(MONITORING_ROOT) not in sys.path:
    sys.path.insert(0, str(MONITORING_ROOT))

from pipeline import write_sql  # noqa: E402


class GuardedWriteTests(unittest.TestCase):
    def _write(self, new, existing, guards):
        engine = mock.Mock()
        with (
            mock.patch.object(write_sql, "ensure_monitoring_tables"),
            mock.patch.object(
                write_sql,
                "_require_existing_table",
                return_value=list(new.columns),
            ),
            mock.patch.object(pd, "read_sql", return_value=existing),
            mock.patch.object(pd.DataFrame, "to_sql", autospec=True) as insert,
        ):
            count = write_sql.write_append_guarded(
                new,
                engine=engine,
                schema="agrafana",
                table="metrics",
                guard_cols=guards,
            )
        return count, insert

    def test_guard_does_not_collide_on_delimiter(self):
        new = pd.DataFrame({"a": ["x|y"], "b": ["z"], "value": [1.0]})
        existing = pd.DataFrame({"a": ["x"], "b": ["y|z"]})
        count, insert = self._write(new, existing, ["a", "b"])
        self.assertEqual(count, 1)
        pd.testing.assert_frame_equal(insert.call_args.args[0], new)

    def test_existing_group_skipped_but_new_features_preserved(self):
        new = pd.DataFrame(
            {
                "date": [date(2026, 12, 1)] * 3,
                "model_name": ["old", "new", "new"],
                "track": ["input"] * 3,
                "col": ["a", "a", "b"],
            }
        )
        guards = ["date", "model_name", "track"]
        existing = new.loc[[0], guards]
        count, insert = self._write(new, existing, guards)
        self.assertEqual(count, 2)
        pd.testing.assert_frame_equal(
            insert.call_args.args[0], new.loc[[1, 2]]
        )

    def test_rerun_does_not_insert_existing_keys(self):
        new = pd.DataFrame({"key": ["a", "b"], "value": [1.0, 2.0]})
        count, insert = self._write(new, new[["key"]], ["key"])
        self.assertEqual(count, 0)
        insert.assert_not_called()

    def test_empty_frame_does_not_insert(self):
        new = pd.DataFrame(columns=["key", "value"])
        count, insert = self._write(new, new[["key"]], ["key"])
        self.assertEqual(count, 0)
        insert.assert_not_called()

    def test_missing_guard_fails(self):
        new = pd.DataFrame({"value": [1.0]})
        with self.assertRaisesRegex(ValueError, "guard column"):
            self._write(new, pd.DataFrame(), ["key"])

    def test_no_overlapping_columns_fails(self):
        with self.assertRaisesRegex(ValueError, "No overlapping"):
            write_sql._align_to_table(
                pd.DataFrame({"extra": [1]}), ["key"], schema="s", table="t"
            )

    def test_string_columns_use_unicode_type(self):
        frame = pd.DataFrame({"label": ["Соглашение"], "value": [1.0]})
        self.assertEqual(set(write_sql._mssql_dtypes(frame)), {"label"})

    def test_guard_select_filters_by_date_range(self):
        new = pd.DataFrame(
            {
                "week_start": [
                    date(2026, 5, 10),
                    date(2026, 5, 17),
                ],
                "stem": ["test", "test"],
                "slot": ["main", "main"],
                "filial": ["(все)", "(все)"],
                "value": [1.0, 2.0],
            }
        )
        guards = ["week_start", "stem", "slot", "filial"]
        existing = pd.DataFrame(columns=guards)
        engine = mock.Mock()
        with (
            mock.patch.object(write_sql, "ensure_monitoring_tables"),
            mock.patch.object(
                write_sql,
                "_require_existing_table",
                return_value=list(new.columns),
            ),
            mock.patch.object(pd, "read_sql", return_value=existing) as read,
            mock.patch.object(pd.DataFrame, "to_sql", autospec=True),
        ):
            count = write_sql.write_append_guarded(
                new,
                engine=engine,
                schema="agrafana",
                table="metrics",
                guard_cols=guards,
            )
        self.assertEqual(count, 2)
        sql_text = str(read.call_args.args[0])
        self.assertIn("WHERE [week_start] >= :min_date", sql_text)
        self.assertIn("AND [week_start] <= :max_date", sql_text)
        self.assertEqual(
            read.call_args.kwargs["params"],
            {
                "min_date": date(2026, 5, 10),
                "max_date": date(2026, 5, 17),
            },
        )

    def test_ddl_includes_guarded_indexes(self):
        statements = write_sql._ddl_statements("agrafana")
        joined = "\n".join(statements)
        self.assertEqual(len(statements), 7)
        self.assertEqual(joined.count("CREATE TABLE"), 3)
        self.assertEqual(joined.count("CREATE INDEX"), 4)
        for name in (
            "IX_Querulus_errors_run_date",
            "IX_Querulus_DataDrift_date_model_track",
            "IX_Querulus_FinEffect_week_stem_slot",
            "IX_Querulus_FinEffect_slot_filial_week",
        ):
            self.assertIn(f"CREATE INDEX [{name}]", joined)
            self.assertIn(f"WHERE name = N'{name}'", joined)
        self.assertNotIn("DROP ", joined)
        self.assertNotIn("ALTER ", joined)


class ReplaceWeeksTests(unittest.TestCase):
    def test_deletes_only_present_weeks_then_inserts(self):
        new = pd.DataFrame(
            {
                "week_start": [
                    date(2026, 5, 10),
                    date(2026, 5, 17),
                    date(2026, 5, 10),
                ],
                "stem": ["prod", "prod", "prod"],
                "slot": ["main", "main", "main"],
                "filial": ["(все)", "(все)", "Владимирский"],
                "value": [1.0, 2.0, 3.0],
            }
        )
        engine = mock.MagicMock()
        conn = mock.Mock()
        engine.begin.return_value.__enter__.return_value = conn
        engine.begin.return_value.__exit__.return_value = False
        with (
            mock.patch.object(write_sql, "ensure_monitoring_tables"),
            mock.patch.object(
                write_sql,
                "_require_existing_table",
                return_value=list(new.columns),
            ),
            mock.patch.object(pd.DataFrame, "to_sql", autospec=True) as insert,
        ):
            count = write_sql.write_replace_weeks(
                new,
                engine=engine,
                schema="agrafana",
                table="metrics",
                key_cols=["stem", "slot"],
                week_col="week_start",
            )
        self.assertEqual(count, len(new))
        # DELETE по каждой уникальной (stem, slot, week_start)-паре.
        self.assertEqual(conn.execute.call_count, 2)
        sql_text = str(conn.execute.call_args_list[0].args[0])
        self.assertIn("DELETE FROM", sql_text)
        self.assertIn("[week_start] = :week_start", sql_text)
        params = conn.execute.call_args_list[0].args[1]
        self.assertEqual(set(params), {"stem", "slot", "week_start"})
        pd.testing.assert_frame_equal(insert.call_args.args[0], new)

    def test_empty_frame_does_not_touch_table(self):
        engine = mock.Mock()
        with (
            mock.patch.object(write_sql, "ensure_monitoring_tables"),
            mock.patch.object(
                write_sql, "_require_existing_table", return_value=[]
            ),
        ):
            count = write_sql.write_replace_weeks(
                pd.DataFrame(columns=["week_start", "stem"]),
                engine=engine,
                schema="agrafana",
                table="metrics",
                key_cols=["stem"],
                week_col="week_start",
            )
        self.assertEqual(count, 0)
        engine.begin.assert_not_called()


if __name__ == "__main__":
    unittest.main()
