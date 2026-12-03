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


if __name__ == "__main__":
    unittest.main()
