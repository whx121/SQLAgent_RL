"""Read-only SQLite tools used by every policy: Teacher, baseline, SFT and RL."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any


class NorthwindTools:
    def __init__(self, database: Path, schema_path: Path, max_rows: int = 50) -> None:
        self.database = database
        self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.max_rows = max_rows

    def describe_schema(self, table: str | None = None) -> dict[str, Any]:
        if table is not None:
            if table not in self.schema:
                return {"ok": False, "error": "unknown_table", "available_tables": sorted(self.schema)}
            return {"ok": True, "schema": {table: self.schema[table]}}
        return {"ok": True, "schema": self.schema}

    def execute_readonly_sql(self, sql: str) -> dict[str, Any]:
        normalized = sql.strip()
        if not re.match(r"^(SELECT|WITH)\b", normalized, flags=re.I):
            return {"ok": False, "error": "only_select_or_with_is_allowed"}
        if ";" in normalized.rstrip(";"):
            return {"ok": False, "error": "exactly_one_statement_is_allowed"}
        try:
            connection = sqlite3.connect(f"file:{self.database.as_posix()}?mode=ro", uri=True)
            connection.execute("PRAGMA query_only = ON")
            cursor = connection.execute(normalized)
            rows = [[self._json_value(value) for value in row] for row in cursor.fetchmany(self.max_rows + 1)]
            truncated = len(rows) > self.max_rows
            if truncated:
                rows = rows[:self.max_rows]
            return {"ok": True, "result": {"columns": [column[0] for column in cursor.description], "rows": rows}, "truncated": truncated}
        except sqlite3.Error as error:
            return {"ok": False, "error": "sqlite_error", "detail": str(error)}
        finally:
            if "connection" in locals():
                connection.close()

    @staticmethod
    def _json_value(value: Any) -> Any:
        """Tool observations must remain serializable even for exploratory SQL."""
        if isinstance(value, bytes):
            return {"type": "sqlite_blob", "hex": value.hex()}
        return value


class CompactSchemaNorthwindTools(NorthwindTools):
    """Experimental, non-oracle schema bootstrap for GRPO memory diagnostics.

    A first ``describe_schema({})`` returns only the global table/foreign-key
    index. The model can request any named table afterwards and receives its
    complete schema. It never consults task metadata, gold SQL, or answers.
    """

    def describe_schema(self, table: str | None = None) -> dict[str, Any]:
        if table is not None:
            return super().describe_schema(table)
        relations = []
        for source, details in sorted(self.schema.items()):
            for foreign_key in details.get("foreign_keys", []):
                relations.append({
                    "from": f"{source}.{foreign_key['from']}",
                    "to": f"{foreign_key['to_table']}.{foreign_key['to_column']}",
                })
        return {"ok": True, "schema_index": {"tables": sorted(self.schema), "foreign_keys": relations}, "detail_hint": "Call describe_schema with table=<name> to read that table's columns."}
