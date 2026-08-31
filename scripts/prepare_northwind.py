"""Freeze a local Northwind SQLite database and export its auditable metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_schema(database: Path) -> tuple[dict, dict[str, int]]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    tables = [row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )]
    schema: dict[str, dict] = {}
    counts: dict[str, int] = {}
    for table in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        schema[table] = {
            "columns": [
                {"name": row[1], "type": row[2], "not_null": bool(row[3]), "primary_key": bool(row[5])}
                for row in connection.execute(f"PRAGMA table_info({quoted})")
            ],
            "foreign_keys": [
                {"from": row[3], "to_table": row[2], "to_column": row[4]}
                for row in connection.execute(f"PRAGMA foreign_key_list({quoted})")
            ],
        }
        counts[table] = connection.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
    connection.close()
    return schema, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path, help="Downloaded, unmodified Northwind .sqlite/.db file")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if not args.source.is_file():
        raise SystemExit(f"Database not found: {args.source}")

    target = args.output / "database" / "northwind.sqlite"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.source, target)
    schema, row_counts = export_schema(target)
    if not {"Customers", "Orders", "Products", "Order Details"}.issubset(schema):
        raise SystemExit("This is not the expected Northwind schema: missing required core tables.")

    (args.output / "schema").mkdir(parents=True, exist_ok=True)
    (args.output / "manifests").mkdir(parents=True, exist_ok=True)
    (args.output / "schema" / "northwind_schema.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "db_id": "northwind_sqlite_v1",
        "source_url": args.source_url,
        "license": args.license,
        "database_file": "database/northwind.sqlite",
        "sha256": sha256(target),
        "frozen_at": date.today().isoformat(),
        "read_only": True,
        "table_row_counts": row_counts,
    }
    (args.output / "manifests" / "northwind_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Frozen {target} ({manifest['sha256'][:12]}...), {len(schema)} tables")


if __name__ == "__main__":
    main()
