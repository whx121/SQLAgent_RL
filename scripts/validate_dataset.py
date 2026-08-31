"""Re-execute every frozen gold query and reject broken or leaked task files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(connection: sqlite3.Connection, sql: str) -> dict:
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I) or ";" in sql.rstrip().rstrip(";"):
        raise ValueError("gold_sql is not one readonly SELECT/WITH statement")
    cursor = connection.execute(sql)
    return {"columns": [column[0] for column in cursor.description], "rows": [list(row) for row in cursor.fetchall()]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--tasks-dir", type=Path, default=ARTIFACTS / "tasks", help="Directory containing frozen task JSONL files.")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads((args.artifacts / "manifests" / "northwind_manifest.json").read_text(encoding="utf-8"))
    database = args.artifacts / manifest["database_file"]
    if file_hash(database) != manifest["sha256"]:
        raise SystemExit("Database SHA-256 differs from manifest; rebuild tasks from the frozen database.")
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    report: list[dict] = []
    for task_file in sorted(args.tasks_dir.glob("*.jsonl")):
        for line_no, line in enumerate(task_file.read_text(encoding="utf-8").splitlines(), 1):
            task = json.loads(line)
            if task["task_id"] in seen_ids or task["question"] in seen_questions:
                raise SystemExit(f"Duplicate id/question in {task_file}:{line_no}")
            seen_ids.add(task["task_id"])
            seen_questions.add(task["question"])
            actual = execute(connection, task["gold_sql"])
            if actual != task["gold_answer"]:
                raise SystemExit(f"Gold answer mismatch in {task_file}:{line_no} ({task['task_id']})")
            report.append({"task_id": task["task_id"], "status": "passed", "row_count": len(actual["rows"])})
    connection.close()
    report_path = args.report or args.tasks_dir / "validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"passed": len(report), "tasks": report}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation passed: {len(report)} tasks")


if __name__ == "__main__":
    main()
