"""Click-to-run DeepSeek baseline on one explicitly named, held-out validation file.

Edit only the configuration block below when deliberately starting a new run.
This script never writes teacher traces into the SFT directory.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parent))

from queryforge_v2.deepseek_policy import DeepSeekPolicy
from queryforge_v2.environment import load_task_file
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.reporting import summarize_traces
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools


# ==================== Run configuration: edit here ====================
VALIDATION_TASK_FILE = PROJECT_ROOT / "artifacts" / "task_sets" / "northwind_structured_v4_clear_language" / "northwind_iid_test.jsonl"
EXPECTED_SPLIT = "iid_test"
MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com/v1"
TEMPERATURE = 0.0
MAX_STEPS = 8
RUN_NAME = "deepseek_iid_northwind_structured_v4_clear_language_t0"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluations" / RUN_NAME
SCHEMA_MODE = "full"  # "full" or "compact-index"; keep output RUN_NAME distinct.
# =======================================================================


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if not VALIDATION_TASK_FILE.is_file():
        raise SystemExit(f"Validation task file does not exist: {VALIDATION_TASK_FILE}")
    tasks = load_task_file(VALIDATION_TASK_FILE)
    actual_splits = {task.split for task in tasks}
    if actual_splits != {EXPECTED_SPLIT}:
        raise SystemExit(f"Expected only split={EXPECTED_SPLIT!r}, got {sorted(actual_splits)!r}. Refusing to run an ambiguous evaluation.")

    artifacts = PROJECT_ROOT / "artifacts"
    if SCHEMA_MODE not in {"full", "compact-index"}:
        raise SystemExit(f"Unknown SCHEMA_MODE: {SCHEMA_MODE}")
    tools_class = CompactSchemaNorthwindTools if SCHEMA_MODE == "compact-index" else NorthwindTools
    tools = tools_class(artifacts / "database" / "northwind.sqlite", artifacts / "schema" / "northwind_schema.json")
    policy = DeepSeekPolicy(model=MODEL, base_url=BASE_URL, temperature=TEMPERATURE)
    harness = QueryForgeHarness(tools=tools, max_steps=MAX_STEPS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = OUTPUT_DIR / "traces.jsonl"
    traces: list[dict] = []

    print("=" * 72)
    print("QueryForge V2 | DeepSeek independent validation")
    print(f"Dataset : {VALIDATION_TASK_FILE}")
    print(f"Split   : {EXPECTED_SPLIT} ({len(tasks)} tasks)")
    print(f"Model   : {MODEL}; temperature={TEMPERATURE}; max_steps={MAX_STEPS}")
    print(f"Output  : {OUTPUT_DIR}")
    print("=" * 72)
    with trace_file.open("w", encoding="utf-8") as handle:
        for number, task in enumerate(tasks, 1):
            trace = harness.run(task, policy).to_dict()
            trace["schema_mode"] = SCHEMA_MODE
            traces.append(trace)
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
            print(f"[{number:02d}/{len(tasks):02d}] {task.task_id}: {trace['status']} | {len(trace['steps'])} steps")

    report = {
        "run_name": RUN_NAME,
        "runner": "deepseek_independent_validation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "base_url": BASE_URL,
        "temperature": TEMPERATURE,
        "max_steps": MAX_STEPS,
        "schema_mode": SCHEMA_MODE,
        "dataset_file": str(VALIDATION_TASK_FILE),
        "dataset_sha256": sha256(VALIDATION_TASK_FILE),
        "expected_split": EXPECTED_SPLIT,
        "trace_file": str(trace_file),
        **summarize_traces(traces),
    }
    report_file = OUTPUT_DIR / "report.json"
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFinal report")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved: {report_file}")


if __name__ == "__main__":
    main()
