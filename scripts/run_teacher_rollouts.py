"""Run DeepSeek as a teacher inside the exact QueryForge harness used by later Qwen experiments."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The project directory is itself the queryforge_v2 package.
sys.path.insert(0, str(ROOT.parent))

from queryforge_v2.deepseek_policy import DeepSeekPolicy
from queryforge_v2.environment import load_tasks
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.reporting import summarize_traces
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "iid_test", "compositional_ood"])
    parser.add_argument("--limit", type=int, default=140)
    parser.add_argument("--seed", type=int, default=20260828)
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--tasks-dir", type=Path, default=ROOT / "artifacts" / "task_sets" / "northwind_structured_v4_clear_language")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "traces" / "deepseek_teacher.jsonl")
    parser.add_argument("--report", type=Path, default=None, help="Defaults to artifacts/reports/teacher_<split>_summary.json")
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="full", help="Protocol variant recorded in every trace; compact-index is isolated from the full experiment.")
    args = parser.parse_args()
    tasks = load_tasks(args.tasks_dir, args.split)
    random.Random(args.seed).shuffle(tasks)
    policy = DeepSeekPolicy(args.model, args.base_url, args.temperature)
    tools_class = CompactSchemaNorthwindTools if args.schema_mode == "compact-index" else NorthwindTools
    tools = tools_class(args.artifacts / "database" / "northwind.sqlite", args.artifacts / "schema" / "northwind_schema.json")
    harness = QueryForgeHarness(tools, args.max_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    traces: list[dict] = []
    with args.output.open("w", encoding="utf-8") as handle:
        for task in tasks[:args.limit]:
            trace = harness.run(task, policy).to_dict()
            trace["schema_mode"] = args.schema_mode
            traces.append(trace)
            handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
            print(f"{task.task_id}: {trace['status']} ({len(trace['steps'])} steps)")
    report_path = args.report or args.artifacts / "reports" / f"teacher_{args.split}_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"runner": "deepseek_teacher", "model": args.model, "split": args.split, "temperature": args.temperature, "max_steps": args.max_steps, "schema_mode": args.schema_mode, "trace_file": str(args.output), **summarize_traces(traces)}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
