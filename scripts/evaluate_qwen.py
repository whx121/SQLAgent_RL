"""Evaluate a Qwen checkpoint exclusively on one frozen V2 task file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from queryforge_v2.environment import load_task_file
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.qwen_policy import QwenPolicy
from queryforge_v2.reporting import summarize_traces
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--task-file", type=Path, required=True, help="Pass exactly IID or OOD JSONL; never a train file.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="full", help="compact-index is an experimental non-oracle schema bootstrap mode.")
    args = parser.parse_args()
    if args.task_file.name not in {"northwind_iid_test.jsonl", "northwind_compositional_ood.jsonl"}:
        raise ValueError("evaluation accepts only the frozen IID or compositional OOD file")
    if args.adapter_path:
        manifest_path = Path(args.adapter_path).parent / "run_manifest.json"
        if manifest_path.is_file():
            adapter_mode = json.loads(manifest_path.read_text(encoding="utf-8")).get("schema_mode", "full")
            if adapter_mode != args.schema_mode:
                raise ValueError(f"adapter schema mode {adapter_mode!r} cannot be evaluated with {args.schema_mode!r}")
    tasks = load_task_file(args.task_file)
    if any(task.split == "train" for task in tasks):
        raise ValueError("train tasks are forbidden in this evaluation runner")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy = QwenPolicy(args.model_path, adapter_path=args.adapter_path, temperature=args.temperature, max_new_tokens=args.max_new_tokens)
    tools_class = CompactSchemaNorthwindTools if args.schema_mode == "compact-index" else NorthwindTools
    harness = QueryForgeHarness(tools_class(ROOT / "artifacts/database/northwind.sqlite", ROOT / "artifacts/schema/northwind_schema.json"), args.max_steps)
    traces = []
    trace_path = args.output_dir / "traces.jsonl"
    with trace_path.open("w", encoding="utf-8") as destination:
        for index, task in enumerate(tasks, start=1):
            trace = harness.run(task, policy).to_dict()
            traces.append(trace)
            destination.write(json.dumps(trace, ensure_ascii=False) + "\n")
            destination.flush()
            print(json.dumps({"event": "episode_complete", "episode": index, "total": len(tasks), "task_id": task.task_id, "status": trace["status"], "final_correct": trace["final_correct"]}, ensure_ascii=False), flush=True)
    summary = summarize_traces(traces)
    summary.update({"model_path": args.model_path, "adapter_path": args.adapter_path, "task_file": str(args.task_file), "temperature": args.temperature, "schema_mode": args.schema_mode})
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
