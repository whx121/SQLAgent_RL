"""Empirically select small GRPO frontier pool from the frozen V4 train split.

The selection rule is deliberately behavioural, rather than based on gold SQL:
base Qwen must fail greedily, while the SFT policy must produce both successful
and unsuccessful sampled rollouts.  This gives each eight-sample GRPO group a
real chance of non-zero relative advantage without changing the 140-task split.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from queryforge_v2.environment import load_task_file
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.qwen_policy import load_qwen
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools
from train_qwen_grpo import RolloutPolicy, reward


def run_task(harness, task, model, processor, tokenizer, *, temperature: float, group_size: int, max_new_tokens: int):
    traces = []
    for _ in range(group_size):
        # This is a behavioural probe, not an update: avoid materialising the
        # large vocabulary logits used only for old-policy GRPO log-probs.
        policy = RolloutPolicy(model, processor, tokenizer, temperature=temperature, max_new_tokens=max_new_tokens, capture_logprobs=False)
        traces.append(harness.run(task, policy).to_dict())
    return traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-adapter", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=ROOT / "artifacts/task_sets/northwind_structured_v4_clear_language/northwind_train.jsonl")
    parser.add_argument("--target-count", type=int, default=16)
    parser.add_argument("--max-candidates", type=int, default=48)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="compact-index")
    parser.add_argument("--base-only", action="store_true", help="Write every base-greedy failure as the GRPO candidate pool; do not run SFT sampling.")
    args = parser.parse_args()
    if not 12 <= args.target_count <= 20:
        raise ValueError("target-count must be 12--20")
    if args.group_size != 8:
        raise ValueError("frontier probe is fixed at group-size=8")
    tasks = load_task_file(args.train_file)
    if len(tasks) != 140 or any(task.split != "train" for task in tasks):
        raise ValueError("selection accepts only the frozen 140-task V4 train split")
    # Prefer medium/hard, varied query shapes; this merely orders probe work and
    # never admits a task without the behavioural criteria below.
    rng = random.Random(args.seed)
    ordered = sorted(tasks, key=lambda task: (task.metadata.get("difficulty") == "easy", task.metadata.get("query_shape", ""), rng.random()))[:args.max_candidates]
    tools_class = CompactSchemaNorthwindTools if args.schema_mode == "compact-index" else NorthwindTools
    harness = QueryForgeHarness(tools_class(ROOT / "artifacts/database/northwind.sqlite", ROOT / "artifacts/schema/northwind_schema.json"))

    base, processor, tokenizer = load_qwen(args.model_path, load_in_4bit=True)
    base.eval()
    base_results, base_audit = {}, []
    for index, task in enumerate(ordered, 1):
        trace = run_task(harness, task, base, processor, tokenizer, temperature=0.0, group_size=1, max_new_tokens=args.max_new_tokens)[0]
        base_results[task.task_id] = bool(trace["final_correct"])
        base_audit.append({"task_id": task.task_id, "base_greedy_success": base_results[task.task_id], "query_shape": task.metadata.get("query_shape"), "difficulty": task.metadata.get("difficulty")})
        print(json.dumps({"phase": "base", "candidate": index, "task_id": task.task_id, "success": base_results[task.task_id]}, ensure_ascii=False), flush=True)
    if args.base_only:
        failed = [task.task_id for task in ordered if not base_results[task.task_id]]
        result = {"selection": "base_greedy_failures_only", "train_file": str(args.train_file), "seed": args.seed, "schema_mode": args.schema_mode, "task_ids": failed, "audit": base_audit}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"base_failures": len(failed), "output": str(args.output)}, ensure_ascii=False))
        return
    # Reuse the exact loaded base rather than loading a second 4B quantized
    # model.  Besides avoiding an artificial host-memory spike, this makes the
    # contrast solely the SFT adapter as intended.
    from peft import PeftModel
    sft = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=False)
    sft.eval()
    selected, audits = [], []
    for index, task in enumerate(ordered, 1):
        if base_results[task.task_id]:
            continue
        traces = run_task(harness, task, sft, processor, tokenizer, temperature=args.temperature, group_size=args.group_size, max_new_tokens=args.max_new_tokens)
        successes = sum(trace["final_correct"] for trace in traces)
        rewards = [reward(trace).total for trace in traces]
        valid_sql = sum(any(step["action"] and step["action"]["tool"] == "execute_readonly_sql" and step["observation"].get("ok") for step in trace["steps"]) for trace in traces)
        json_valid = sum(all(step["action"] is not None for step in trace["steps"]) for trace in traces)
        accepted = 0 < successes < args.group_size and max(rewards) > min(rewards)
        row = {"task_id": task.task_id, "query_shape": task.metadata.get("query_shape"), "difficulty": task.metadata.get("difficulty"), "base_greedy_success": False, "sft_sample_successes": successes, "sft_sample_success_rate": successes / args.group_size, "reward_min": min(rewards), "reward_max": max(rewards), "valid_sql_rate": valid_sql / args.group_size, "json_valid_rate": json_valid / args.group_size, "accepted": accepted}
        audits.append(row)
        print(json.dumps({"phase": "sft", "candidate": index, **row}, ensure_ascii=False), flush=True)
        if accepted:
            selected.append(task.task_id)
            if len(selected) == args.target_count:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"selection": "base_greedy_failure_and_sft_group_success_failure_mixture", "train_file": str(args.train_file), "seed": args.seed, "group_size": args.group_size, "temperature": args.temperature, "schema_mode": args.schema_mode, "task_ids": selected, "audit": audits}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(selected) < 12:
        raise RuntimeError(f"only found {len(selected)} frontier tasks; do not start GRPO")
    print(json.dumps({"selected": len(selected), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
