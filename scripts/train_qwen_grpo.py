"""Harness-in-the-loop QLoRA GRPO for QueryForge V2 train tasks only."""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from queryforge_v2.environment import load_task_file
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.qwen_policy import load_qwen
from queryforge_v2.sft_data import sha256_file
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools


@dataclass
class Turn:
    prompt_ids: Any
    completion_ids: Any
    old_logprobs: Any
    raw: str


@dataclass
class RewardBreakdown:
    """Reward plus the part that belongs exclusively to the first action.

    ``schema_first`` is an action-format reward, not evidence that later SQL
    or final-answer tokens were good.  Keeping it separate prevents the old
    implementation from assigning its gradient to every turn in a rollout.
    """

    total: float
    first_action: float
    final: float
    valid_sql: float
    invalid: float
    extra_steps: float


def device_of(model): return next(model.parameters()).device


def token_logprobs(model, prompt, completion):
    import torch.nn.functional as F
    combined = __import__("torch").cat([prompt, completion], dim=1)
    # Computing [sequence, vocabulary] logits for the whole 3k-token tool
    # history dominates GRPO memory. We only need logits that predict the C
    # completion tokens: prompt[-1] plus completion[:-1]. Qwen3.5 supports
    # logits_to_keep, so retain precisely C+1 final positions instead.
    logits = model(
        input_ids=combined,
        attention_mask=__import__("torch").ones_like(combined),
        logits_to_keep=completion.shape[1] + 1,
        use_cache=False,
    ).logits
    predicted = logits[:, :-1]
    return -F.cross_entropy(predicted.transpose(1, 2), completion, reduction="none")


class RolloutPolicy:
    def __init__(self, model, processor, tokenizer, *, temperature: float, max_new_tokens: int, capture_logprobs: bool = True):
        self.model, self.processor, self.tokenizer = model, processor, tokenizer
        self.temperature, self.max_new_tokens, self.capture_logprobs, self.turns = temperature, max_new_tokens, capture_logprobs, []

    def next_action(self, messages):
        import torch
        encoded = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True, enable_thinking=False)
        encoded = {key: value.to(device_of(self.model)) for key, value in encoded.items()}
        length = encoded["input_ids"].shape[1]
        generation = {"max_new_tokens": self.max_new_tokens, "do_sample": self.temperature > 0, "pad_token_id": self.tokenizer.eos_token_id}
        if self.temperature > 0:
            generation.update({"temperature": self.temperature, "top_p": 0.95, "top_k": 50})
        with torch.no_grad():
            generated = self.model.generate(**encoded, **generation)
            completion = generated[:, length:]
            old = token_logprobs(self.model, encoded["input_ids"], completion) if self.capture_logprobs else torch.empty_like(completion, dtype=torch.float32)
        raw = self.tokenizer.decode(completion[0], skip_special_tokens=True).strip()
        self.turns.append(Turn(encoded["input_ids"].detach().cpu(), completion.detach().cpu(), old.detach().cpu(), raw))
        return raw


def reward(trace: dict[str, Any]) -> RewardBreakdown:
    steps = trace["steps"]
    valid_sql = any(step["action"] and step["action"]["tool"] == "execute_readonly_sql" and step["observation"].get("ok") for step in steps)
    invalid = sum(step["action"] is None or not step["observation"].get("ok", False) for step in steps)
    schema_first = bool(steps) and steps[0]["action"] is not None and steps[0]["action"]["tool"] == "describe_schema"
    first_action = 0.10 if schema_first else 0.0
    final = 1.0 if trace["final_correct"] else 0.0
    sql = 0.05 if valid_sql else 0.0
    invalid_penalty = -0.05 * invalid
    step_penalty = -0.02 * max(0, len(steps) - 3)
    return RewardBreakdown(
        total=first_action + final + sql + invalid_penalty + step_penalty,
        first_action=first_action,
        final=final,
        valid_sql=sql,
        invalid=invalid_penalty,
        extra_steps=step_penalty,
    )


def backward_rollout(model, turns, advantage, first_action_advantage, *, clip_epsilon: float, kl_beta: float, group_size: int):
    """Backprop one action at a time so no multi-turn graph stays resident."""
    import torch
    loss_values = []
    valid_turns = [turn for turn in turns if turn.completion_ids.numel()]
    if not valid_turns:
        return loss_values
    for turn_index, turn in enumerate(valid_turns):
        prompt, completion, old = turn.prompt_ids.to(device_of(model)), turn.completion_ids.to(device_of(model)), turn.old_logprobs.to(device_of(model))
        current = token_logprobs(model, prompt, completion)
        ratio = (current - old).clamp(-20, 20).exp()
        # The first turn receives the first-action shaping signal.  Remaining
        # turns only receive the trajectory advantage, so a schema-format
        # bonus cannot train later SQL/final-answer tokens by accident.
        turn_advantage = advantage + (first_action_advantage if turn_index == 0 else 0.0)
        surrogate = torch.minimum(ratio * turn_advantage, ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * turn_advantage)
        if kl_beta:
            # ``reference`` is a second, frozen copy of the *SFT adapter* on
            # the same quantized base.  It is deliberately not
            # ``disable_adapter()``, which would compare against base Qwen.
            model.set_adapter("sft_reference")
            with torch.no_grad():
                reference = token_logprobs(model, prompt, completion)
            model.set_adapter("default")
            delta = (reference - current).clamp(-20, 20)
            token_kl = delta.exp() - delta - 1
            loss = (-surrogate + kl_beta * token_kl).mean()
        else:
            loss = (-surrogate).mean()
        loss_values.append(float(loss.detach()))
        # This is algebraically the prior mean(turn losses) / group_size, but
        # frees the current turn's activations immediately after backward.
        (loss / (group_size * len(valid_turns))).backward()
        del prompt, completion, old, current, ratio, surrogate, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return loss_values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-adapter", required=True, help="SFT checkpoint-final; GRPO never starts from the base model.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-file", type=Path, default=ROOT / "artifacts/task_sets/northwind_structured_v4_clear_language/northwind_train.jsonl")
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.02, help="KL coefficient against a frozen copy of the SFT adapter.")
    parser.add_argument("--train-targets", choices=["attention", "full"], default="attention", help="attention freezes MLP LoRA to reduce GRPO activation memory.")
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="full", help="compact-index is an experimental non-oracle memory diagnostic, not a formal comparison mode.")
    parser.add_argument("--frontier-file", type=Path, default=None, help="JSON task-id list generated by select_grpo_frontier.py; selected tasks are shuffled and cycled.")
    args = parser.parse_args()
    if args.group_size < 2 or args.steps < 1 or args.temperature <= 0: raise ValueError("GRPO requires steps>=1, group-size>=2, temperature>0")
    if args.train_file.name != "northwind_train.jsonl": raise ValueError("GRPO accepts only the frozen V4 train file")
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    tasks = load_task_file(args.train_file)
    if len(tasks) != 140 or any(task.split != "train" for task in tasks): raise ValueError("unexpected/non-train task set")
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    model, processor, tokenizer = load_qwen(args.model_path, load_in_4bit=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
    if args.kl_beta:
        model.load_adapter(args.sft_adapter, adapter_name="sft_reference", is_trainable=False)
        for name, parameter in model.named_parameters():
            if ".sft_reference." in name:
                parameter.requires_grad_(False)
        model.set_adapter("default")
    model.config.use_cache = False
    if args.train_targets == "attention":
        attention_targets = (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")
        for name, parameter in model.named_parameters():
            if "lora_" in name and not any(target in name for target in attention_targets):
                parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    tools_class = CompactSchemaNorthwindTools if args.schema_mode == "compact-index" else NorthwindTools
    harness = QueryForgeHarness(tools_class(ROOT / "artifacts/database/northwind.sqlite", ROOT / "artifacts/schema/northwind_schema.json"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frontier_ids = None
    if args.frontier_file:
        payload = json.loads(args.frontier_file.read_text(encoding="utf-8"))
        frontier_ids = payload["task_ids"] if isinstance(payload, dict) else payload
        if not isinstance(frontier_ids, list) or not frontier_ids:
            raise ValueError("frontier-file must contain a non-empty task_ids list")
        task_by_id = {task.task_id: task for task in tasks}
        missing = sorted(set(frontier_ids) - set(task_by_id))
        if missing:
            raise ValueError(f"frontier tasks are not in frozen train split: {missing[:3]}")
        tasks = [task_by_id[task_id] for task_id in frontier_ids]
        random.Random(args.seed).shuffle(tasks)
    (args.output_dir / "run_manifest.json").write_text(json.dumps({"framework":"queryforge_v2_harness_grpo", "model_path":args.model_path, "sft_adapter":args.sft_adapter, "train_file":str(args.train_file), "train_sha256":sha256_file(args.train_file), "seed":args.seed, "group_size":args.group_size, "reward":"final+1; schema_first+.1 only on turn_1; valid_sql+.05; invalid_action-.05; extra_step-.02", "steps":args.steps, "kl_beta":args.kl_beta, "reference_adapter":"frozen_sft_adapter" if args.kl_beta else None, "train_targets":args.train_targets, "trainable_parameters":trainable_parameters, "schema_mode":args.schema_mode, "frontier_file":str(args.frontier_file) if args.frontier_file else None, "frontier_count":len(tasks)}, ensure_ascii=False, indent=2), encoding="utf-8")
    records = []
    with (args.output_dir / "rollout_traces.jsonl").open("w", encoding="utf-8") as output:
        for step in range(args.steps):
            task = tasks[step % len(tasks)]
            policies, traces = [], []
            for group_index in range(args.group_size):
                policy = RolloutPolicy(model, processor, tokenizer, temperature=args.temperature, max_new_tokens=args.max_new_tokens)
                trace = harness.run(task, policy).to_dict(); policies.append(policy); traces.append(trace)
                breakdown = reward(trace)
                output.write(json.dumps({"step":step + 1, "group_index":group_index, "reward":breakdown.total, "reward_components":breakdown.__dict__, "trace":trace}, ensure_ascii=False) + "\n")
            output.flush()
            breakdowns = [reward(trace) for trace in traces]
            values = torch.tensor([item.total for item in breakdowns], device=device_of(model)); std = values.std(unbiased=False)
            trajectory_values = torch.tensor([item.total - item.first_action for item in breakdowns], device=device_of(model)); trajectory_std = trajectory_values.std(unbiased=False)
            first_values = torch.tensor([item.first_action for item in breakdowns], device=device_of(model)); first_std = first_values.std(unbiased=False)
            valid_sql_rate = sum(item.valid_sql > 0 for item in breakdowns) / args.group_size
            json_valid_rate = sum(all(step["action"] is not None for step in trace["steps"]) for trace in traces) / args.group_size
            success_rate = sum(trace["final_correct"] for trace in traces) / args.group_size
            record = {"step":step + 1, "task_id":task.task_id, "rewards":[float(x) for x in values], "reward_std":float(std), "trajectory_reward_std":float(trajectory_std), "first_action_reward_std":float(first_std), "final_success_rate":success_rate, "valid_sql_rate":valid_sql_rate, "json_valid_rate":json_valid_rate, "update_applied":False}
            if trajectory_std > 1e-6 or first_std > 1e-6:
                # Keep the schema-format component out of the trajectory
                # return; it is normalized and applied to turn 1 separately.
                advantages = (trajectory_values - trajectory_values.mean()) / (trajectory_std + 1e-6) if trajectory_std > 1e-6 else torch.zeros_like(trajectory_values)
                first_advantages = (first_values - first_values.mean()) / (first_std + 1e-6) if first_std > 1e-6 else torch.zeros_like(first_values)
                model.train(); optimizer.zero_grad(set_to_none=True); losses=[]
                if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
                for policy, advantage, first_advantage in zip(policies, advantages, first_advantages):
                    losses.extend(backward_rollout(model, policy.turns, advantage, first_advantage, clip_epsilon=args.clip_epsilon, kl_beta=args.kl_beta, group_size=args.group_size))
                record.update({"loss":sum(losses)/len(losses), "grad_norm":float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)), "peak_memory_mib":round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None, "update_applied":True}); optimizer.step()
            records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
    model.save_pretrained(args.output_dir / "checkpoint-final")
    (args.output_dir / "training_results.json").write_text(json.dumps({"history":records, "updates_applied":sum(row["update_applied"] for row in records)}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
