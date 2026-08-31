"""QLoRA SFT on harness-replayed train traces, with assistant-only loss."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from queryforge_v2.qwen_policy import load_qwen
from queryforge_v2.sft_data import AssistantOnlyCollator, encode_assistant_only, load_verified_sft, sha256_file, split_by_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sft-file", type=Path, default=ROOT / "artifacts/sft/northwind_v4_train_full_t02.jsonl")
    parser.add_argument("--tasks-dir", type=Path, default=ROOT / "artifacts/task_sets/northwind_structured_v4_clear_language")
    parser.add_argument("--max-length", type=int, required=True, help="Set after running inspect_sft_lengths.py; no silent truncation.")
    parser.add_argument("--validation-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="full", help="Must match the verified SFT records and later evaluation protocol.")
    args = parser.parse_args()
    if args.max_length < 1:
        raise ValueError("max-length must be positive")
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments, set_seed

    rows = load_verified_sft(args.sft_file, expected_schema_mode=args.schema_mode)
    train_rows, validation_rows = split_by_task(rows, validation_count=args.validation_count, seed=args.seed)
    model, _, tokenizer = load_qwen(args.model_path, load_in_4bit=True)
    encoded = {row["task_id"]: encode_assistant_only(tokenizer, row["messages"], max_length=args.max_length) for row in rows}

    class Records(Dataset):
        def __init__(self, source): self.source = source
        def __len__(self): return len(self.source)
        def __getitem__(self, index): return encoded[self.source[index]["task_id"]]

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_rank, lora_dropout=0.0, bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.config.use_cache = False
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lengths = [len(value["input_ids"]) for value in encoded.values()]
    run_manifest = {
        "framework": "queryforge_v2_verified_sft", "model_path": args.model_path,
        "sft_file": str(args.sft_file), "sft_sha256": sha256_file(args.sft_file),
        "task_manifest_sha256": sha256_file(args.tasks_dir / "manifest.json"),
        "seed": args.seed, "max_length": args.max_length, "train_task_ids": [r["task_id"] for r in train_rows],
        "validation_task_ids": [r["task_id"] for r in validation_rows], "token_lengths": {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)},
        "schema_mode": args.schema_mode, "lora": {"rank": args.lora_rank, "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    trainer = Trainer(
        model=model, train_dataset=Records(train_rows), eval_dataset=Records(validation_rows),
        data_collator=AssistantOnlyCollator(tokenizer),
        args=TrainingArguments(
            output_dir=str(args.output_dir), per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation, gradient_checkpointing=True,
            learning_rate=args.learning_rate, num_train_epochs=args.epochs, bf16=torch.cuda.is_available(),
            logging_steps=1, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            report_to="none", remove_unused_columns=False, seed=args.seed,
        ),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir / "checkpoint-final")
    tokenizer.save_pretrained(args.output_dir / "checkpoint-final")


if __name__ == "__main__":
    main()
