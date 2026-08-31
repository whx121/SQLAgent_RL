"""Report Qwen chat-template lengths before choosing a non-truncating SFT context."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from queryforge_v2.qwen_policy import load_qwen_tokenizer
from queryforge_v2.sft_data import encode_assistant_only, load_verified_sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-file", type=Path, default=ROOT / "artifacts/sft/northwind_v4_train_full_t02.jsonl")
    parser.add_argument("--schema-mode", choices=["full", "compact-index"], default="full")
    args = parser.parse_args()
    rows = load_verified_sft(args.sft_file, expected_schema_mode=args.schema_mode)
    _, tokenizer = load_qwen_tokenizer(args.model_path)
    lengths = sorted((len(encode_assistant_only(tokenizer, row["messages"], max_length=10**9)["input_ids"]), row["task_id"]) for row in rows)
    print(json.dumps({"count": len(lengths), "min": lengths[0], "p50": lengths[len(lengths)//2], "p95": lengths[(len(lengths)*95)//100], "max": lengths[-1], "longest": lengths[-10:]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
