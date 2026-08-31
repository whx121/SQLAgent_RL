"""Leakage checks and assistant-only token labelling for verified SFT records."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_sft(path: Path, *, expected_split: str = "train", expected_schema_mode: str = "full") -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids: set[str] = set()
    for row in rows:
        task_id = row.get("task_id")
        messages = row.get("messages")
        if not isinstance(task_id, str) or task_id in ids:
            raise ValueError("SFT task_id must be present and unique")
        if row.get("allowed_split") != expected_split or f"_{expected_split}_" not in task_id:
            raise ValueError(f"held-out or wrong-split SFT record: {task_id}")
        if row.get("schema_mode", "full") != expected_schema_mode:
            raise ValueError(f"SFT schema mode mismatch for {task_id}")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"SFT messages missing for {task_id}")
        if any(message.get("role") not in {"system", "user", "assistant"} or not isinstance(message.get("content"), str) for message in messages):
            raise ValueError(f"invalid message shape for {task_id}")
        if not any(message["role"] == "assistant" for message in messages):
            raise ValueError(f"no assistant target for {task_id}")
        ids.add(task_id)
    return rows


def split_by_task(rows: list[dict[str, Any]], *, validation_count: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < validation_count < len(rows):
        raise ValueError("validation_count must be between 1 and len(rows)-1")
    ordered = sorted(rows, key=lambda row: row["task_id"])
    random.Random(seed).shuffle(ordered)
    return ordered[validation_count:], ordered[:validation_count]


def encode_assistant_only(tokenizer: Any, messages: list[dict[str, str]], *, max_length: int) -> dict[str, list[int]]:
    """Encode chat turns and label only assistant completions.

    Each assistant span is obtained by comparing the chat-template prefix ending
    in a generation prompt with the template containing that assistant message.
    This avoids fragile character offsets and never trains on observations.
    """
    # Some Qwen templates render an earlier assistant turn differently from the
    # final one (for example by inserting a thinking delimiter).  Character
    # offsets in the one canonical fully-rendered conversation remain stable.
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    template_ids = _ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False))
    if input_ids != template_ids:
        raise ValueError("rendered chat template and tokenized chat template disagree")
    spans: list[tuple[int, int]] = []
    cursor = 0
    for message in messages:
        if message["role"] != "assistant":
            continue
        start = rendered.find(message["content"], cursor)
        if start < 0:
            raise ValueError("assistant content was not preserved by chat template")
        end = start + len(message["content"])
        spans.append((start, end)); cursor = end
    labels = [token if any(start <= left and right <= end and left != right for start, end in spans) else -100 for token, (left, right) in zip(input_ids, offsets)]
    if not input_ids or not spans or all(label == -100 for label in labels):
        raise ValueError("record produced no assistant target tokens")
    if len(input_ids) > max_length:
        raise ValueError(f"sequence length {len(input_ids)} exceeds max_length {max_length}")
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def _ids(encoded: Any) -> list[int]:
    """Normalise tokenizer and processor template return types."""
    value = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("SFT encoder expects one unbatched conversation")
        value = value[0]
    return list(value)


class AssistantOnlyCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("tokenizer must define pad_token_id")

    def __call__(self, features: list[dict[str, list[int]]]):
        import torch
        width = max(len(feature["input_ids"]) for feature in features)
        def pad(values: list[int], value: int) -> list[int]:
            return values + [value] * (width - len(values))
        return {
            "input_ids": torch.tensor([pad(feature["input_ids"], self.pad_id) for feature in features], dtype=torch.long),
            "attention_mask": torch.tensor([pad(feature["attention_mask"], 0) for feature in features], dtype=torch.long),
            "labels": torch.tensor([pad(feature["labels"], -100) for feature in features], dtype=torch.long),
        }
