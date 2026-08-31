from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from queryforge_v2.sft_data import encode_assistant_only, load_verified_sft, split_by_task


class TinyChatTokenizer:
    pad_token_id = 0

    def _render(self, messages, add_generation_prompt):
        text = ""
        for message in messages:
            role = {"system": "S", "user": "U", "assistant": "A"}[message["role"]]
            text += role + message["content"] + "|"
        if add_generation_prompt:
            text += "A"
        return text

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not enable_thinking
        rendered = self._render(messages, add_generation_prompt)
        return [100 + ord(char) for char in rendered] if tokenize else rendered

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        return {"input_ids": [100 + ord(char) for char in text], "offset_mapping": [(index, index + 1) for index in range(len(text))]}


class SftDataTests(unittest.TestCase):
    def test_only_assistant_tokens_receive_labels(self):
        messages = [
            {"role": "system", "content": "s"}, {"role": "user", "content": "question"},
            {"role": "assistant", "content": "A"}, {"role": "user", "content": "TOOL_OBSERVATION"},
            {"role": "assistant", "content": "B"}, {"role": "user", "content": "terminal observation"},
        ]
        encoded = encode_assistant_only(TinyChatTokenizer(), messages, max_length=100)
        decoded_targets = [value - 100 for value in encoded["labels"] if value >= 100]
        self.assertEqual("".join(map(chr, decoded_targets)), "AB")
        self.assertEqual(len(encoded["input_ids"]), len(encoded["labels"]))

    def test_verified_file_is_train_only_and_split_is_deterministic(self):
        rows = load_verified_sft(ROOT / "artifacts/sft/northwind_v4_train_full_t02.jsonl")
        train_a, validation_a = split_by_task(rows, validation_count=20, seed=7)
        train_b, validation_b = split_by_task(rows, validation_count=20, seed=7)
        self.assertEqual(len(rows), 140)
        self.assertEqual({row["task_id"] for row in validation_a}, {row["task_id"] for row in validation_b})
        self.assertFalse({row["task_id"] for row in train_a} & {row["task_id"] for row in validation_a})
        self.assertEqual(len(train_b), 120)


if __name__ == "__main__":
    unittest.main()
