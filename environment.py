"""Frozen task repository. Gold SQL stays in the environment, never in the model prompt."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Task:
    task_id: str
    question: str
    gold_sql: str
    gold_answer: dict[str, Any]
    split: str
    metadata: dict[str, Any]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Task":
        required = {"task_id", "question", "gold_sql", "gold_answer", "split"}
        missing = required - set(value)
        if missing:
            raise ValueError(f"Task missing fields: {sorted(missing)}")
        return cls(
            task_id=value["task_id"], question=value["question"], gold_sql=value["gold_sql"],
            gold_answer=value["gold_answer"], split=value["split"],
            metadata={key: item for key, item in value.items() if key not in required},
        )

    def public_view(self) -> dict[str, str]:
        return {"task_id": self.task_id, "question": self.question, "split": self.split}


def load_tasks(tasks_dir: Path, split: str | None = None) -> list[Task]:
    tasks: list[Task] = []
    for path in sorted(tasks_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            task = Task.from_dict(json.loads(line))
            if split is None or task.split == split:
                tasks.append(task)
    return tasks


def load_task_file(path: Path) -> list[Task]:
    """Load exactly one frozen JSONL file; used by validation runners to avoid split ambiguity."""
    if not path.is_file():
        raise FileNotFoundError(f"Task file not found: {path}")
    return [Task.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
