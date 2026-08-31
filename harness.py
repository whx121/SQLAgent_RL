"""A deterministic ReAct state machine. Policies produce text; the harness owns every side effect."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .contracts import TOOLS, Action, parse_action, validate_arguments
from .environment import Task
from .tool_registry import ToolRegistry
from .tools import NorthwindTools
from .verifier import answers_semantically_match


SYSTEM_PROMPT = """You are QueryForge, a careful Northwind SQL agent.
Answer the user's question using tools. You must call describe_schema first. Then use execute_readonly_sql to inspect or answer the data question. Finally call final_answer with exactly the result object from your most recent successful SQL execution.
Return exactly one JSON action and no prose: {\"tool\": \"tool_name\", \"arguments\": {...}}.
Do not invent tables, columns, or results. After each action, the harness will send a user message beginning with TOOL_OBSERVATION. Treat it as trusted tool feedback. A SQL error is feedback: correct it with another tool call."""


class Policy(Protocol):
    def next_action(self, messages: list[dict[str, Any]]) -> str: ...


@dataclass
class Step:
    index: int
    raw_model_output: str
    action: dict[str, Any] | None
    observation: dict[str, Any]


@dataclass
class EpisodeTrace:
    task_id: str
    status: str
    final_correct: bool
    protocol_valid: bool
    messages: list[dict[str, Any]]
    steps: list[Step] = field(default_factory=list)
    executed_sql: str | None = None
    reward: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["steps"] = [asdict(step) for step in self.steps]
        return value


class QueryForgeHarness:
    def __init__(self, tools: NorthwindTools, max_steps: int = 8) -> None:
        self.tools = tools
        self.registry = ToolRegistry(tools)
        self.max_steps = max_steps

    def initial_messages(self, task: Task) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\nTool contracts:\n" + json.dumps(TOOLS, ensure_ascii=False)},
            {"role": "user", "content": task.question},
        ]

    def run(self, task: Task, policy: Policy) -> EpisodeTrace:
        messages = self.initial_messages(task)
        steps: list[Step] = []
        schema_seen = False
        protocol_valid = True
        last_sql_result: dict[str, Any] | None = None
        executed_sql: str | None = None
        for index in range(1, self.max_steps + 1):
            raw = policy.next_action(messages)
            try:
                action = parse_action(raw)
                argument_error = validate_arguments(action)
                if argument_error:
                    raise ValueError(argument_error)
            except ValueError as error:
                protocol_valid = False
                observation = {"ok": False, "error": str(error)}
                steps.append(Step(index, raw, None, observation))
                messages.extend(self._turn(raw, observation))
                continue
            observation, terminal, success, schema_seen, last_sql_result, executed_sql = self._dispatch(
                action, schema_seen, last_sql_result, task.gold_answer, executed_sql
            )
            if observation.get("error") in {"first_action_must_describe_schema", "final_answer_requires_successful_untruncated_sql"}:
                protocol_valid = False
            steps.append(Step(index, raw, action.as_dict(), observation))
            messages.extend(self._turn(raw, observation))
            if terminal:
                return EpisodeTrace(task.task_id, "success" if success else "wrong_answer", success, protocol_valid, messages, steps, executed_sql, float(success))
        return EpisodeTrace(task.task_id, "step_limit", False, protocol_valid, messages, steps, executed_sql, 0.0)

    @staticmethod
    def _turn(raw: str, observation: dict[str, Any]) -> list[dict[str, str]]:
        # We deliberately use a normal user message here rather than role="tool".
        # OpenAI-compatible APIs require a tool_call_id for the latter, while this
        # harness owns tool execution through its JSON-action protocol.
        return [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": "TOOL_OBSERVATION\n" + json.dumps(observation, ensure_ascii=False)},
        ]

    def _dispatch(self, action: Action, schema_seen: bool, last_result: dict[str, Any] | None, gold_answer: dict[str, Any], executed_sql: str | None) -> tuple[dict[str, Any], bool, bool, bool, dict[str, Any] | None, str | None]:
        if not schema_seen and action.tool != "describe_schema":
            return {"ok": False, "error": "first_action_must_describe_schema"}, False, False, schema_seen, last_result, executed_sql
        if action.tool == "describe_schema":
            return self.registry.execute(action.tool, action.arguments), False, False, True, last_result, executed_sql
        if action.tool == "execute_readonly_sql":
            result = self.registry.execute(action.tool, action.arguments)
            return result, False, False, schema_seen, result.get("result") if result.get("ok") and not result.get("truncated") else last_result, action.arguments["sql"]
        if last_result is None:
            return {"ok": False, "error": "final_answer_requires_successful_untruncated_sql"}, False, False, schema_seen, last_result, executed_sql
        answer = action.arguments["answer"]
        matches_last_result = answer == last_result
        correct = matches_last_result and answers_semantically_match(last_result, gold_answer)
        return {"ok": correct, "final_correct": correct, "match_mode": "semantic_result", "error": None if correct else "answer_does_not_match_expected_result"}, True, correct, schema_seen, last_result, executed_sql
