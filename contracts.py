"""The single source of truth for the agent protocol and tool contracts."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


TOOLS = [
    {
        "name": "describe_schema",
        "description": "Read the Northwind database schema. This must be the first tool call of every episode.",
        "parameters": {"type": "object", "properties": {"table": {"type": ["string", "null"]}}, "additionalProperties": False},
    },
    {
        "name": "execute_readonly_sql",
        "description": "Execute exactly one read-only SQLite SELECT or WITH query and return columns plus rows.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"], "additionalProperties": False},
    },
    {
        "name": "final_answer",
        "description": "Submit the answer returned by your most recent successful SQL query. Use exactly {\"columns\": [...], \"rows\": [[...], ...]}.",
        "parameters": {"type": "object", "properties": {"answer": {"type": "object"}}, "required": ["answer"], "additionalProperties": False},
    },
]


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "arguments": self.arguments}


def parse_action(raw: str) -> Action:
    """Parse one action object, recovering a valid object after accidental leading prose.

    JSON mode is requested from API policies, so normal traces remain exact JSON. The
    recovery path prevents a harmless leading sentence from wasting an entire episode.
    The action object itself is still validated exactly below.
    """
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # DeepSeek can occasionally prefix a correct JSON action with a sentence.
        # Decode the first object rather than feeding an unproductive format error
        # back to the model for every remaining step.
        start = text.find("{")
        if start < 0:
            raise ValueError("invalid_json") from None
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError as error:
            raise ValueError("invalid_json") from error
    if not isinstance(value, dict) or set(value) != {"tool", "arguments"}:
        raise ValueError("action_must_have_only_tool_and_arguments")
    if value["tool"] not in {spec["name"] for spec in TOOLS}:
        raise ValueError("unknown_tool")
    if not isinstance(value["arguments"], dict):
        raise ValueError("arguments_must_be_object")
    return Action(tool=value["tool"], arguments=value["arguments"])


def validate_arguments(action: Action) -> str | None:
    args = action.arguments
    if action.tool == "describe_schema":
        return None if set(args) <= {"table"} and ("table" not in args or isinstance(args["table"], (str, type(None)))) else "invalid_describe_schema_arguments"
    if action.tool == "execute_readonly_sql":
        return None if set(args) == {"sql"} and isinstance(args["sql"], str) else "sql_argument_required"
    return None if set(args) == {"answer"} and isinstance(args["answer"], dict) else "answer_object_required"
