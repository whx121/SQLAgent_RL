"""Shared, model-agnostic episode metrics for fair evaluation reports."""
from __future__ import annotations


def summarize_traces(traces: list[dict]) -> dict:
    episodes = len(traces)
    total_steps = sum(len(trace["steps"]) for trace in traces)
    status_counts: dict[str, int] = {}
    for trace in traces:
        status_counts[trace["status"]] = status_counts.get(trace["status"], 0) + 1
    schema_first = sum(
        bool(trace["steps"]) and trace["steps"][0]["action"] is not None and trace["steps"][0]["action"]["tool"] == "describe_schema"
        for trace in traces
    )
    valid_sql = sum(any(step["action"] and step["action"]["tool"] == "execute_readonly_sql" and step["observation"].get("ok") for step in trace["steps"]) for trace in traces)
    invalid_actions = sum(step["action"] is None for trace in traces for step in trace["steps"])
    return {
        "episodes": episodes,
        "final_success_rate": round(sum(trace["final_correct"] for trace in traces) / episodes, 4) if episodes else 0.0,
        "protocol_valid_rate": round(sum(trace["protocol_valid"] for trace in traces) / episodes, 4) if episodes else 0.0,
        "schema_first_rate": round(schema_first / episodes, 4) if episodes else 0.0,
        "valid_sql_rate": round(valid_sql / episodes, 4) if episodes else 0.0,
        "invalid_action_rate": round(invalid_actions / total_steps, 4) if total_steps else 0.0,
        "average_tool_steps": round(total_steps / episodes, 2) if episodes else 0.0,
        "status_counts": status_counts,
    }
