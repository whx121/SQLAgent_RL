# QueryForge Harness V2

## Why this is a harness

The model does not execute SQL, choose its own tools, or decide what counts as success. It only emits one JSON action per turn. `QueryForgeHarness` is the authority that checks the action, applies the state transition, executes the tool, records the observation, and computes the final reward.

```text
Task repository (gold answer hidden)
  -> system prompt + tool contracts
  -> policy emits one JSON action
  -> Harness validates state and arguments
  -> Northwind read-only tool executes / returns observation
  -> message history grows
  -> final_answer is compared to hidden gold answer
```

## Episode state machine

```text
START --describe_schema--> SCHEMA_READY --execute_readonly_sql--> SQL_READY
  ^                                 ^              |                 |
  |---------- invalid action -------|              |-- SQL error -----|
                                                    |
                                                    +--final_answer--> SUCCESS / WRONG_ANSWER
```

- The first action must be `describe_schema`.
- SQL can only be one `SELECT` or `WITH` statement and runs against read-only SQLite.
- `final_answer` must copy the most recent non-truncated SQL result exactly, then that result must equal the hidden task answer.
- The harness stores all model outputs and tool observations, so one successful Teacher trace is already a multi-turn SFT record.

## Tool registry and verifier

`contracts.TOOLS` is the prompt-facing tool contract. `ToolRegistry` binds each runtime-executable name to one handler; the harness cannot execute an undeclared tool merely because the model invents its name. `final_answer` is intentionally a Harness control action rather than a database tool.

The final verifier compares ordered result values and row shape, not superficial SQL aliases. It normalizes numeric values to two decimal places for the current money/average task bank. The Agent must still submit the exact result returned by its own latest SQL call, so the verifier does not grant credit for an invented answer.

## Fair Teacher -> Student experiment

`run_teacher_rollouts.py` calls DeepSeek through this harness. Later, Qwen baseline, Qwen SFT and Qwen GRPO must call `QueryForgeHarness.run()` too. The only thing that changes is the `Policy` implementation, not the tools, prompt, state machine, task split, or verifier.

`gold_sql` remains in task storage for audit and answer construction but is never added to the messages sent to a policy.
