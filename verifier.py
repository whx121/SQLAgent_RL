"""Semantic result verification for SQL-agent evaluation.

SQL column aliases are presentation choices, not task semantics. Numeric task
answers are normalized to two decimal places because the frozen task bank uses
money/average answers at that precision.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import Any


def _same_value(actual: Any, expected: Any) -> bool:
    if isinstance(actual, Real) and not isinstance(actual, bool) and isinstance(expected, Real) and not isinstance(expected, bool):
        return math.isclose(round(float(actual), 2), round(float(expected), 2), abs_tol=1e-9)
    return actual == expected


def answers_semantically_match(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Compare result shape and ordered values while intentionally ignoring column aliases."""
    actual_rows = actual.get("rows") if isinstance(actual, dict) else None
    expected_rows = expected.get("rows") if isinstance(expected, dict) else None
    actual_columns = actual.get("columns") if isinstance(actual, dict) else None
    expected_columns = expected.get("columns") if isinstance(expected, dict) else None
    if not all(isinstance(value, list) for value in (actual_rows, expected_rows, actual_columns, expected_columns)):
        return False
    if len(actual_columns) != len(expected_columns) or len(actual_rows) != len(expected_rows):
        return False
    for actual_row, expected_row in zip(actual_rows, expected_rows):
        if not isinstance(actual_row, list) or not isinstance(expected_row, list) or len(actual_row) != len(expected_row):
            return False
        if not all(_same_value(value, target) for value, target in zip(actual_row, expected_row)):
            return False
    return True
