from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from queryforge_v2.environment import Task
from queryforge_v2.harness import QueryForgeHarness
from queryforge_v2.tools import CompactSchemaNorthwindTools, NorthwindTools


class ScriptedPolicy:
    def __init__(self, actions: list[str]) -> None:
        self.actions = iter(actions)

    def next_action(self, messages: list[dict]) -> str:
        return next(self.actions)


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        artifacts = ROOT / "artifacts"
        cls.tools = NorthwindTools(artifacts / "database" / "northwind.sqlite", artifacts / "schema" / "northwind_schema.json")

    def test_schema_then_sql_then_exact_answer_succeeds(self) -> None:
        expected = self.tools.execute_readonly_sql("SELECT COUNT(*) AS customer_count FROM Customers WHERE Country = 'Austria'")["result"]
        task = Task("smoke_1", "Austria customers?", "hidden", expected, "test", {})
        policy = ScriptedPolicy([
            '{"tool":"describe_schema","arguments":{"table":"Customers"}}',
            '{"tool":"execute_readonly_sql","arguments":{"sql":"SELECT COUNT(*) AS customer_count FROM Customers WHERE Country = \'Austria\'"}}',
            '{"tool":"final_answer","arguments":{"answer":{"columns":["customer_count"],"rows":[[2]]}}}',
        ])
        trace = QueryForgeHarness(self.tools).run(task, policy)
        self.assertTrue(trace.final_correct)
        self.assertEqual(trace.status, "success")
        self.assertTrue(all(message["role"] != "tool" for message in trace.messages))

    def test_sql_before_schema_is_rejected(self) -> None:
        task = Task("smoke_2", "x", "hidden", {"columns": ["x"], "rows": [[1]]}, "test", {})
        policy = ScriptedPolicy(['{"tool":"execute_readonly_sql","arguments":{"sql":"SELECT 1 AS x"}}'] * 8)
        trace = QueryForgeHarness(self.tools).run(task, policy)
        self.assertEqual(trace.status, "step_limit")
        self.assertIn("first_action_must_describe_schema", trace.steps[0].observation["error"])

    def test_leading_prose_does_not_discard_a_valid_action(self) -> None:
        expected = self.tools.execute_readonly_sql("SELECT 1 AS value")["result"]
        task = Task("smoke_3", "x", "hidden", expected, "test", {})
        policy = ScriptedPolicy([
            'I will inspect the schema first. {"tool":"describe_schema","arguments":{}}',
            '{"tool":"execute_readonly_sql","arguments":{"sql":"SELECT 1 AS value"}}',
            '{"tool":"final_answer","arguments":{"answer":{"columns":["value"],"rows":[[1]]}}}',
        ])
        trace = QueryForgeHarness(self.tools).run(task, policy)
        self.assertTrue(trace.final_correct)

    def test_semantic_verifier_ignores_alias_and_normalizes_money_precision(self) -> None:
        task = Task("smoke_4", "x", "hidden", {"columns": ["average_unit_price"], "rows": [[54.01]]}, "test", {})
        policy = ScriptedPolicy([
            '{"tool":"describe_schema","arguments":{}}',
            '{"tool":"execute_readonly_sql","arguments":{"sql":"SELECT 54.00666666666667 AS AvgPrice"}}',
            '{"tool":"final_answer","arguments":{"answer":{"columns":["AvgPrice"],"rows":[[54.00666666666667]]}}}',
        ])
        trace = QueryForgeHarness(self.tools).run(task, policy)
        self.assertTrue(trace.final_correct)

    def test_compact_schema_index_is_smaller_and_does_not_hide_named_table_details(self) -> None:
        artifacts = ROOT / "artifacts"
        compact = CompactSchemaNorthwindTools(artifacts / "database" / "northwind.sqlite", artifacts / "schema" / "northwind_schema.json")
        index = compact.describe_schema()
        self.assertTrue(index["ok"])
        self.assertIn("Customers", index["schema_index"]["tables"])
        self.assertNotIn("columns", index["schema_index"])
        self.assertEqual(compact.describe_schema("Customers"), self.tools.describe_schema("Customers"))


if __name__ == "__main__":
    unittest.main()
