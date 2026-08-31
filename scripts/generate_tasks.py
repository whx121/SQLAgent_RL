"""Build the versioned, structured Northwind V2 task benchmark.

Gold SQL is generated from manually reviewed query structures, then executed
against the frozen database. No LLM generates a gold answer.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
VERSION = "northwind_structured_v4_clear_language"
DB_ID = "northwind_sqlite_v1"


@dataclass(frozen=True)
class Draft:
    question: str
    gold_sql: str
    task_type: str
    tables: list[str]
    skills: list[str]
    difficulty: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class TaskFamily:
    name: str
    pool: str
    build: Callable[[Any], Draft]


def sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def readonly_execute(connection: sqlite3.Connection, sql: str) -> dict[str, Any]:
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.I) or ";" in sql.rstrip().rstrip(";"):
        raise ValueError(f"Generated non-readonly SQL: {sql}")
    cursor = connection.execute(sql)
    return {"columns": [column[0] for column in cursor.description], "rows": [list(row) for row in cursor.fetchall()]}


def scalar_pool(connection: sqlite3.Connection, sql: str) -> list[str]:
    return [str(row[0]) for row in connection.execute(sql).fetchall() if row[0] is not None]


def draft(question: str, sql: str, task_type: str, tables: list[str], skills: list[str], difficulty: str, **parameters: Any) -> Draft:
    return Draft(question, sql, task_type, tables, skills, difficulty, parameters)


def train_families() -> list[TaskFamily]:
    return [
        TaskFamily("customer_count_by_country", "countries", lambda x: draft(
            f"{x}有多少位客户？",
            f"SELECT COUNT(*) AS customer_count FROM Customers WHERE Country = {sql_quote(x)}",
            "aggregate", ["Customers"], ["filter", "count"], "easy", country=x)),
        TaskFamily("customer_list_by_country", "countries", lambda x: draft(
            f"{x}的客户公司名称有哪些？按名称升序返回。",
            f"SELECT CompanyName FROM Customers WHERE Country = {sql_quote(x)} ORDER BY CompanyName",
            "filter_list", ["Customers"], ["filter", "order_by"], "easy", country=x)),
        TaskFamily("customer_count_by_city", "cities", lambda x: draft(
            f"城市 {x} 有多少位客户？",
            f"SELECT COUNT(*) AS customer_count FROM Customers WHERE City = {sql_quote(x)}",
            "aggregate", ["Customers"], ["filter", "count"], "easy", city=x)),
        TaskFamily("orders_by_customer", "customers", lambda x: draft(
            f"客户 {x} 一共下了多少笔订单？",
            f"SELECT COUNT(*) AS order_count FROM Orders WHERE CustomerID = {sql_quote(x)}",
            "aggregate", ["Orders"], ["filter", "count"], "easy", customer_id=x)),
        TaskFamily("total_freight_by_customer", "customers", lambda x: draft(
            f"客户 {x} 的订单运费总额是多少？",
            f"SELECT ROUND(SUM(Freight), 2) AS total_freight FROM Orders WHERE CustomerID = {sql_quote(x)}",
            "aggregate", ["Orders"], ["filter", "sum"], "easy", customer_id=x)),
        TaskFamily("latest_order_by_customer", "customers", lambda x: draft(
            f"客户 {x} 最近一次下单日期是什么？",
            f"SELECT MAX(OrderDate) AS latest_order_date FROM Orders WHERE CustomerID = {sql_quote(x)}",
            "aggregate", ["Orders"], ["filter", "max"], "easy", customer_id=x)),
        TaskFamily("product_count_by_category", "categories", lambda x: draft(
            f"{x}类别有多少种产品？",
            f"SELECT COUNT(*) AS product_count FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Categories"], ["join", "filter", "count"], "medium", category=x)),
        TaskFamily("average_price_by_category", "categories", lambda x: draft(
            f"{x}类别产品的平均单价是多少？",
            f"SELECT ROUND(AVG(p.UnitPrice), 2) AS average_unit_price FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Categories"], ["join", "filter", "avg"], "medium", category=x)),
        TaskFamily("highest_price_by_category", "categories", lambda x: draft(
            f"{x}类别产品的最高单价是多少？",
            f"SELECT MAX(p.UnitPrice) AS max_unit_price FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Categories"], ["join", "filter", "max"], "medium", category=x)),
        TaskFamily("product_list_by_category", "categories", lambda x: draft(
            f"{x}类别有哪些产品？按产品名称升序返回。",
            f"SELECT p.ProductName FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)} ORDER BY p.ProductName",
            "join_list", ["Products", "Categories"], ["join", "filter", "order_by"], "medium", category=x)),
        TaskFamily("product_count_by_supplier", "suppliers", lambda x: draft(
            f"供应商 {x} 提供的产品数量是多少？",
            f"SELECT COUNT(*) AS product_count FROM Products p JOIN Suppliers s ON p.SupplierID = s.SupplierID WHERE s.CompanyName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Suppliers"], ["join", "filter", "count"], "medium", supplier=x)),
        TaskFamily("product_list_by_supplier", "suppliers", lambda x: draft(
            f"供应商 {x} 提供哪些产品？按产品名称升序返回。",
            f"SELECT p.ProductName FROM Products p JOIN Suppliers s ON p.SupplierID = s.SupplierID WHERE s.CompanyName = {sql_quote(x)} ORDER BY p.ProductName",
            "join_list", ["Products", "Suppliers"], ["join", "filter", "order_by"], "medium", supplier=x)),
        TaskFamily("average_price_by_supplier", "suppliers", lambda x: draft(
            f"供应商 {x} 产品的平均单价是多少？",
            f"SELECT ROUND(AVG(p.UnitPrice), 2) AS average_unit_price FROM Products p JOIN Suppliers s ON p.SupplierID = s.SupplierID WHERE s.CompanyName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Suppliers"], ["join", "filter", "avg"], "medium", supplier=x)),
        TaskFamily("order_count_by_customer_country", "countries", lambda x: draft(
            f"客户所在国家为 {x} 的订单一共有多少笔？",
            f"SELECT COUNT(*) AS order_count FROM Orders o JOIN Customers c ON o.CustomerID = c.CustomerID WHERE c.Country = {sql_quote(x)}",
            "join_aggregate", ["Orders", "Customers"], ["join", "filter", "count"], "medium", country=x)),
        TaskFamily("freight_by_customer_country", "countries", lambda x: draft(
            f"客户所在国家为 {x} 的订单运费总额是多少？",
            f"SELECT ROUND(SUM(o.Freight), 2) AS total_freight FROM Orders o JOIN Customers c ON o.CustomerID = c.CustomerID WHERE c.Country = {sql_quote(x)}",
            "join_aggregate", ["Orders", "Customers"], ["join", "filter", "sum"], "medium", country=x)),
        TaskFamily("order_count_by_ship_country", "ship_countries", lambda x: draft(
            f"配送到 {x} 的订单有多少笔？",
            f"SELECT COUNT(*) AS order_count FROM Orders WHERE ShipCountry = {sql_quote(x)}",
            "aggregate", ["Orders"], ["filter", "count"], "easy", ship_country=x)),
        TaskFamily("average_freight_by_ship_country", "ship_countries", lambda x: draft(
            f"配送到 {x} 的订单平均运费是多少？",
            f"SELECT ROUND(AVG(Freight), 2) AS average_freight FROM Orders WHERE ShipCountry = {sql_quote(x)}",
            "aggregate", ["Orders"], ["filter", "avg"], "easy", ship_country=x)),
        TaskFamily("order_count_by_employee", "employees", lambda x: draft(
            f"员工 {x} 处理了多少笔订单？",
            f"SELECT COUNT(*) AS order_count FROM Orders o JOIN Employees e ON o.EmployeeID = e.EmployeeID WHERE e.LastName = {sql_quote(x)}",
            "join_aggregate", ["Orders", "Employees"], ["join", "filter", "count"], "medium", employee_last_name=x)),
        TaskFamily("average_freight_by_employee", "employees", lambda x: draft(
            f"员工 {x} 处理的订单平均运费是多少？",
            f"SELECT ROUND(AVG(o.Freight), 2) AS average_freight FROM Orders o JOIN Employees e ON o.EmployeeID = e.EmployeeID WHERE e.LastName = {sql_quote(x)}",
            "join_aggregate", ["Orders", "Employees"], ["join", "filter", "avg"], "medium", employee_last_name=x)),
        TaskFamily("stock_by_category", "categories", lambda x: draft(
            f"{x}类别产品当前库存总量是多少？",
            f"SELECT SUM(p.UnitsInStock) AS stock_total FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Categories"], ["join", "filter", "sum"], "medium", category=x)),
        TaskFamily("reorder_level_by_category", "categories", lambda x: draft(
            f"{x}类别产品的补货阈值总和是多少？",
            f"SELECT SUM(p.ReorderLevel) AS reorder_level_total FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)}",
            "join_aggregate", ["Products", "Categories"], ["join", "filter", "sum"], "medium", category=x)),
        TaskFamily("customer_count_by_contact_title", "contact_titles", lambda x: draft(
            f"职位为 {x} 的客户联系人有多少位？",
            f"SELECT COUNT(*) AS contact_count FROM Customers WHERE ContactTitle = {sql_quote(x)}",
            "aggregate", ["Customers"], ["filter", "count"], "easy", contact_title=x)),
    ]


def ood_families() -> list[TaskFamily]:
    return [
        TaskFamily("customers_without_orders_by_country", "countries", lambda x: draft(
            f"{x}有多少位从未下过订单的客户？",
            f"SELECT COUNT(*) AS customer_count FROM Customers c LEFT JOIN Orders o ON c.CustomerID = o.CustomerID WHERE c.Country = {sql_quote(x)} AND o.OrderID IS NULL",
            "anti_join", ["Customers", "Orders"], ["left_join", "null_filter", "count"], "hard", country=x)),
        TaskFamily("top_category_revenue_by_year", "years", lambda x: draft(
            f"{x}年销售额最高的产品类别是什么，销售额是多少？",
            f"SELECT c.CategoryName, ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS revenue FROM [Order Details] od JOIN Orders o ON od.OrderID = o.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE strftime('%Y', o.OrderDate) = {sql_quote(x)} GROUP BY c.CategoryID ORDER BY revenue DESC, c.CategoryName ASC LIMIT 1",
            "temporal_ranking", ["Order Details", "Orders", "Products", "Categories"], ["multi_join", "time_filter", "group_by", "order_by", "limit"], "hard", year=x)),
        TaskFamily("suppliers_with_min_products", "thresholds", lambda x: draft(
            f"至少提供 {x} 种产品的供应商有多少家？",
            f"SELECT COUNT(*) AS supplier_count FROM (SELECT SupplierID FROM Products GROUP BY SupplierID HAVING COUNT(*) >= {int(x)})",
            "subquery_having", ["Products"], ["group_by", "having", "subquery", "count"], "hard", minimum_products=int(x))),
        TaskFamily("top_customer_by_country", "countries", lambda x: draft(
            f"{x}消费金额最高的客户是谁，消费金额是多少？若并列按客户名称升序。",
            f"SELECT c.CompanyName, ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS spending FROM Customers c JOIN Orders o ON c.CustomerID = o.CustomerID JOIN [Order Details] od ON o.OrderID = od.OrderID WHERE c.Country = {sql_quote(x)} GROUP BY c.CustomerID ORDER BY spending DESC, c.CompanyName ASC LIMIT 1",
            "multi_join_ranking", ["Customers", "Orders", "Order Details"], ["multi_join", "filter", "group_by", "order_by", "limit"], "hard", country=x)),
        TaskFamily("customers_buying_two_categories", "category_pairs", lambda x: draft(
            f"同时购买过{x[0]}和{x[1]}两类商品的客户有多少位？",
            f"SELECT COUNT(*) AS customer_count FROM (SELECT o.CustomerID FROM Orders o JOIN [Order Details] od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName IN ({sql_quote(x[0])}, {sql_quote(x[1])}) GROUP BY o.CustomerID HAVING COUNT(DISTINCT c.CategoryName) = 2)",
            "subquery_having", ["Orders", "Order Details", "Products", "Categories"], ["multi_join", "group_by", "having", "subquery"], "hard", categories=list(x))),
        TaskFamily("products_above_category_average", "categories", lambda x: draft(
            f"{x}类别中单价高于本类别平均值的产品有哪些？按名称升序返回。",
            f"SELECT p.ProductName FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = {sql_quote(x)} AND p.UnitPrice > (SELECT AVG(p2.UnitPrice) FROM Products p2 WHERE p2.CategoryID = p.CategoryID) ORDER BY p.ProductName",
            "correlated_subquery", ["Products", "Categories"], ["join", "subquery", "comparison", "order_by"], "hard", category=x)),
        TaskFamily("employees_with_min_orders", "thresholds", lambda x: draft(
            f"处理订单数不少于 {x} 笔的员工有多少位？",
            f"SELECT COUNT(*) AS employee_count FROM (SELECT EmployeeID FROM Orders GROUP BY EmployeeID HAVING COUNT(*) >= {int(x)})",
            "subquery_having", ["Orders"], ["group_by", "having", "subquery", "count"], "hard", minimum_orders=int(x))),
        TaskFamily("countries_with_min_customers", "thresholds", lambda x: draft(
            f"客户数不少于 {x} 位的国家有多少个？",
            f"SELECT COUNT(*) AS country_count FROM (SELECT Country FROM Customers GROUP BY Country HAVING COUNT(*) >= {int(x)})",
            "subquery_having", ["Customers"], ["group_by", "having", "subquery", "count"], "hard", minimum_customers=int(x))),
        TaskFamily("top_freight_customer_by_year", "years", lambda x: draft(
            f"{x}年运费总额最高的客户是谁，运费总额是多少？若并列按客户名称升序。",
            f"SELECT c.CompanyName, ROUND(SUM(o.Freight), 2) AS total_freight FROM Customers c JOIN Orders o ON c.CustomerID = o.CustomerID WHERE strftime('%Y', o.OrderDate) = {sql_quote(x)} GROUP BY c.CustomerID ORDER BY total_freight DESC, c.CompanyName ASC LIMIT 1",
            "temporal_ranking", ["Customers", "Orders"], ["join", "time_filter", "group_by", "order_by", "limit"], "hard", year=x)),
        TaskFamily("top_category_revenue_by_country", "countries", lambda x: draft(
            f"{x}客户带来销售额最高的产品类别是什么，销售额是多少？",
            f"SELECT c2.CategoryName, ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)), 2) AS revenue FROM Customers c JOIN Orders o ON c.CustomerID = o.CustomerID JOIN [Order Details] od ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c2 ON p.CategoryID = c2.CategoryID WHERE c.Country = {sql_quote(x)} GROUP BY c2.CategoryID ORDER BY revenue DESC, c2.CategoryName ASC LIMIT 1",
            "multi_join_ranking", ["Customers", "Orders", "Order Details", "Products", "Categories"], ["multi_join", "filter", "group_by", "order_by", "limit"], "hard", country=x)),
        TaskFamily("customers_after_year", "years", lambda x: draft(
            f"在{x}年之后下过订单的不同客户有多少位？",
            f"SELECT COUNT(DISTINCT CustomerID) AS customer_count FROM Orders WHERE strftime('%Y', OrderDate) > {sql_quote(x)}",
            "temporal_aggregate", ["Orders"], ["time_filter", "distinct", "count"], "hard", year=x)),
        TaskFamily("categories_above_price_threshold", "price_thresholds", lambda x: draft(
            f"平均单价高于 {x} 的产品类别有多少个？",
            f"SELECT COUNT(*) AS category_count FROM (SELECT CategoryID FROM Products GROUP BY CategoryID HAVING AVG(UnitPrice) > {float(x)})",
            "subquery_having", ["Products"], ["group_by", "having", "subquery", "avg"], "hard", minimum_average_price=float(x))),
    ]


def source_pools(connection: sqlite3.Connection) -> dict[str, list[Any]]:
    categories = scalar_pool(connection, "SELECT CategoryName FROM Categories ORDER BY CategoryName")
    return {
        "countries": scalar_pool(connection, "SELECT DISTINCT Country FROM Customers ORDER BY Country"),
        "cities": scalar_pool(connection, "SELECT DISTINCT City FROM Customers WHERE City IS NOT NULL ORDER BY City"),
        "customers": scalar_pool(connection, "SELECT DISTINCT CustomerID FROM Orders ORDER BY CustomerID"),
        "categories": categories,
        "suppliers": scalar_pool(connection, "SELECT CompanyName FROM Suppliers ORDER BY CompanyName"),
        "ship_countries": scalar_pool(connection, "SELECT DISTINCT ShipCountry FROM Orders WHERE ShipCountry IS NOT NULL ORDER BY ShipCountry"),
        "employees": scalar_pool(connection, "SELECT LastName FROM Employees ORDER BY LastName"),
        "contact_titles": scalar_pool(connection, "SELECT DISTINCT ContactTitle FROM Customers WHERE ContactTitle IS NOT NULL ORDER BY ContactTitle"),
        "years": scalar_pool(connection, "SELECT DISTINCT strftime('%Y', OrderDate) FROM Orders WHERE OrderDate IS NOT NULL ORDER BY 1"),
        "thresholds": list(range(1, 13)),
        "price_thresholds": [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0],
        "category_pairs": list(itertools.combinations(categories, 2)),
    }


def split_pool(values: list[Any]) -> tuple[list[Any], list[Any]]:
    boundary = max(1, int(len(values) * 0.70))
    return values[:boundary], values[boundary:]


def build_candidates(connection: sqlite3.Connection, families: list[TaskFamily], pools: dict[str, list[Any]], partition: str) -> dict[str, list[tuple[TaskFamily, Draft, dict[str, Any]]]]:
    grouped: dict[str, list[tuple[TaskFamily, Draft, dict[str, Any]]]] = defaultdict(list)
    for family in families:
        values = pools[family.pool] if partition == "all" else split_pool(pools[family.pool])[0 if partition == "train" else 1]
        for value in values:
            item = family.build(value)
            answer = readonly_execute(connection, item.gold_sql)
            if not answer["rows"] or len(answer["rows"]) > 50:
                continue
            grouped[family.name].append((family, item, answer))
    return grouped


def balanced_take(grouped: dict[str, list[tuple[TaskFamily, Draft, dict[str, Any]]]], target: int, rng: random.Random) -> list[tuple[TaskFamily, Draft, dict[str, Any]]]:
    """Round-robin task families instead of letting large parameter pools dominate.

    Customer-ID pools have far more values than category/employee pools. A plain
    global shuffle produced an easy-task-heavy V2 set; this sampler always takes
    from the currently least represented family while candidates remain.
    """
    candidates = {name: values[:] for name, values in grouped.items()}
    for values in candidates.values():
        rng.shuffle(values)
    selected: list[tuple[TaskFamily, Draft, dict[str, Any]]] = []
    family_counts = {name: 0 for name in candidates}
    while len(selected) < target:
        available = [name for name, values in candidates.items() if values]
        if not available:
            break
        minimum = min(family_counts[name] for name in available)
        choices = [name for name in available if family_counts[name] == minimum]
        chosen = rng.choice(choices)
        selected.append(candidates[chosen].pop())
        family_counts[chosen] += 1
    if len(selected) < target:
        raise SystemExit(f"Only {len(selected)}/{target} valid candidates; add reviewed task families instead of duplicating tasks.")
    return selected[:target]


def serialize(selected: list[tuple[TaskFamily, Draft, dict[str, Any]]], split: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for family, item, answer in selected:
        if item.question in seen_questions:
            continue
        seen_questions.add(item.question)
        records.append({
            "task_id": f"{VERSION}_{split}_{len(records) + 1:05d}",
            "db_id": DB_ID,
            "task_version": VERSION,
            "question": item.question,
            "gold_sql": item.gold_sql,
            "gold_answer": answer,
            "task_family": family.name,
            "task_type": item.task_type,
            "query_shape": family.name,
            "difficulty": item.difficulty,
            "tables": item.tables,
            "skills": item.skills,
            "parameters": item.parameters,
            "split": split,
        })
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=ARTIFACTS / "database" / "northwind.sqlite")
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "task_sets" / VERSION)
    parser.add_argument("--train-size", type=int, default=140)
    parser.add_argument("--iid-size", type=int, default=40)
    parser.add_argument("--ood-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260829)
    args = parser.parse_args()

    connection = sqlite3.connect(f"file:{args.database.as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    pools = source_pools(connection)
    train_records = serialize(balanced_take(build_candidates(connection, train_families(), pools, "train"), args.train_size, random.Random(args.seed)), "train")
    iid_records = serialize(balanced_take(build_candidates(connection, train_families(), pools, "iid"), args.iid_size, random.Random(args.seed + 1)), "iid_test")
    ood_records = serialize(balanced_take(build_candidates(connection, ood_families(), pools, "all"), args.ood_size, random.Random(args.seed + 2)), "compositional_ood")
    connection.close()

    all_records = train_records + iid_records + ood_records
    questions = [record["question"] for record in all_records]
    if len(questions) != len(set(questions)):
        raise SystemExit("A question appears in more than one split; revise the split policy.")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": args.output / "northwind_train.jsonl",
        "iid_test": args.output / "northwind_iid_test.jsonl",
        "compositional_ood": args.output / "northwind_compositional_ood.jsonl",
    }
    write_jsonl(paths["train"], train_records)
    write_jsonl(paths["iid_test"], iid_records)
    write_jsonl(paths["compositional_ood"], ood_records)
    manifest = {
        "task_version": VERSION,
        "created_at": date.today().isoformat(),
        "seed": args.seed,
        "database_sha256": sha256(args.database),
        "split_policy": {
            "train_iid": "same task families, disjoint 70/30 real entity values within every parameter pool",
            "compositional_ood": "query structures are absent from train, including anti-joins, correlated subqueries, HAVING and multi-table temporal ranking",
        },
        "counts": {name: len(records) for name, records in [("train", train_records), ("iid_test", iid_records), ("compositional_ood", ood_records)]},
        "files": {name: path.name for name, path in paths.items()},
        "task_families": {
            "train": sorted(family.name for family in train_families()),
            "compositional_ood": sorted(family.name for family in ood_families()),
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), **manifest["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
