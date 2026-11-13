from __future__ import annotations

from pathlib import Path

import pytest

from server import tools
from server.tools import ToolError, Workspace


def column(profile: dict, name: str) -> dict:
    return next(c for c in profile["columns"] if c["name"] == name)


# --- profile_dataset ------------------------------------------------------


def test_profile_shape_and_dtypes(orders_csv):
    profile = tools.profile_dataset(orders_csv)
    assert profile["rows"] == 6
    assert [c["name"] for c in profile["columns"]] == [
        "order_id", "customer_id", "order_date", "quantity", "price", "status", "coupon"
    ]  # fmt: skip
    assert column(profile, "order_id")["dtype"] == "integer"
    assert column(profile, "customer_id")["dtype"] == "string"
    assert column(profile, "status")["dtype"] == "string"


def test_profile_numeric_stats(orders_csv):
    quantity = column(tools.profile_dataset(orders_csv), "quantity")
    assert (quantity["min"], quantity["max"]) == (1, 500)
    assert quantity["quantiles"]["p50"] == 2
    assert quantity["null_count"] == 0 and quantity["distinct_count"] == 4


def test_profile_nulls_and_top_values(orders_csv):
    profile = tools.profile_dataset(orders_csv)
    coupon = column(profile, "coupon")
    assert coupon["null_count"] == 5 and coupon["null_rate"] == pytest.approx(0.8333)
    assert column(profile, "status")["top_values"][0] == {"value": "shipped", "count": 3}
    assert column(profile, "customer_id")["null_count"] == 1


def test_profile_detects_date_format_despite_a_bad_value(orders_csv):
    date = column(tools.profile_dataset(orders_csv), "order_date")
    assert date["dtype"] == "date"
    assert date["inferred_date_format"] == {
        "format": "%Y-%m-%d",
        "match_rate": pytest.approx(0.8333),
    }
    assert (date["min"], date["max"]) == ("2024-01-05", "2024-01-10")


def test_profile_lists_related_files(orders_csv):
    related = tools.profile_dataset(orders_csv)["related_files"]
    assert [Path(r["path"]).name for r in related] == ["customers.csv"]
    assert related[0]["columns"] == ["customer_id", "name"]


def test_profile_all_null_column(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,\n2,\n")
    assert column(tools.profile_dataset(str(path)), "b")["dtype"] == "empty"


def test_missing_file_is_a_tool_error(tmp_path):
    with pytest.raises(ToolError, match="file not found"):
        tools.profile_dataset(str(tmp_path / "nope.csv"))


# --- sample_rows ----------------------------------------------------------


def test_sample_rows_returns_row_numbers_and_nulls(orders_csv):
    out = tools.sample_rows(orders_csv, n=2)
    assert out["total_rows"] == 6 and out["matched"] == 6
    assert [r["_row"] for r in out["rows"]] == [0, 1]
    assert out["rows"][0]["coupon"] is None and out["rows"][1]["coupon"] == "SAVE10"


@pytest.mark.parametrize(
    ("where", "rows"),
    [
        ({"column": "status", "op": "eq", "value": "shipped"}, [0, 1, 3]),
        ({"column": "status", "value": "pending"}, [2]),
        ({"column": "status", "op": "ne", "value": "shipped"}, [2, 4, 5]),
        ({"column": "quantity", "op": "gt", "value": 2}, [2, 3]),
        ({"column": "quantity", "op": "le", "value": 1}, [1, 4]),
        ({"column": "order_date", "op": "contains", "value": "/"}, [2]),
        ({"column": "customer_id", "op": "is_null"}, [4]),
        ({"column": "coupon", "op": "not_null"}, [1]),
    ],
)
def test_sample_rows_where(orders_csv, where, rows):
    out = tools.sample_rows(orders_csv, n=50, where=where)
    assert [r["_row"] for r in out["rows"]] == rows


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("quantity > 2", "where must be an object"),
        ({"column": "nope", "op": "eq", "value": 1}, "available columns"),
        ({"column": "quantity", "op": "between", "value": 1}, "where.op must be one of"),
        ({"column": "quantity", "op": "gt"}, "where.value is required"),
        ({"column": "quantity", "op": "gt", "value": "many"}, "must be a number"),
    ],
)
def test_sample_rows_bad_where(orders_csv, where, message):
    with pytest.raises(ToolError) as excinfo:
        tools.sample_rows(orders_csv, where=where)
    assert message in str(excinfo.value)


def test_sample_rows_clamps_n(orders_csv):
    assert len(tools.sample_rows(orders_csv, n=10_000)["rows"]) == 6
    assert len(tools.sample_rows(orders_csv, n=0)["rows"]) == 1


# --- run_check / get_failures ---------------------------------------------


def test_run_check_counts(orders_csv):
    out = tools.run_check(orders_csv, {"type": "in_range", "column": "price", "min": 0, "max": 100})
    assert out["status"] == "fail"
    assert (out["total_rows"], out["null_count"], out["checked"]) == (6, 1, 5)
    assert (out["passed"], out["failed"]) == (4, 1)
    assert out["failure_rate"] == 0.2


def test_run_check_pass(orders_csv):
    out = tools.run_check(orders_csv, {"type": "not_null", "column": "order_id"})
    assert out["status"] == "pass" and out["failed"] == 0 and out["checked"] == 6


def test_run_check_foreign_key_resolves_next_to_dataset(orders_csv):
    rule = {
        "type": "foreign_key",
        "column": "customer_id",
        "ref_path": "customers.csv",
        "ref_column": "customer_id",
    }
    assert tools.run_check(orders_csv, rule)["failed"] == 1
    assert tools.failing_rows(orders_csv, rule) == [3]


def test_run_check_invalid_rule_is_a_recoverable_error(orders_csv):
    with pytest.raises(ToolError, match="invalid rule: unknown column 'cost'; available columns"):
        tools.run_check(orders_csv, {"type": "not_null", "column": "cost"})
    with pytest.raises(ToolError, match="file not found: missing.csv"):
        tools.run_check(
            orders_csv,
            {
                "type": "foreign_key",
                "column": "customer_id",
                "ref_path": "missing.csv",
                "ref_column": "x",
            },
        )


def test_get_failures_returns_rows_and_respects_limit(orders_csv):
    rule = {"type": "in_set", "column": "status", "values": ["shipped", "pending", "delivered"]}
    out = tools.get_failures(orders_csv, rule)
    assert (
        out["failed"] == 1 and out["rows"][0]["_row"] == 4 and out["rows"][0]["status"] == "SHIPPED"
    )
    many = tools.get_failures(orders_csv, {"type": "not_null", "column": "coupon"}, limit=2)
    assert many["failed"] == 5 and many["returned"] == 2 and len(many["rows"]) == 2


# --- save_report ----------------------------------------------------------


def test_save_report_writes_markdown_with_server_computed_counts(orders_csv, tmp_path):
    findings = [
        {"rule": {"type": "unique", "column": "order_id"}, "note": "duplicate order | id"},
        {"rule": {"type": "not_null", "column": "order_id"}},
        {"type": "date_format", "column": "order_date", "format": "%Y-%m-%d"},  # bare rule
    ]
    out = tools.save_report(orders_csv, findings, ws=Workspace(None, tmp_path / "out"))
    report = Path(out["report_path"])
    assert report == tmp_path / "out" / "orders_report.md"
    assert (out["rules_checked"], out["rules_failing"], out["failed_rows_total"]) == (3, 2, 2)
    assert out["rules"][2] == {"type": "date_format", "column": "order_date", "format": "%Y-%m-%d"}
    text = report.read_text()
    assert "| 1 | order_id | unique | 6 | 1 | 16.67% | FAIL |" in text
    assert "| 2 | order_id | not_null | 6 | 0 | 0.00% | PASS |" in text
    assert "duplicate order | id" in text
    assert "- row 2: `'06/01/2024'`" in text


def test_save_report_defaults_next_to_dataset(orders_csv, data_dir):
    out = tools.save_report(orders_csv, [{"rule": {"type": "not_null", "column": "order_id"}}])
    assert Path(out["report_path"]) == data_dir / "reports" / "orders_report.md"
    assert "No rule failed." in Path(out["report_path"]).read_text()


@pytest.mark.parametrize("findings", [[], "nonsense", {"rule": {}}])
def test_save_report_rejects_bad_findings(orders_csv, findings):
    with pytest.raises(ToolError, match="findings must be"):
        tools.save_report(orders_csv, findings)


def test_save_report_names_the_bad_finding(orders_csv, data_dir):
    findings = [{"rule": {"type": "not_null", "column": "order_id"}}, {"rule": {"type": "nope"}}]
    with pytest.raises(ToolError, match=r"findings\[1\]: invalid rule"):
        tools.save_report(orders_csv, findings)
    assert not (data_dir / "reports").exists()


# --- workspace sandbox ----------------------------------------------------


def test_workspace_confines_paths(data_dir, tmp_path):
    ws = Workspace(root=data_dir)
    assert tools.profile_dataset("orders.csv", ws=ws)["path"] == "orders.csv"
    (tmp_path / "secret.csv").write_text("a\n1\n")
    for escape in ("../secret.csv", str(tmp_path / "secret.csv")):
        with pytest.raises(ToolError, match="outside the allowed data directory"):
            tools.profile_dataset(escape, ws=ws)
    rule = {
        "type": "foreign_key",
        "column": "customer_id",
        "ref_path": "../secret.csv",
        "ref_column": "a",
    }
    with pytest.raises(ToolError, match="outside the allowed data directory"):
        tools.run_check("orders.csv", rule, ws=ws)
