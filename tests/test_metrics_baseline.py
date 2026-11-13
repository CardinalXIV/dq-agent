from __future__ import annotations

import pytest

from evals.baseline import baseline_rules
from evals.datasets import DATASETS
from evals.inject import InjectedError, inject_errors, write_case
from evals.metrics import Counts, Score, detect, score


def err(row: int, column: str, kind: str) -> InjectedError:
    return InjectedError(row, column, kind, "old", "new")


def test_counts_ratios():
    c = Counts(tp=3, fp=1, fn=2)
    assert c.precision == 0.75 and c.recall == 0.6
    assert c.f1 == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    empty = Counts()
    assert empty.precision is None and empty.recall is None and empty.f1 is None
    assert Counts(tp=0, fp=2, fn=2).f1 == 0.0
    assert Counts(1, 2, 3) + Counts(1, 1, 1) == Counts(2, 3, 4)


def test_score_attributes_hits_to_error_type_and_false_positives_to_rule_type():
    truth = [
        err(0, "a", "null"),
        err(1, "a", "out_of_range"),
        err(2, "d", "bad_date"),
        err(3, "k", "duplicate"),
    ]
    detections = {
        (0, "a"): {"null"},
        (2, "d"): {"other"},  # a regex caught the bad date: still a hit for bad_date
        (5, "a"): {"out_of_range"},  # clean cell flagged by an in_range rule
        (6, "s"): {"invalid_category", "other"},  # clean cell flagged by two rule types
    }
    s = score(detections, truth)
    assert s.overall == Counts(tp=2, fp=2, fn=2)
    assert s.by_type["null"] == Counts(tp=1)
    assert s.by_type["bad_date"] == Counts(tp=1)
    assert s.by_type["out_of_range"] == Counts(tp=0, fp=1, fn=1)
    assert s.by_type["duplicate"] == Counts(fn=1)
    assert s.by_type["invalid_category"] == Counts(fp=1)
    assert s.by_type["other"] == Counts(fp=1)


def test_scores_add_up():
    a = score({(0, "a"): {"null"}}, [err(0, "a", "null")])
    b = score({}, [err(1, "a", "null")])
    total = a + b + Score()
    assert total.overall == Counts(tp=1, fn=1) and total.by_type["null"].recall == 0.5


def test_detect_maps_rules_to_cells(orders_csv):
    rules = [
        {"type": "not_null", "column": "customer_id"},
        {"type": "in_range", "column": "quantity", "max": 100},
        {"type": "regex", "column": "quantity", "pattern": r"\d{1,2}"},
        {"type": "not_null", "column": "no_such_column"},  # unusable rule is skipped
    ]
    assert detect(orders_csv, rules) == {
        (4, "customer_id"): {"null"},
        (3, "quantity"): {"out_of_range", "other"},
    }


def test_baseline_rules_on_a_handmade_file(tmp_path):
    rows = ["id,ref_id,amount,kind,day,note"]
    for i in range(200):
        rows.append(
            f"{i},R{i % 5},{10 + i % 7},{'ab'[i % 2]},2024-01-{i % 28 + 1:02d},{'x' if i % 4 == 0 else ''}"
        )
    rows[4] = "3,R0,9999,a,2024-01-04,"  # outlier
    rows[5] = "4,R1,11,zzz,04/01/2024,"  # rare category, odd date
    (tmp_path / "t.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "refs.csv").write_text("ref_id,label\n" + "".join(f"R{i},l{i}\n" for i in range(5)))

    rules = baseline_rules(tmp_path / "t.csv")
    by_column = {(r["type"], r["column"]): r for r in rules}
    assert ("unique", "id") in by_column and ("not_null", "id") in by_column
    assert ("not_null", "note") not in by_column  # mostly empty: treated as optional
    assert by_column[("foreign_key", "ref_id")]["ref_path"] == "refs.csv"
    assert ("in_set", "ref_id") not in by_column
    assert sorted(by_column[("in_set", "kind")]["values"]) == ["a", "b"]
    assert by_column[("date_format", "day")]["format"] == "%Y-%m-%d"
    amount = by_column[("in_range", "amount")]
    assert amount["min"] < 10 and 16 <= amount["max"] < 9999
    assert ("in_range", "id") not in by_column  # keys get no range rule

    detected = detect(tmp_path / "t.csv", rules)
    assert {(3, "amount"), (4, "kind"), (4, "day")} <= set(detected)


@pytest.mark.parametrize("name", list(DATASETS))
def test_baseline_is_valid_and_useful_on_every_eval_dataset(name, tmp_path):
    """Sanity bounds only - exact numbers belong in results.md, not in a test."""
    spec = DATASETS[name]()
    injection = inject_errors(spec, seed=0)
    csv = write_case(spec, injection, tmp_path)
    rules = baseline_rules(csv)
    assert rules
    s = score(detect(csv, rules), injection.truth)
    assert s.overall.recall > 0.5 and s.overall.precision > 0.5
