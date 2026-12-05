from datetime import date
from typing import Any

import pytest

from app.query.executor import ColumnInfo, QueryResult, validate_plan
from app.query.presentation import choose_chart, describe_plan, summary_is_grounded
from app.schemas.query_plan import QueryPlan

COLS = [
    ColumnInfo("order_date", "date"),
    ColumnInfo("region", "text"),
    ColumnInfo("revenue", "number"),
]


def vp(**plan: Any) -> Any:
    return validate_plan(QueryPlan.model_validate(plan), COLS, date(2026, 11, 19))


def result(rows: list[list[Any]], dims: list[str], value: str = "sum_revenue") -> QueryResult:
    return QueryResult([*dims, value], rows, False, "", [], dims, value)


REGION_ROWS = [["North", 1234567.89], ["Europe", 830000.5], ["Asia", 41250.0]]


@pytest.mark.parametrize(
    "summary",
    [
        "North leads with 1,234,567.89 in revenue, followed by Europe at 830,000.5.",
        "North brought in about 1.2 million, well ahead of Asia's 41,250.",
        "North is first at $1.23M and Asia is last with 41.3k.",
        "Revenue was highest in North across the 3 regions.",
        "Showing the top 5 regions as asked.",
    ],
)
def test_grounded_summaries_pass(summary: str) -> None:
    r = result(REGION_ROWS, ["region"])
    assert summary_is_grounded(summary, r, "top 5 regions by revenue", extra=[])


@pytest.mark.parametrize(
    "summary",
    [
        "North made 2,000,000 in revenue.",  # invented
        "Total revenue across regions was 2,105,818.39.",  # LLM did its own sum
        "North is 49% of revenue.",  # computed share
        "North's revenue grew 12% since 2025-01-01.",  # invented % and date
    ],
)
def test_ungrounded_summaries_fail(summary: str) -> None:
    r = result(REGION_ROWS, ["region"])
    assert not summary_is_grounded(summary, r, "revenue by region", extra=[])


def test_small_numbers_cannot_be_invented_in_revenue_summary() -> None:
    r = result(REGION_ROWS, ["region"])

    assert not summary_is_grounded("North made 7 in revenue.", r, "revenue by region", extra=[])


def test_spelled_out_numbers_are_validated_like_digits() -> None:
    r = result([["North", 150.0], ["South", 450.0]], ["region"])
    # Spelled out, a wrong value must still be caught (not just "7").
    assert not summary_is_grounded("North made seven in revenue.", r, "revenue by region", extra=[])
    assert not summary_is_grounded(
        "South made four hundred in revenue.", r, "revenue by region", extra=[]
    )
    # ...while a spelled-out real value passes.
    assert summary_is_grounded(
        "South made four hundred fifty in revenue.", r, "revenue by region", extra=[]
    )
    assert summary_is_grounded(
        "South made four hundred and fifty in revenue.", r, "revenue by region", extra=[]
    )
    # The group count ("two regions") is a legitimate thing to say.
    assert summary_is_grounded("Revenue across two regions.", r, "revenue by region", extra=[])


def test_percent_of_fraction_is_allowed() -> None:
    r = result([["0.15", 120]], ["discount"], "count")
    r.rows = [[0.15, 120]]
    assert summary_is_grounded("120 orders had a 15% discount.", r, "q", extra=[])
    assert summary_is_grounded("120 orders had a fifteen percent discount.", r, "q", extra=[])
    assert not summary_is_grounded("120 orders had a five percent discount.", r, "q", extra=[])


def test_spelled_out_claims_use_the_full_value() -> None:
    r = result([["North", 21], ["South", -1_250.5]], ["region"])
    assert summary_is_grounded(
        "North made twenty-one. South made minus one thousand two hundred and fifty point five.",
        r, "revenue by region", extra=[],
    )  # fmt: skip
    assert not summary_is_grounded("North made twenty, one region did better.", r, "q", [])
    assert summary_is_grounded(
        "North made one point two million in revenue.", result(REGION_ROWS, ["region"]), "q", []
    )


def test_dates_must_come_from_result_or_range() -> None:
    r = result([["2026-07-01", 10.0], ["2026-08-01", 20.0]], ["month"])
    ok = "Revenue went from 10 in 2026-07-01 to 20 in 2026-08-01."
    assert summary_is_grounded(ok, r, "q", extra=[])
    assert summary_is_grounded("Covers 2026-07-01 to 2026-09-30.", r, "q", extra=["2026-09-30"])
    assert not summary_is_grounded("Peak was on 2026-07-15.", r, "q", extra=[])


def test_describe_plan() -> None:
    text = describe_plan(
        vp(
            metric="sum",
            metric_column="revenue",
            group_by=["region"],
            date_phrase="last quarter",
            filters=[{"column": "region", "op": "in", "value": ["North", "Asia"]}],
            sort={"by": "value", "direction": "desc"},
            limit=5,
        )
    )
    assert text == (
        "Total revenue, by region, where order_date from 2026-07-01 to 2026-09-30 "
        "(last quarter) and region is one of North, Asia; sorted by value, highest first; "
        "showing up to 5 rows."
    )


def test_chart_rules() -> None:
    by_region = result(REGION_ROWS, ["region"])
    assert choose_chart(vp(metric="sum", metric_column="revenue", group_by=["region"],
                           chart="pie"), by_region).type == "pie"  # type: ignore[union-attr]  # fmt: skip
    # A line chart without a time axis falls back to bar.
    spec = choose_chart(
        vp(metric="sum", metric_column="revenue", group_by=["region"], chart="line"), by_region
    )
    assert spec is not None and spec.type == "bar"
    # Trends get a line chart even if the model said "none".
    trend = result([["2026-01-01", 1.0], ["2026-02-01", 2.0]], ["month"])
    spec = choose_chart(vp(metric="sum", metric_column="revenue", time_grain="month"), trend)
    assert spec is not None and (spec.type, spec.x) == ("line", "month")
    # Single numbers never get a chart.
    single = result([[42.0]], [])
    assert choose_chart(vp(metric="sum", metric_column="revenue", chart="bar"), single) is None
    # avg can't be a pie (shares of a total make no sense).
    spec = choose_chart(
        vp(metric="avg", metric_column="revenue", group_by=["region"], chart="pie"), by_region
    )
    assert spec is not None and spec.type == "bar"
    # Auto-chart: a grouped answer draws a bar even when no chart was requested.
    auto = choose_chart(vp(metric="sum", metric_column="revenue", group_by=["region"]), by_region)
    assert auto is not None and auto.type == "bar"


def test_summary_prompt_gets_code_computed_extremes() -> None:
    from app.query.answer import key_facts, table_text

    trend = result(
        [["2025-01-01", 187693.45], ["2025-02-01", 146421.75], ["2025-03-01", 126410.7]],
        ["month"],
    )
    assert key_facts(trend) == [
        "- Highest: 2025-01-01 with 187,693.45",
        "- Lowest: 2025-03-01 with 126,410.7",
    ]
    assert "Key facts (computed)" in table_text(trend)
    assert key_facts(result([[42.0]], [])) == []  # single number: nothing to compare


def test_fallback_summary_reads_naturally() -> None:
    from app.query.presentation import fallback_summary

    trend = result(
        [["2025-01-01", 187693.45], ["2025-02-01", 146421.75], ["2025-03-01", 126410.7]],
        ["month"],
    )
    text = fallback_summary(vp(metric="sum", metric_column="revenue", time_grain="month"), trend)
    assert text == (
        "Total revenue was highest for Jan 2025 (187,693.45) and lowest for Mar 2025 "
        "(126,410.7), across 3 periods."
    )
    count = result([[298]], [], "count")
    assert fallback_summary(vp(metric="count"), count) == "There are 298 matching rows."


def test_no_chart_when_values_are_all_empty() -> None:
    empty = result([["1", None], ["10", None], ["11", None]], ["column_2"])
    plan = vp(metric="sum", metric_column="revenue", group_by=["region"], chart="bar")
    assert choose_chart(plan, empty) is None


def test_grounding_rejects_invented_small_numbers() -> None:
    r = result([["North", 150.0], ["South", 450.0]], ["region"])
    v = vp(metric="sum", metric_column="revenue", group_by=["region"])
    # 7 is not a value in the result and not in the question -> rejected.
    assert not summary_is_grounded("North made 7 in revenue.", r, "revenue by region", [])
    assert summary_is_grounded("North made 150 in revenue.", r, "revenue by region", [])
    # The number of groups is still allowed ("across 2 regions").
    assert summary_is_grounded("Across 2 regions, South leads with 450.", r, "x", [])
    del v


def test_document_grounding_ignores_the_questions_numbers() -> None:
    from app.query.presentation import text_is_grounded

    src = ["The budget is 1200 credits."]
    # 900 is only in the question -> the answer may not assert it.
    assert not text_is_grounded("The budget is 900 credits [1].", src, "is the budget 900?")
    assert text_is_grounded("The budget is 1200 credits [1].", src, "is the budget 900?")
    assert text_is_grounded("The budget is one thousand two hundred credits [1].", src)
    assert not text_is_grounded(
        "The budget is nine hundred credits [1].", src, "Is it nine hundred?"
    )
    assert text_is_grounded(
        "The budget is 1200 credits [1].", ["Budget: one thousand two hundred."]
    )


def test_language_match_blocks_wrong_script() -> None:
    from app.query.presentation import language_matches

    assert not language_matches("الإجمالي 500", "total sales by region")
    assert language_matches("Total is 500.", "total sales by region")
    assert language_matches("الإجمالي 500", "إجمالي المبيعات")


def test_summarize_enforces_language_and_grounding() -> None:
    # Production wiring: _summarize must fall back when the model replies in the wrong
    # language or with an invented number — not just the helper in isolation.
    from app.query.answer import _summarize
    from tests.fakes import FakeLLM

    r = result([["North", 150.0], ["South", 450.0]], ["region"])
    v = vp(metric="sum", metric_column="revenue", group_by=["region"])
    # 150 is a real value, so only the Urdu script can force the fallback here (this
    # isolates the language check from the grounding check).
    urdu = FakeLLM(summary="شمال 150 کماتا ہے")  # Urdu reply
    _t1, source, _ = _summarize(urdu, "revenue by region", v, r, "Total revenue by region")
    assert source == "template"  # wrong language -> code-written summary

    invented = FakeLLM(summary="North made seven in revenue.")
    _t2, source, _ = _summarize(invented, "revenue by region", v, r, "x")
    assert source == "template"  # invented number -> fallback

    valid = FakeLLM(summary="North made one hundred and fifty in revenue.")
    text, source, _ = _summarize(valid, "revenue by region", v, r, "Total revenue by region")
    assert source == "llm"
    assert text == "North made one hundred and fifty in revenue."
