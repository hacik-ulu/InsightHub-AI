"""Check the internal plan contract before it is wired into query execution."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.analytics_plan import (
    AnalysisPlan, AnalyzeIntent, CanonicalPlan, ClarifyIntent, UnsupportedIntent,
    adapt_analysis_plan,
)

CASES = json.loads(Path(__file__).with_name("bi_evaluation.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("language", ["tr", "en"])
@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_reference_plans_can_be_adapted(case, language):
    payload = {**case["plan"], "language": language}
    if case["id"] == "security":
        with pytest.raises(ValidationError, match="measures"):
            AnalysisPlan.model_validate(payload)
        return

    legacy = AnalysisPlan.model_validate_json(json.dumps(payload))
    canonical = adapt_analysis_plan(legacy)
    assert canonical.version == "1"
    assert canonical.language == language
    assert CanonicalPlan.model_validate_json(canonical.model_dump_json()) == canonical

    if payload["operation"] in {"clarify", "unsupported"}:
        assert isinstance(canonical.intent, (ClarifyIntent, UnsupportedIntent))
        assert canonical.intent.kind == payload["operation"]
        assert canonical.intent.reason == payload["reason"]
        return

    assert isinstance(canonical.intent, AnalyzeIntent)
    source_steps = [legacy, *(legacy.additional_analyses or [])]
    for step, source in zip(canonical.intent.steps, source_steps, strict=True):
        semantic = source.semantic
        assert semantic is not None
        assert step.measures == semantic.measures
        assert step.dimensions == semantic.dimensions
        assert step.period.model_dump(exclude_none=True) == source.model_dump(
            include=set(type(step.period).model_fields), exclude_none=True,
        )
        assert step.label_filters == {
            dimension: values for dimension, values in (
                ("category", source.categories), ("product", source.products),
                ("region", source.regions),
            ) if values is not None
        }
        assert step.numeric_filters == semantic.numeric_filters
        assert step.limit == semantic.limit
        assert step.anomaly_measure == semantic.anomaly_measure
        assert (step.reference.selection if step.reference else None) == (
            "each_group" if any(name.endswith("_share") for name in step.measures) else None
        )
        if semantic.order_by is not None:
            primary = semantic.order_by
            assert step.order_by[0].model_dump() == {
                "key": primary.measure, "direction": primary.direction,
            }
        if semantic.comparison is not None:
            assert step.comparison is not None
            assert step.comparison.model_dump() == {
                **semantic.comparison.model_dump(), "change": "both",
            }
        else:
            assert step.comparison is None


def canonical_step(operation, **fields):
    plan = adapt_analysis_plan(AnalysisPlan(operation=operation, language="en", **fields))
    assert isinstance(plan.intent, AnalyzeIntent)
    return plan.intent.steps[0]


def test_legacy_total_and_semantic_total_share_a_canonical_shape():
    assert canonical_step("total_revenue", year=2025) == canonical_step(
        "semantic", year=2025, semantic={"measures": ["revenue"]},
    )


@pytest.mark.parametrize(
    ("operation", "fields", "measures", "dimension", "ordering", "limit", "reverse_rows"),
    [
        ("revenue_by_category", {}, ["revenue"], "category",
         [("revenue", "desc"), ("category", "asc")], None, False),
        ("revenue_by_region", {}, ["revenue"], "region",
         [("revenue", "desc"), ("region", "asc")], None, False),
        ("top_product", {}, ["units_sold", "revenue"], "product",
         [("units_sold", "desc"), ("revenue", "desc"), ("product", "asc")], 1, False),
        ("monthly_revenue", {}, ["revenue"], "month", [("month", "desc")], None, True),
        ("aggregate", {"group_by": "year", "metric": "order_count"}, ["order_count"], "year",
         [("year", "desc")], None, True),
        ("top_n", {"group_by": "category", "metric": "units_sold", "top_n": 3, "sort": "asc"},
         ["units_sold", "revenue"], "category", [("units_sold", "asc"), ("category", "asc")],
         3, False),
    ],
)
def test_legacy_ranking_and_series(operation, fields, measures, dimension, ordering, limit, reverse_rows):
    step = canonical_step(operation, **fields)
    assert step.measures == measures
    assert step.dimensions == [dimension]
    assert [(sort.key, sort.direction) for sort in step.order_by] == ordering
    assert step.limit == limit
    assert step.reverse_rows == reverse_rows
    assert step.label_grouping == ("stored" if dimension in {"region", "category", "product"} else "canonical")


def test_combined_share_and_group_shares_have_distinct_numerator_selections():
    fields = {"group_by": "category", "top_n": 3, "categories": ["Apparel", "Electronics"]}
    combined = canonical_step("percentage_share", **fields)
    per_group = canonical_step("top_n", metric="revenue_share", **fields)
    assert combined.reference and per_group.reference
    assert combined.reference.selection == "combined_ranking"
    assert per_group.reference.selection == "each_group"
    assert combined.reference.denominator == per_group.reference.denominator == "filtered_total"
    assert combined.label_filters == per_group.label_filters == {
        "category": ["Apparel", "Electronics"],
    }
    assert [(sort.key, sort.direction) for sort in combined.order_by] == [
        ("revenue", "desc"), ("category", "asc"),
    ]


def test_named_share_distinguishes_the_numerator_from_shared_filters():
    step = canonical_step("percentage_share", region="Ege", regions=["Marmara", "Ege"])
    assert step.reference is not None
    assert step.reference.selection == "named_region"
    assert step.reference.region == "Ege"
    assert step.label_filters == {"region": ["Marmara", "Ege"]}


def test_legacy_group_comparison_moves_only_target_dimension_out_of_shared_filters():
    step = canonical_step(
        "group_comparison", group_by="region", regions=["Ege", "Marmara"],
        categories=["Elektronik"], metric="revenue", year=2025,
    )
    assert step.comparison is not None
    assert step.comparison.dimension == "region"
    assert step.comparison.values == ["Ege", "Marmara"]
    assert step.comparison.change == "absolute"
    assert step.label_filters == {"category": ["Elektronik"]}
    assert step.period.year == 2025


@pytest.mark.parametrize(
    ("operation", "change"), [("period_comparison", "absolute"), ("percentage_change", "percent")],
)
def test_legacy_period_comparison_keeps_baseline_first(operation, change):
    step = canonical_step(
        operation, metric="order_count", periods=[{"year": 2025, "month": 2}, {"year": 2025, "month": 1}],
    )
    assert step.comparison is not None
    assert step.comparison.change == change
    assert step.comparison.periods is not None
    assert [period.month for period in step.comparison.periods] == [2, 1]
    assert step.measures == ["order_count"]


def test_first_non_executable_intent_takes_precedence_over_all_analyses():
    plan = AnalysisPlan.model_validate({
        "operation": "total_revenue", "language": "tr", "additional_analyses": [
            {"operation": "clarify", "reason": "period_required"},
            {"operation": "unsupported", "reason": "net_profit"},
        ],
    })
    assert adapt_analysis_plan(plan).intent == ClarifyIntent(reason="period_required")


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"version": "2"}, "version"),
        ({"intent": {"kind": "analyze", "steps": []}}, "steps"),
        ({"intent": {"kind": "clarify", "reason": "net_profit"}}, "reason"),
        ({"intent": {"kind": "unsupported", "steps": []}}, "steps"),
        ({"intent": {"kind": "analyze", "steps": [{"measures": ["revenue_share"]}]}}, "denominator"),
        ({"intent": {"kind": "analyze", "steps": [{"measures": ["revenue"], "sql": "SELECT 1"}]}}, "sql"),
    ],
)
def test_invalid_canonical_plan_is_rejected(update, error):
    payload = {"version": "1", "language": "en", "intent": {"kind": "unsupported"}, **update}
    with pytest.raises(ValidationError, match=error):
        CanonicalPlan.model_validate(payload)
