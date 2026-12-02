"""Build bounded, read-only sales aggregates from validated plans."""

from calendar import monthrange
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from statistics import median
from typing import Literal

from sqlalchemy import Integer, Select, case, cast, extract, func, literal, select, union_all
from sqlalchemy.engine import RowMapping
from sqlalchemy.sql import ColumnElement, FromClause

from localization import canonical_label, known_labels, lookup_labels

from .analytics_plan import (
    MAX_RESULT_ROWS, AnalysisResult, AnalysisStep, ComparisonResult, Group, Metric,
    SemanticQuery, TimeScope,
)
from .sales_semantics import (
    LABEL_DIMENSIONS, MEASURES, TIME_DIMENSIONS, Dimension, MeasureName, field_expression, measure_expression,
)
from .sales_storage import Sale

SALES = Sale.__table__
LABEL_COLUMNS = LABEL_DIMENSIONS
LEGACY_GROUPS: dict[str, Group] = {
    "top_product": "product",
    "revenue_by_category": "category",
    "revenue_by_region": "region",
    "monthly_revenue": "month",
}


def _date_filters(scope: TimeScope) -> list[ColumnElement[bool]]:
    if scope.start_date is not None:
        return [SALES.c.order_date.between(scope.start_date, scope.end_date)]
    first, last = 1, 12
    if scope.month is not None:
        first = last = scope.month
    elif scope.quarter is not None:
        first, last = 3 * scope.quarter - 2, 3 * scope.quarter
    elif scope.half_year is not None:
        first, last = 6 * scope.half_year - 5, 6 * scope.half_year
    if scope.year is not None:
        return [SALES.c.order_date.between(
            date(scope.year, first, 1), date(scope.year, last, monthrange(scope.year, last)[1]),
        )]
    if (first, last) != (1, 12):
        return [extract("month", SALES.c.order_date).between(first, last)]
    return []


def _label_filter(clause: ColumnElement, group: str, values: Sequence[str]) -> ColumnElement[bool]:
    labels = list(dict.fromkeys(label for value in values for label in lookup_labels(group, value)))
    return func.lower(clause).in_([label.lower() for label in labels]) | clause.in_(labels)


def _filters(plan: AnalysisStep, skip: str | None = None) -> list[ColumnElement[bool]]:
    filters = _date_filters(plan)
    for group, values in (
        ("category", plan.categories), ("product", plan.products), ("region", plan.regions),
    ):
        if values is not None and group != skip:
            filters.append(_label_filter(SALES.c[LABEL_COLUMNS[group]], group, values))
    return filters


def _group_columns(source: FromClause, group: Dimension | None) -> tuple[ColumnElement, ...]:
    if group is None:
        return ()
    if group in LABEL_COLUMNS:
        return (source.c[LABEL_COLUMNS[group]],)
    if group == "day":
        return (source.c.order_date.label("day"),)
    year = cast(extract("year", source.c.order_date), Integer).label("year")
    if group == "year":
        return (year,)
    month = cast(extract("month", source.c.order_date), Integer)
    if group in {"quarter", "half_year"}:
        divisor = 3 if group == "quarter" else 6
        return (year, ((month - 1) // divisor + 1).label(group))
    return (year, month.label("month"))


def _revenue(source: FromClause) -> ColumnElement:
    return func.sum(source.c.quantity * source.c.unit_price).label("revenue")


def _metric(plan: AnalysisStep) -> Metric:
    return "units_sold" if plan.operation == "top_product" else plan.metric or "revenue"


def _aggregates(metric: Metric) -> tuple[list[ColumnElement], ColumnElement]:
    """Provide the exact aggregate components and the SQL sorting expression."""
    revenue = _revenue(SALES)
    if metric == "units_sold":
        units = func.sum(SALES.c.quantity).label("units_sold")
        return [revenue, units], units
    if metric in {"order_count", "average_order_value"}:
        count = func.count(func.distinct(SALES.c.order_id)).label("order_count")
        order = count if metric == "order_count" else revenue / func.nullif(count, 0)
        return [revenue, count], order
    if metric == "revenue_share":
        total = func.sum(revenue).over().label("total_revenue")
        return [revenue, total], revenue
    return [revenue], revenue


def _share_query(plan: AnalysisStep) -> Select:
    """Use one filtered revenue population for the numerator and denominator."""
    scoped = select(
        SALES.c.order_date, SALES.c.category, SALES.c.product_name, SALES.c.region,
        SALES.c.quantity, SALES.c.unit_price,
    ).where(*_filters(plan)).cte("scoped_sales")
    revenue = _revenue(scoped)
    total = select(revenue).scalar_subquery().label("total_revenue")
    if plan.region is not None:
        labels = lookup_labels("region", plan.region)
        selection = (
            func.lower(scoped.c.region) == plan.region.lower()
            if len(labels) == 1 else _label_filter(scoped.c.region, "region", labels)
        )
        return select(revenue, total).where(selection)
    dimensions = _group_columns(scoped, plan.group_by)
    direction = revenue.asc() if plan.sort == "asc" else revenue.desc()
    ranked = (
        select(revenue).group_by(*dimensions).order_by(direction, *dimensions)
        .limit(plan.top_n).subquery()
    )
    return select(func.sum(ranked.c.revenue).label("revenue"), total)


def _comparison_query(plan: AnalysisStep) -> Select:
    """Compare two explicit targets without turning absent rows into zero."""
    columns, _ = _aggregates(_metric(plan))
    if plan.operation == "group_comparison":
        group = plan.group_by
        assert group is not None
        targets = _comparison_targets(plan)
        column = SALES.c[LABEL_COLUMNS[group]]
        conditions = [[_label_filter(column, group, [label])] for label in targets]
        scope = _filters(plan, skip=group)
    else:
        assert plan.periods is not None
        conditions = [_date_filters(period) for period in plan.periods]
        scope = _filters(plan)
    comparison = union_all(*(
        select(literal(index).label("position"), *columns).select_from(SALES).where(*scope, *condition)
        for index, condition in enumerate(conditions)
    )).subquery()
    return select(comparison).order_by(comparison.c.position)


def _semantic_query(plan: AnalysisStep, spec: SemanticQuery) -> Select:
    columns = {name: measure_expression(SALES, name).label(name) for name in spec.measures}
    comparisons = {
        "eq": ColumnElement.__eq__, "gt": ColumnElement.__gt__, "gte": ColumnElement.__ge__,
        "lt": ColumnElement.__lt__, "lte": ColumnElement.__le__,
    }
    conditions = [
        comparisons[item.operator](field_expression(SALES, item.field), item.value)
        for item in spec.numeric_filters
    ]
    presence = func.count().label("matched")
    if spec.comparison is not None:
        target = spec.comparison
        shared = _filters(plan)
        if target.periods is not None:
            scopes = [_date_filters(period) for period in target.periods]
        else:
            assert target.dimension is not None and target.values is not None
            column = SALES.c[LABEL_COLUMNS[target.dimension]]
            scopes = [[_label_filter(column, target.dimension, [value])] for value in target.values]
        cohorts = union_all(*(
            select(literal(index).label("position"), presence, *columns.values())
            .select_from(SALES).where(*shared, *conditions, *scope)
            for index, scope in enumerate(scopes)
        )).subquery()
        return select(cohorts).order_by(cohorts.c.position)

    groups: dict[Dimension, tuple[ColumnElement, ...]] = {}
    for group in spec.dimensions:
        columns_for_group = _group_columns(SALES, group)
        known = known_labels(group)
        if known:
            column = columns_for_group[0]
            columns_for_group = (case(
                *((_label_filter(column, group, [value]), value) for value in known), else_=column,
            ).label(LABEL_COLUMNS[group]),)
        groups[group] = columns_for_group
    dimensions = [column for columns in groups.values() for column in columns]
    query = select(*dimensions, presence, *columns.values()).select_from(SALES).where(
        *_filters(plan), *conditions,
    )
    if dimensions:
        query = query.group_by(*dimensions)
        if spec.order_by is not None:
            metric = columns[spec.order_by.measure]
            query = query.order_by(metric.asc() if spec.order_by.direction == "asc" else metric.desc(), *dimensions)
        elif any(group in TIME_DIMENSIONS for group in spec.dimensions):
            timeline = next(group for group in spec.dimensions if group in TIME_DIMENSIONS)
            time_columns = groups[timeline]
            labels = [column for group, columns in groups.items() if group != timeline for column in columns]
            query = query.order_by(*(column.desc() for column in time_columns), *(column.desc() for column in labels))
        else:
            query = query.order_by(*dimensions)
    return query.limit(spec.limit or MAX_RESULT_ROWS + 1)


def build_query(plan: AnalysisStep) -> Select:
    """Combine dimensions, aggregates, filters and limits from the allowlists."""
    if plan.operation in {"clarify", "unsupported"}:
        raise ValueError("A non-analysis outcome cannot be queried.")
    if plan.semantic is not None:
        return _semantic_query(plan, plan.semantic)
    if plan.operation == "percentage_share":
        return _share_query(plan)
    if plan.operation in {"group_comparison", "period_comparison", "percentage_change"}:
        return _comparison_query(plan)

    group = LEGACY_GROUPS.get(plan.operation, plan.group_by)
    dimensions = _group_columns(SALES, group)
    columns, ranking = _aggregates(_metric(plan))
    query = select(*dimensions, *columns).select_from(SALES).where(*_filters(plan))
    if dimensions:
        query = query.group_by(*dimensions)
        if plan.operation == "monthly_revenue":
            query = query.order_by(*(column.desc() for column in dimensions))
        elif plan.operation == "top_product":
            query = query.order_by(ranking.desc(), columns[0].desc(), *dimensions)
        elif group in {"month", "year"} and plan.sort is None and plan.operation == "aggregate":
            # Keep the most recent periods in a bounded series, then reverse for display.
            query = query.order_by(*(column.desc() for column in dimensions))
        else:
            query = query.order_by(ranking.asc() if plan.sort == "asc" else ranking.desc(), *dimensions)
    limit = 1 if plan.operation == "top_product" else plan.top_n or MAX_RESULT_ROWS + 1
    return query.limit(limit)


def _ratio(numerator: Decimal, denominator: Decimal, scale: int = 1) -> Decimal:
    with localcontext() as context:
        context.prec = _precision(numerator, denominator)
        return numerator * scale / denominator


def _precision(first: Decimal, second: Decimal) -> int:
    return max(40, len(first.as_tuple().digits) + len(second.as_tuple().digits) + 12)


def _decimal(value: object) -> Decimal:
    return Decimal(str(value))


def _raw_value(record: RowMapping, metric: Metric) -> Decimal | None:
    # SUM is NULL without matching rows, while COUNT returns zero.
    if record["revenue"] is None:
        return None
    revenue = _decimal(record["revenue"])
    if metric == "average_order_value":
        count = _decimal(record["order_count"])
        return _ratio(revenue, count) if count else None
    if metric == "revenue_share":
        total = _decimal(record["total_revenue"]) if record["total_revenue"] is not None else Decimal(0)
        return _ratio(revenue, total, scale=100) if total else None
    return _decimal(record[metric])


def _formatted(value: Decimal, metric: str) -> str:
    with localcontext() as context:
        context.rounding = ROUND_HALF_UP
        return f"{value:.0f}" if metric in {"units_sold", "order_count"} else f"{value:.2f}"


def _period_label(period: TimeScope) -> str:
    if period.start_date is not None:
        return f"{period.start_date}/{period.end_date}"
    for key, prefix in (("month", ""), ("quarter", "Q"), ("half_year", "H")):
        value = getattr(period, key)
        if value is not None:
            if period.year is None:
                return f"{key}:{value}"
            suffix = f"{value:02d}" if key == "month" else f"{prefix}{value}"
            return f"{period.year:04d}-{suffix}"
    assert period.year is not None
    return f"{period.year:04d}"


def _comparison_targets(plan: AnalysisStep) -> list[str]:
    if plan.operation == "group_comparison":
        return {"category": plan.categories, "product": plan.products, "region": plan.regions}.get(
            plan.group_by or "",
        ) or []
    assert plan.periods is not None
    return [_period_label(period) for period in plan.periods]


def comparison_summary(
    baseline: Decimal, current: Decimal, metric: str, *, include_percent: bool,
) -> ComparisonResult:
    """Compute signed current-minus-baseline differences on unrounded values."""
    with localcontext() as context:
        context.prec = max(
            _precision(baseline, current),
            max(baseline.adjusted(), current.adjusted()) - min(
                int(baseline.as_tuple().exponent), int(current.as_tuple().exponent),
            ) + 12,
        )
        difference = current - baseline
        return ComparisonResult(
            difference=_formatted(difference, metric),
            percentage_change=_formatted(difference * 100 / baseline, "percentage_change")
            if include_percent and baseline else None,
            zero_baseline=include_percent and not baseline,
            direction="increase" if difference > 0 else "decrease" if difference < 0 else "unchanged",
        )


def _format_comparison(plan: AnalysisStep, records: Sequence[RowMapping]) -> AnalysisResult:
    metric = _metric(plan)
    group = plan.group_by or ""
    column = LABEL_COLUMNS[group] if plan.operation == "group_comparison" else "period"
    values = {record["position"]: _raw_value(record, metric) for record in records}
    rows = []
    amounts = []
    missing = []
    for index, target in enumerate(_comparison_targets(plan)):
        label = canonical_label(group, target)
        amount = values.get(index)
        if amount is None:
            missing.append(label)
        else:
            amounts.append(amount)
            rows.append({column: label, metric: _formatted(amount, metric)})
    summary = ComparisonResult(missing=missing)
    if len(amounts) == 2:
        summary = comparison_summary(
            amounts[0], amounts[1], metric, include_percent=plan.operation != "group_comparison",
        )
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows,
        outcome=("missing_data" if missing else "supported") if rows else "no_matching_records",
        comparison=summary,
    )


def _measure_text(amount: object, name: MeasureName) -> str:
    metric = "order_count" if MEASURES[name].unit == "count" else name
    return _formatted(_decimal(amount), metric)


def _semantic_comparison(
    plan: AnalysisStep, spec: SemanticQuery, records: Sequence[RowMapping],
) -> AnalysisResult:
    target = spec.comparison
    assert target is not None
    if target.periods is not None:
        labels = [_period_label(period) for period in target.periods]
        column = "period"
    else:
        assert target.dimension is not None and target.values is not None
        labels = [canonical_label(target.dimension, value) for value in target.values]
        column = LABEL_COLUMNS[target.dimension]
    populated = [row for row in records if row["matched"]]
    missing = [labels[row["position"]] for row in records if not row["matched"]]
    rows = [
        {column: labels[row["position"]], **{
            name: _measure_text(row[name], name) for name in spec.measures
        }}
        for row in populated
    ]
    changes: dict[MeasureName, ComparisonResult] = {
        name: comparison_summary(
            _decimal(populated[0][name]), _decimal(populated[1][name]),
            "order_count" if MEASURES[name].unit == "count" else name, include_percent=True,
        ) if len(populated) == 2 else ComparisonResult(missing=missing)
        for name in spec.measures
    }
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows, changes=changes,
        outcome=("missing_data" if missing else "supported") if rows else "no_matching_records",
    )


def _dimension_text(record: RowMapping, group: Dimension) -> tuple[str, str]:
    if group in LABEL_COLUMNS:
        column = LABEL_COLUMNS[group]
        return column, canonical_label(group, str(record[column]))
    if group == "day":
        return group, str(record[group])
    year = int(record["year"])
    if group == "year":
        return group, f"{year:04d}"
    period = int(record[group])
    suffix = {"quarter": f"Q{period}", "half_year": f"H{period}", "month": f"{period:02d}"}[group]
    return group, f"{year:04d}-{suffix}"


def _period_index(record: RowMapping, grain: str) -> int:
    if grain == "day":
        return date.fromisoformat(str(record[grain])).toordinal()
    if grain == "year":
        return int(record["year"])
    return int(record["year"]) * {"month": 12, "quarter": 4, "half_year": 2}[grain] + int(record[grain])


def _detect_changes(
    records: Sequence[RowMapping], rows: list[dict[str, str]], grain: Dimension, name: MeasureName,
) -> Literal["assessed", "insufficient_history", "zero_dispersion"]:
    """Flag unusual adjacent-period changes with the modified MAD z-score."""
    with localcontext() as context:
        context.prec = 40
        changes = [
            (index, _decimal(current[name]) - _decimal(previous[name]))
            for index, (previous, current) in enumerate(zip(records, records[1:]), start=1)
            if _period_index(current, grain) - _period_index(previous, grain) == 1
        ]
        if len(changes) < 6:
            return "insufficient_history"
        center = _decimal(median(value for _, value in changes))
        mad = _decimal(median(abs(value - center) for _, value in changes))
        if mad.is_zero():
            return "zero_dispersion"
        for index, value in changes:
            if Decimal("0.6745") * abs(value - center) / mad > Decimal("3.5"):
                rows[index]["anomaly_change"] = _measure_text(value, name)
    return "assessed"


def _format_semantic(plan: AnalysisStep, spec: SemanticQuery, records: Sequence[RowMapping]) -> AnalysisResult:
    if spec.comparison is not None:
        return _semantic_comparison(plan, spec, records)
    shown = [record for record in records[:MAX_RESULT_ROWS] if record["matched"]]
    if spec.order_by is None and any(group in TIME_DIMENSIONS for group in spec.dimensions):
        shown.reverse()
    rows = [
        {**dict(_dimension_text(record, group) for group in spec.dimensions), **{
            name: _measure_text(record[name], name) for name in spec.measures if record[name] is not None
        }}
        for record in shown
    ]
    anomaly = None
    if spec.anomaly_measure is not None:
        anomaly = _detect_changes(shown, rows, spec.dimensions[0], spec.anomaly_measure)
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows, anomaly_status=anomaly,
        outcome="supported" if rows else "no_matching_records", truncated=len(records) > MAX_RESULT_ROWS,
    )


def format_result(plan: AnalysisStep, records: Sequence[RowMapping]) -> AnalysisResult:
    """Serialize numerical results using the existing unlocalized string contract."""
    if plan.operation in {"group_comparison", "period_comparison", "percentage_change"}:
        return _format_comparison(plan, records)
    if plan.semantic is not None:
        return _format_semantic(plan, plan.semantic, records)
    metric = "revenue_share" if plan.operation == "percentage_share" else _metric(plan)
    group = LEGACY_GROUPS.get(plan.operation, plan.group_by)
    label_column = LABEL_COLUMNS.get(group or "")
    rows = []
    undefined_share = False
    for record in records[:MAX_RESULT_ROWS]:
        amount = _raw_value(record, metric)
        if amount is None:
            if metric == "revenue_share" and record["revenue"] is not None:
                undefined_share = True
            continue
        metric_key = "percentage_share" if metric == "revenue_share" else metric
        row = {metric_key: _formatted(amount, metric)}
        if metric == "revenue_share" or (
            metric == "units_sold" and plan.operation in {"top_product", "top_n"}
        ):
            row["revenue"] = _formatted(_decimal(record["revenue"]), "revenue")
        if metric == "revenue_share":
            row["total_revenue"] = _formatted(_decimal(record["total_revenue"]), "revenue")
            if plan.region is not None:
                row["region"] = plan.region
        if group == "month" and "month" in record:
            row["month"] = f"{int(record['year']):04d}-{int(record['month']):02d}"
        elif group == "year" and "year" in record:
            row["year"] = f"{int(record['year']):04d}"
        if label_column is not None and label_column in record:
            row[label_column] = record[label_column]
        rows.append(row)
    if plan.operation == "monthly_revenue" or (
        plan.operation == "aggregate" and group in {"month", "year"} and plan.sort is None
    ):
        rows.reverse()
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows,
        truncated=len(records) > MAX_RESULT_ROWS,
        outcome=("missing_data" if undefined_share else "no_matching_records") if not rows else "supported",
    )
