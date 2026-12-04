"""Build bounded, read-only sales aggregates from validated plans."""

from calendar import monthrange
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from statistics import median
from typing import Literal

from sqlalchemy import Integer, Select, case, cast, extract, func, literal, select, union_all
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql import ColumnElement, FromClause

from localization import canonical_label, known_labels, lookup_labels

from .analysis_runtime import execute_analysis_select
from .analytics_plan import (
    MAX_RESULT_ROWS, AnalysisEvidence, AnalysisResult, AnalysisStep, ComparisonResult, Group, Metric,
    CanonicalStep, LabelDimension, SemanticQuery, TimeScope, adapt_analysis_step,
)
from .sales_semantics import (
    LABEL_DIMENSIONS, MEASURES, TIME_DIMENSIONS, Dimension, MeasureName, average_order_value,
    field_expression, measure_expression,
)
from .sales_storage import DEMO_SALES

SALES = DEMO_SALES
QUERY_SOURCE: ContextVar[FromClause | None] = ContextVar("sales_query_source", default=None)


@contextmanager
def use_sales_source(source: FromClause) -> Iterator[None]:
    token = QUERY_SOURCE.set(source)
    try:
        yield
    finally:
        QUERY_SOURCE.reset(token)


def _sales() -> FromClause:
    source = QUERY_SOURCE.get()
    return SALES if source is None else source

LABEL_COLUMNS = LABEL_DIMENSIONS
LEGACY_GROUPS: dict[str, Group] = {
    "top_product": "product",
    "revenue_by_category": "category",
    "revenue_by_region": "region",
    "monthly_revenue": "month",
}


def _calendar_months(scope: TimeScope) -> tuple[int, int]:
    first, last = 1, 12
    if scope.month is not None:
        first = last = scope.month
    elif scope.quarter is not None:
        first, last = 3 * scope.quarter - 2, 3 * scope.quarter
    elif scope.half_year is not None:
        first, last = 6 * scope.half_year - 5, 6 * scope.half_year
    return first, last


def _date_bounds(scope: TimeScope) -> tuple[date, date] | None:
    if scope.start_date is not None and scope.end_date is not None:
        return scope.start_date, scope.end_date
    if scope.year is None:
        return None
    first, last = _calendar_months(scope)
    return date(scope.year, first, 1), date(scope.year, last, monthrange(scope.year, last)[1])


def _date_filters(scope: TimeScope) -> list[ColumnElement[bool]]:
    bounds = _date_bounds(scope)
    if bounds is not None:
        return [_sales().c.order_date.between(*bounds)]
    first, last = _calendar_months(scope)
    if (first, last) != (1, 12):
        return [extract("month", _sales().c.order_date).between(first, last)]
    return []


def _label_filter(clause: ColumnElement, group: str, values: Sequence[str]) -> ColumnElement[bool]:
    labels = list(dict.fromkeys(label for value in values for label in lookup_labels(group, value)))
    return func.lower(clause).in_([label.lower() for label in labels]) | clause.in_(labels)


def find_entity_candidates(
    connection: Connection, dimension: LabelDimension, value: str, limit: int,
) -> list[str]:
    """Resolve catalog aliases and look up bounded exact or prefix matches."""
    if len(lookup_labels(dimension, value)) > 1 or value in known_labels(dimension):
        return [canonical_label(dimension, value)]
    column = _sales().c[LABEL_COLUMNS[dimension]]
    exact = _label_filter(column, dimension, [value])
    matches = execute_analysis_select(
        connection,
        select(column, exact.label("exact_match")).distinct()
        .where(func.length(column) <= 100, exact | column.istartswith(value, autoescape=True))
        .order_by(exact.desc(), column).limit(limit + 1),
    ).all()
    exact_values = [label for label, is_exact in matches if is_exact]
    candidates = exact_values or [label for label, _ in matches]
    distinct = {}
    for label in candidates:
        canonical = canonical_label(dimension, label)
        distinct.setdefault(canonical.casefold(), canonical)
    return list(distinct.values())[:limit]


def _filters(step: CanonicalStep) -> list[ColumnElement[bool]]:
    filters = _date_filters(step.period)
    filters.extend(
        _label_filter(_sales().c[LABEL_COLUMNS[group]], group, values)
        for group, values in step.label_filters.items()
    )
    operators = {
        "eq": ColumnElement.__eq__, "gt": ColumnElement.__gt__, "gte": ColumnElement.__ge__,
        "lt": ColumnElement.__lt__, "lte": ColumnElement.__le__,
    }
    filters.extend(
        operators[item.operator](field_expression(_sales(), item.field), item.value)
        for item in step.numeric_filters
    )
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


def _metric(plan: AnalysisStep) -> Metric:
    return "units_sold" if plan.operation == "top_product" else plan.metric or "revenue"


def _group_expressions(
    source: FromClause, step: CanonicalStep,
) -> dict[Dimension, tuple[ColumnElement, ...]]:
    groups: dict[Dimension, tuple[ColumnElement, ...]] = {}
    for group in step.dimensions:
        columns = _group_columns(source, group)
        known = known_labels(group) if step.label_grouping == "canonical" else ()
        if known:
            column = columns[0]
            columns = (case(
                *((_label_filter(column, group, [value]), value) for value in known),
                else_=column,
            ).label(LABEL_COLUMNS[group]),)
        groups[group] = columns
    return groups


def _ordering(
    step: CanonicalStep, groups: dict[Dimension, tuple[ColumnElement, ...]],
    measures: dict[MeasureName, ColumnElement],
) -> tuple[ColumnElement, ...]:
    columns = {**groups, **{key: (value,) for key, value in measures.items()}}
    primary = tuple(
        column.desc() if sort.direction == "desc" else column.asc()
        for sort in step.order_by for column in columns[sort.key]
    )
    used = {sort.key for sort in step.order_by}
    timeline: list[Dimension] = [key for key in groups if key in TIME_DIMENSIONS]
    chronological = not primary and bool(timeline)
    ties: list[Dimension] = [*timeline, *(key for key in groups if key not in TIME_DIMENSIONS)]
    return primary + tuple(
        column.desc() if chronological else column.asc()
        for key in (ties if chronological else groups) if key not in used
        for column in groups[key]
    )


def _share_query(step: CanonicalStep) -> Select:
    """Calculate a selected numerator while retaining the entire filtered denominator."""
    reference = step.reference
    assert reference is not None
    scoped = select(_sales()).where(*_filters(step)).cte("scoped_sales")
    revenue = measure_expression(scoped, "revenue")
    total = select(revenue).scalar_subquery().label("total_revenue")
    if reference.region is not None:
        region = reference.region
        selection = (
            func.lower(scoped.c.region) == region.lower()
            if len(lookup_labels("region", region)) == 1
            else _label_filter(scoped.c.region, "region", [region])
        )
        return select(revenue.label("revenue"), total).where(selection)
    groups = _group_expressions(scoped, step)
    dimensions = [column for columns in groups.values() for column in columns]
    ranked = (
        select(revenue.label("revenue")).group_by(*dimensions)
        .order_by(*_ordering(step, groups, {"revenue": revenue, "revenue_share": revenue}))
        .limit(step.limit).subquery()
    )
    return select(func.sum(ranked.c.revenue).label("revenue"), total)


def _comparison_query(
    step: CanonicalStep, columns: list[ColumnElement], filters: list[ColumnElement[bool]],
) -> Select:
    """Compare two explicit targets with the same shared filters."""
    target = step.comparison
    assert target is not None
    if target.periods is not None:
        scopes = [_date_filters(period) for period in target.periods]
    else:
        assert target.dimension is not None and target.values is not None
        column = _sales().c[LABEL_COLUMNS[target.dimension]]
        scopes = [[_label_filter(column, target.dimension, [value])] for value in target.values]
    group_columns = [
        column for columns_for_group in _group_expressions(_sales(), step).values() for column in columns_for_group
    ]
    cohorts = union_all(*(
        select(literal(index).label("position"), *group_columns, *columns)
        .select_from(_sales()).where(*filters, *scope).group_by(*group_columns)
        for index, scope in enumerate(scopes)
    )).subquery()
    if group_columns:
        keys = [cohorts.c[column.key] for column in group_columns]
        output_columns = ["matched", *step.measures]
        if "revenue_share" in step.measures:
            output_columns.append("total_revenue")
        if "units_share" in step.measures:
            output_columns.append("total_units")
        paired = select(
            *keys, *(
                func.max(case((cohorts.c.position == index, cohorts.c[name]))).label(f"{name}_{side}")
                for index, side in enumerate(("baseline", "current"))
                for name in output_columns
            ),
        ).group_by(*keys).subquery()
        ordering = []
        for sort in step.order_by:
            if sort.key in LABEL_COLUMNS:
                value = paired.c[LABEL_COLUMNS[sort.key]]
            else:
                first, last = paired.c[f"{sort.key}_baseline"], paired.c[f"{sort.key}_current"]
                value = last - first
                if (target.sort_change or target.change) == "percent" and MEASURES[sort.key].unit != "percent":
                    value = value / func.nullif(first, 0)
            ordering.append((value.desc() if sort.direction == "desc" else value.asc()).nulls_last())
        return select(paired).order_by(*ordering, *(paired.c[key.key] for key in keys)).limit(
            step.limit or MAX_RESULT_ROWS + 1,
        )
    return select(cohorts).order_by(cohorts.c.position)


def build_query(plan: AnalysisStep | CanonicalStep) -> Select:
    """Compile a canonical step, adapting older callers at the boundary."""
    if isinstance(plan, AnalysisStep):
        if plan.operation in {"clarify", "unsupported"}:
            raise ValueError("A non-analysis outcome cannot be queried.")
        plan = adapt_analysis_step(plan)
    if plan.reference is not None and plan.reference.selection != "each_group":
        return _share_query(plan)

    measures: dict[MeasureName, ColumnElement] = {}
    for name in plan.measures:
        measures[name] = measure_expression(_sales(), name).label(name)
    columns = [func.count().label("matched"), *measures.values()]
    if "average_order_value" in measures:
        for name in ("revenue", "order_count"):
            if name not in measures:
                columns.append(measure_expression(_sales(), name).label(name))
    if "revenue_share" in measures:
        columns.append(
            func.sum(measure_expression(_sales(), "revenue")).over().label("total_revenue"),
        )
    if "units_share" in measures:
        columns.append(func.sum(measure_expression(_sales(), "units_sold")).over().label("total_units"))
    filters = _filters(plan)
    if plan.comparison is not None:
        return _comparison_query(plan, columns, filters)
    groups = _group_expressions(_sales(), plan)
    dimensions = [column for group in groups.values() for column in group]
    query = select(*dimensions, *columns).select_from(_sales()).where(*filters)
    if dimensions:
        query = query.group_by(*dimensions).order_by(*_ordering(plan, groups, measures))
    return query.limit(plan.limit or MAX_RESULT_ROWS + 1)


def read_date_coverage(connection: Connection) -> tuple[date | None, date | None]:
    """Read the observed date bounds in the same snapshot as the analysis."""
    first, last = execute_analysis_select(
        connection, select(func.min(_sales().c.order_date), func.max(_sales().c.order_date)),
    ).one()
    return first, last


def build_evidence(
    step: CanonicalStep, records: Sequence[RowMapping], coverage: tuple[date | None, date | None],
) -> AnalysisEvidence:
    first, last = coverage
    scopes = step.comparison.periods if step.comparison and step.comparison.periods else [step.period]
    outside = first is not None and last is not None and any(
        bounds[0] < first or bounds[1] > last
        for scope in scopes if (bounds := _date_bounds(scope)) is not None
    )
    evidence = AnalysisEvidence(
        dataset_start=first, dataset_end=last, outside_date_coverage=outside,
    )
    if step.comparison is not None and step.dimensions:
        target = step.comparison
        evidence.comparison_labels = (
            [_period_label(period) for period in target.periods] if target.periods else
            [canonical_label(target.dimension, value) for value in target.values or []]
        )
    if records and step.reference is not None:
        row = records[0]
        if row.get("total_revenue") is not None:
            evidence.denominators["revenue"] = _formatted(_decimal(row["total_revenue"]), "revenue")
        if row.get("total_units") is not None:
            evidence.denominators["units_sold"] = _formatted(_decimal(row["total_units"]), "units_sold")
        for metric, column in (("revenue", "total_revenue"), ("units_sold", "total_units")):
            for side in ("baseline", "current"):
                value = next((record[f"{column}_{side}"] for record in records
                              if record.get(f"{column}_{side}") is not None), None)
                if value is not None:
                    evidence.denominators[f"{metric}_{side}"] = _formatted(_decimal(value), metric)
    return evidence


def _ratio(numerator: Decimal, denominator: Decimal, scale: int = 1) -> Decimal:
    with localcontext() as context:
        context.prec = _precision(numerator, denominator)
        return numerator * scale / denominator


def _precision(first: Decimal, second: Decimal) -> int:
    return max(40, len(first.as_tuple().digits) + len(second.as_tuple().digits) + 12)


def _decimal(value: object) -> Decimal:
    return Decimal(str(value))


def _raw_value(record: RowMapping, metric: Metric) -> Decimal | None:
    if "matched" in record and not record["matched"]:
        return None
    if metric == "average_order_value":
        count = _decimal(record["order_count"])
        return average_order_value(_decimal(record["revenue"]), count)
    if metric == "revenue_share":
        revenue, total = record["revenue"], record["total_revenue"]
        return _ratio(_decimal(revenue), _decimal(total), scale=100) if revenue is not None and total else None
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
    if spec.dimensions:
        return _grouped_comparison(plan, spec, records)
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
            "order_count" if MEASURES[name].unit == "count" else name,
            include_percent=spec.comparison_change != "absolute",
        ) if len(populated) == 2 else ComparisonResult(missing=missing)
        for name in spec.measures
    }
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows, changes=changes,
        outcome=("missing_data" if missing else "supported") if rows else "no_matching_records",
    )


def _grouped_comparison(
    plan: AnalysisStep, spec: SemanticQuery, records: Sequence[RowMapping],
) -> AnalysisResult:
    rows = []
    for record in records[:MAX_RESULT_ROWS]:
        row = dict(_dimension_text(record, group) for group in spec.dimensions)
        for metric in spec.measures:
            first, last = (record[f"{metric}_{side}"] for side in ("baseline", "current"))
            if first is not None:
                row[f"{metric}_baseline"] = _measure_text(first, metric)
            if last is not None:
                row[f"{metric}_current"] = _measure_text(last, metric)
            if first is None or last is None:
                continue
            is_share = MEASURES[metric].unit == "percent"
            change = comparison_summary(
                _decimal(first), _decimal(last),
                "order_count" if MEASURES[metric].unit == "count" else metric,
                include_percent=not is_share and spec.comparison_change != "absolute",
            )
            if change.difference is not None and (is_share or spec.comparison_change != "percent"):
                suffix = "percentage_points" if is_share else "difference"
                row[f"{metric}_{suffix}"] = change.difference
            if change.percentage_change is not None:
                row[f"{metric}_percentage_change"] = change.percentage_change
        rows.append(row)
    incomplete = any(
        record[f"{metric}_{side}"] is None
        for record in records[:MAX_RESULT_ROWS] for metric in spec.measures for side in ("baseline", "current")
    )
    return AnalysisResult(
        plan=plan, status="ok" if rows else "no_data", rows=rows,
        outcome="no_matching_records" if not rows else "missing_data" if incomplete else "supported",
        truncated=len(records) > MAX_RESULT_ROWS,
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
    if spec.share_selection is not None:
        row = records[0] if records else None
        share = _raw_value(row, "revenue_share") if row is not None else None
        values = {"revenue_share": _formatted(share, "revenue_share")} if share is not None else {}
        if row is not None and row["revenue"] is not None and "revenue" in spec.measures:
            values["revenue"] = _measure_text(row["revenue"], "revenue")
        return AnalysisResult(
            plan=plan, status="ok" if values else "no_data", rows=[values] if values else [],
            outcome="supported" if values else "no_matching_records",
        )
    if spec.comparison is not None:
        return _semantic_comparison(plan, spec, records)
    shown = [record for record in records[:MAX_RESULT_ROWS] if record["matched"]]
    if spec.order_by is None and not spec.sort_keys and any(group in TIME_DIMENSIONS for group in spec.dimensions):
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
