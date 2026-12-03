"""Validate the structured analysis operations before any database access."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from localization import Language, canonical_label

from .sales_semantics import MEASURES, TIME_DIMENSIONS, Dimension, MeasureName, NumericField

MAX_TOP_N = 20
MAX_RESULT_ROWS = 50
MAX_ADDITIONAL_ANALYSES = 2
MAX_RANGE_DAYS = 3660

Metric = Literal["revenue", "units_sold", "order_count", "average_order_value", "revenue_share"]
Group = Literal["category", "product", "region", "month", "year"]
Operation = Literal[
    "total_revenue", "top_product", "revenue_by_category", "revenue_by_region",
    "monthly_revenue", "top_n", "percentage_share", "aggregate", "group_comparison",
    "period_comparison", "percentage_change", "semantic", "clarify", "unsupported",
]
ClarificationReason = Literal[
    "ranking_metric_required", "product_ranking_metric_required",
    "metric_required", "period_required", "comparison_targets_required",
    "entity_required", "denominator_required",
]
Reason = ClarificationReason | Literal[
    "net_profit", "forecast", "invalid_parameters", "other",
]
Outcome = Literal["supported", "ambiguous", "missing_data", "no_matching_records", "unsupported"]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
LabelFilter = Annotated[list[Label], Field(min_length=1, max_length=8)]
CalendarYear = Annotated[int, Field(strict=True, ge=1, le=9999)]
CalendarMonth = Annotated[int, Field(strict=True, ge=1, le=12)]
ISODate = Annotated[date, Field(strict=True)]


class TimeScope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: CalendarYear | None = None
    month: CalendarMonth | None = Field(default=None, exclude_if=lambda value: value is None)
    quarter: Annotated[int, Field(strict=True, ge=1, le=4)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    half_year: Annotated[int, Field(strict=True, ge=1, le=2)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    start_date: ISODate | None = Field(default=None, exclude_if=lambda value: value is None)
    end_date: ISODate | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_date_range(self) -> Self:
        if sum(value is not None for value in (self.month, self.quarter, self.half_year)) > 1:
            raise ValueError("Use only one of month, quarter, and half_year.")
        if self.start_date is None and self.end_date is None:
            return self
        if self.start_date is None or self.end_date is None:
            raise ValueError("A date range requires both dates.")
        if any(value is not None for value in (self.year, self.month, self.quarter, self.half_year)):
            raise ValueError("Use a date range or calendar filters, not both.")
        if self.end_date < self.start_date:
            raise PydanticCustomError("plan_rule", "Dates must be ordered.", {"field": "end_date"})
        if self.end_date - self.start_date >= timedelta(days=MAX_RANGE_DAYS):
            raise PydanticCustomError(
                "plan_budget", "The date range exceeds the day limit.", {"field": "end_date"},
            )
        return self


class ComparisonPeriod(TimeScope):
    @model_validator(mode="after")
    def require_period(self) -> Self:
        if all(value is None for value in (self.year, self.month, self.quarter, self.half_year, self.start_date)):
            raise ValueError("A comparison period requires a calendar filter or a date range.")
        return self


class NumericFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: NumericField
    operator: Literal["eq", "gt", "gte", "lt", "lte"]
    value: Annotated[
        Decimal, Field(ge=0, le=1_000_000_000_000, allow_inf_nan=False, max_digits=32, decimal_places=18),
    ]


class SemanticSort(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measure: MeasureName
    direction: Literal["asc", "desc"]


class SemanticComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: Literal["product", "category", "region"] | None = None
    values: Annotated[list[Label], Field(min_length=2, max_length=2)] | None = None
    periods: Annotated[list[ComparisonPeriod], Field(min_length=2, max_length=2)] | None = None

    @model_validator(mode="after")
    def validate_targets(self) -> Self:
        if self.periods is not None:
            if self.dimension is not None or self.values is not None or self.periods[0] == self.periods[1]:
                raise ValueError("Provide two distinct periods without label targets.")
        else:
            dimension, values = self.dimension, self.values
            if dimension is None or values is None or len({
                canonical_label(dimension, label).casefold() for label in values
            }) != 2:
                raise ValueError("Provide a dimension and two distinct values.")
        return self


SortKey = Dimension | MeasureName


class PlanSort(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: SortKey
    direction: Literal["asc", "desc"]


class SemanticQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measures: Annotated[list[MeasureName], Field(min_length=1, max_length=4)]
    dimensions: Annotated[list[Dimension], Field(max_length=3)] = Field(default_factory=list)
    numeric_filters: Annotated[list[NumericFilter], Field(max_length=4)] = Field(default_factory=list)
    order_by: SemanticSort | None = None
    sort_keys: Annotated[list[PlanSort], Field(max_length=7)] = Field(
        default_factory=list, exclude_if=lambda value: not value,
    )
    share_selection: Literal["combined_ranking", "named_region"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    share_subject: Label | None = Field(default=None, exclude_if=lambda value: value is None)
    limit: Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_N)] | None = None
    comparison: SemanticComparison | None = None
    comparison_change: Literal["absolute", "percent"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    comparison_sort_change: Literal["absolute", "percent"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    anomaly_measure: MeasureName | None = None

    @model_validator(mode="after")
    def validate_composition(self) -> Self:
        if len(set(self.measures)) != len(self.measures) or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("Measures and dimensions must be distinct.")
        time_count = sum(item in TIME_DIMENSIONS for item in self.dimensions)
        if time_count > 1:
            raise ValueError("Use a single time grain.")
        has_share = any(MEASURES[name].unit == "percent" for name in self.measures)
        if has_share and not self.dimensions and self.share_selection != "named_region":
            raise ValueError("Shares require grouping.")
        if self.order_by and (not self.dimensions or self.order_by.measure not in self.measures):
            raise ValueError("Sort by a selected measure on a grouped query.")
        keys = {sort.key for sort in self.sort_keys}
        if self.sort_keys and (
            not self.dimensions or len(keys) != len(self.sort_keys)
            or keys - (set(self.measures) | set(self.dimensions))
        ):
            raise ValueError("Sort by distinct selected measures or dimensions.")
        if self.share_selection is not None and (
            "revenue_share" not in self.measures or set(self.measures) - {"revenue", "revenue_share"}
            or self.comparison is not None or self.anomaly_measure is not None
            or (self.share_selection == "named_region" and (not self.share_subject or self.dimensions))
            or (self.share_selection == "combined_ranking" and (self.share_subject or self.limit is None))
        ):
            raise ValueError("Provide a valid named or ranked revenue share.")
        if self.share_subject is not None and self.share_selection is None:
            raise ValueError("A share subject requires a selection.")
        if self.limit is not None and not (self.order_by or self.sort_keys):
            raise ValueError("A ranking limit requires sorting.")
        if self.comparison is not None and (time_count or self.anomaly_measure is not None):
            raise ValueError("Comparisons may use label groups without anomaly detection.")
        if self.comparison_change is not None and self.comparison is None:
            raise ValueError("A change display requires comparison targets.")
        if self.comparison_sort_change is not None and (self.comparison is None or not self.dimensions):
            raise ValueError("A change sort requires grouped comparison targets.")
        if self.anomaly_measure is not None and (
            self.anomaly_measure not in self.measures or MEASURES[self.anomaly_measure].unit == "percent"
            or len(self.dimensions) != 1 or time_count != 1 or self.order_by is not None
        ):
            raise ValueError("Anomalies require a direct measure and one chronological time dimension.")
        return self


class AnalysisSpec(TimeScope):
    operation: Operation
    categories: LabelFilter | None = None
    regions: LabelFilter | None = None
    products: LabelFilter | None = Field(default=None, exclude_if=lambda value: value is None)
    top_n: Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_N)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    group_by: Group | None = Field(default=None, exclude_if=lambda value: value is None)
    metric: Metric | None = Field(default=None, exclude_if=lambda value: value is None)
    region: Label | None = Field(default=None, exclude_if=lambda value: value is None)
    sort: Literal["asc", "desc"] | None = Field(default=None, exclude_if=lambda value: value is None)
    periods: Annotated[list[ComparisonPeriod], Field(min_length=2, max_length=2)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    reason: Reason | None = Field(default=None, exclude_if=lambda value: value is None)
    semantic: SemanticQuery | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_operation_fields(self) -> Self:
        has_scope = any(value is not None for value in (
            self.year, self.month, self.quarter, self.half_year, self.start_date,
            self.categories, self.regions, self.products,
        ))
        if self.operation == "semantic":
            if self.semantic is None or any(value is not None for value in (
                self.top_n, self.group_by, self.region, self.metric, self.sort, self.periods, self.reason,
            )):
                raise ValueError("A semantic analysis requires semantic components without legacy plan fields.")
            comparison = self.semantic.comparison
            if comparison and comparison.periods and any(value is not None for value in (
                self.year, self.month, self.quarter, self.half_year, self.start_date,
            )):
                raise ValueError("Use either comparison periods or one shared calendar filter.")
            return self
        if self.semantic is not None:
            raise ValueError("Semantic components require the semantic operation.")
        if self.operation in {"clarify", "unsupported"}:
            reasons = get_args(ClarificationReason) if self.operation == "clarify" else {
                None, "net_profit", "forecast", "invalid_parameters", "other",
            }
            if self.reason not in reasons or has_scope or any(value is not None for value in (
                self.top_n, self.group_by, self.region, self.metric, self.sort, self.periods,
            )):
                raise ValueError("A non-analysis outcome only accepts a matching reason.")
            return self

        if self.reason is not None:
            raise ValueError("An executable plan cannot specify a reason.")
        if self.operation not in {"period_comparison", "percentage_change"} and self.periods is not None:
            raise ValueError("Comparison periods require a period operation.")
        if self.operation != "percentage_share" and self.region is not None:
            raise ValueError("A share subject requires a revenue share operation.")
        if self.operation not in {"top_n", "percentage_share"} and self.top_n is not None:
            raise ValueError("A ranking size requires a ranking operation.")

        if self.operation == "top_n":
            if self.top_n is None or self.group_by is None:
                raise ValueError("A ranking requires a size and grouping.")
        elif self.operation == "percentage_share":
            if self.metric not in {None, "revenue", "revenue_share"}:
                raise ValueError("Percentage share requires revenue.")
            if self.region is None:
                if self.top_n is None or self.group_by is None:
                    raise ValueError("A ranked share requires a size and grouping.")
            elif any(value is not None for value in (self.top_n, self.group_by, self.sort)):
                raise ValueError("A named share cannot also specify a ranking.")
        elif self.operation == "aggregate":
            if self.metric is None or (self.group_by is None and (
                self.sort is not None or self.metric == "revenue_share"
            )):
                raise ValueError("An aggregate needs a metric, with grouping for sorting or share.")
        elif self.operation == "group_comparison":
            if self.group_by not in {"category", "product", "region"} or self.sort is not None:
                raise ValueError("A group comparison requires a named group and preserves target order.")
            targets = {
                "category": self.categories, "product": self.products, "region": self.regions,
            }[self.group_by]
            if targets is None or len({
                canonical_label(self.group_by, target).casefold() for target in targets
            }) != 2 or len(targets) != 2:
                raise ValueError("A group comparison requires two distinct targets.")
            if self.metric in {None, "revenue_share"}:
                raise ValueError("A comparison requires a direct metric.")
        elif self.operation in {"period_comparison", "percentage_change"}:
            if (
                self.periods is None or self.periods[0] == self.periods[1]
                or any(value is not None for value in (
                    self.year, self.month, self.quarter, self.half_year, self.start_date, self.group_by, self.sort,
                ))
                or self.metric in {None, "revenue_share"}
            ):
                raise ValueError("A period comparison needs two distinct periods and one direct metric.")
        elif any(value is not None for value in (self.group_by, self.metric, self.sort)):
            raise ValueError("Legacy operations use their original metric and grouping.")
        return self


class AnalysisStep(AnalysisSpec):
    language: Language


class AnalysisPlan(AnalysisStep):
    additional_analyses: Annotated[
        list[AnalysisSpec], Field(max_length=MAX_ADDITIONAL_ANALYSES),
    ] | None = None


LabelDimension = Literal["category", "product", "region"]


class ShareReference(BaseModel):
    """Define the numerator selection against the full filtered total."""

    model_config = ConfigDict(extra="forbid")

    denominator: Literal["filtered_total"] = "filtered_total"
    selection: Literal["each_group", "combined_ranking", "named_region"]
    region: Label | None = None

    @model_validator(mode="after")
    def validate_region(self) -> Self:
        if (self.selection == "named_region") != (self.region is not None):
            raise ValueError("Only a named region share takes a region reference.")
        return self


class PlanComparison(SemanticComparison):
    """Keep targets in baseline-then-current order and describe the requested change."""

    change: Literal["absolute", "percent", "both"]
    sort_change: Literal["absolute", "percent"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class CanonicalStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measures: Annotated[list[MeasureName], Field(min_length=1, max_length=4)]
    dimensions: Annotated[list[Dimension], Field(max_length=3)] = Field(default_factory=list)
    label_filters: dict[LabelDimension, LabelFilter] = Field(default_factory=dict)
    numeric_filters: Annotated[list[NumericFilter], Field(max_length=4)] = Field(
        default_factory=list,
    )
    period: TimeScope = Field(default_factory=TimeScope)
    order_by: Annotated[list[PlanSort], Field(max_length=7)] = Field(default_factory=list)
    limit: Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_N)] | None = None
    reverse_rows: bool = False
    label_grouping: Literal["canonical", "stored"] = "canonical"
    reference: ShareReference | None = None
    comparison: PlanComparison | None = None
    anomaly_measure: MeasureName | None = None

    @model_validator(mode="after")
    def validate_composition(self) -> Self:
        measures, dimensions = set(self.measures), set(self.dimensions)
        time_dimensions = dimensions.intersection(TIME_DIMENSIONS)
        sort_keys = {sort.key for sort in self.order_by}
        if len(measures) != len(self.measures):
            raise PydanticCustomError("plan_rule", "Measures must be distinct.", {"field": "measures"})
        if len(dimensions) != len(self.dimensions):
            raise PydanticCustomError("plan_rule", "Dimensions must be distinct.", {"field": "dimensions"})
        if len(time_dimensions) > 1:
            raise ValueError("Use a single time grain.")
        if any(dimensions.difference(MEASURES[name].allowed_dimensions) for name in self.measures):
            raise ValueError("A selected measure does not permit every requested dimension.")
        if len(sort_keys) != len(self.order_by) or sort_keys - (measures | dimensions):
            raise PydanticCustomError(
                "plan_rule", "Sort by distinct selected measures or dimensions.", {"field": "order_by"},
            )
        if self.order_by and not dimensions:
            raise ValueError("Sorting requires grouping.")
        if self.limit is not None and (not dimensions or not self.order_by):
            raise ValueError("A ranking limit requires grouping and sorting.")
        if self.reverse_rows and not (time_dimensions and self.order_by):
            raise ValueError("Reversing rows requires a sorted time dimension.")
        share_measures = {name for name in self.measures if MEASURES[name].unit == "percent"}
        if bool(share_measures) != (self.reference is not None):
            raise PydanticCustomError(
                "plan_rule", "Share measures require a denominator reference.", {"field": "reference"},
            )
        if self.reference is not None:
            if self.reference.selection != "each_group" and measures - {"revenue", "revenue_share"}:
                raise ValueError("Selected revenue shares support revenue and revenue share.")
            if self.reference.selection == "named_region":
                if dimensions or share_measures != {"revenue_share"}:
                    raise ValueError("A named region share requires ungrouped revenue share.")
            elif not dimensions:
                raise ValueError("Group shares require dimensions.")
            elif self.reference.selection == "combined_ranking" and (
                self.limit is None or share_measures != {"revenue_share"}
            ):
                raise ValueError("A combined revenue share requires a bounded ranking.")
        if self.comparison is not None:
            if (
                time_dimensions or self.anomaly_measure is not None
                or (self.reference is not None and self.reference.selection != "each_group")
                or self.comparison.dimension in dimensions
            ):
                raise ValueError("Use independent label groups for cohort comparisons.")
            if self.comparison.periods is not None and self.period != TimeScope():
                raise ValueError("Comparison periods replace the shared period.")
            if self.comparison.sort_change and not any(sort.key in measures for sort in self.order_by):
                raise ValueError("A change sort requires ordering by a measure.")
        if self.anomaly_measure is not None and (
            self.anomaly_measure not in measures or self.anomaly_measure in share_measures
            or len(dimensions) != 1 or not time_dimensions
            or any(sort.key in measures for sort in self.order_by)
        ):
            raise ValueError("Anomalies require a direct measure and a chronological series.")
        return self


class AnalyzeIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["analyze"] = "analyze"
    steps: Annotated[list[CanonicalStep], Field(min_length=1, max_length=1 + MAX_ADDITIONAL_ANALYSES)]


class ClarifyIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["clarify"] = "clarify"
    reason: ClarificationReason


class UnsupportedIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["unsupported"] = "unsupported"
    reason: Literal["net_profit", "forecast", "invalid_parameters", "other"] | None = None


class CanonicalPlan(BaseModel):
    """Versioned internal contract independent of the legacy API response."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1"]
    language: Language
    intent: Annotated[
        AnalyzeIntent | ClarifyIntent | UnsupportedIntent, Field(discriminator="kind"),
    ]


@dataclass(frozen=True)
class PlanIssue:
    """A provider validation issue with a bounded, client-safe field path."""

    stage: Literal["format", "business_rule", "context", "budget"]
    code: str
    path: str
    repairable: bool = True


def plan_issues(error: ValidationError, *, repair_literals: bool = False) -> list[PlanIssue]:
    models = (
        AnalysisPlan, AnalysisSpec, CanonicalPlan, AnalyzeIntent, ClarifyIntent, CanonicalStep,
        PlanSort, ShareReference, PlanComparison, SemanticQuery, SemanticSort, NumericFilter, TimeScope,
    )
    fields = {name for model in models for name in model.model_fields} | {
        "analyze", "clarify", "unsupported", "follow_up", "source", "inherit", "choice",
        "options", "step", "label", "category", "product", "region",
        "action", "queries", "filters", "sort_by", "share", "subject", "alternatives", "changes", "option",
        "unresolved", "query", "ranking", "by", "then_by",
    }
    issues = []
    for item in error.errors(include_url=False, include_input=False):
        parts = [
            str(part) for part in item["loc"]
            if isinstance(part, int) or part in fields
        ]
        field = item.get("ctx", {}).get("field")
        if isinstance(field, str) and field in fields:
            parts.append(field)
        path = ".".join(parts) or "plan"
        kind = item["type"]
        if kind in {"plan_budget", "too_long", "decimal_max_digits", "decimal_max_places"} or (
            kind in {"less_than_equal", "greater_than_equal"} and parts
            and parts[-1] in {"limit", "top_n"}
        ):
            issues.append(PlanIssue("budget", "plan_budget_exceeded", path, repairable=False))
        elif kind in {"plan_rule", "value_error"}:
            issues.append(PlanIssue("business_rule", "plan_rule_conflict", path))
        else:
            issues.append(PlanIssue(
                "format", "invalid_plan_format", path,
                repairable=kind not in {"extra_forbidden", "union_tag_invalid", "json_invalid"}
                and (kind != "literal_error" or repair_literals),
            ))
    return issues[:4]


_FIXED_GROUPS: dict[Operation, Group] = {
    "top_product": "product",
    "revenue_by_category": "category",
    "revenue_by_region": "region",
    "monthly_revenue": "month",
}


def adapt_analysis_step(spec: AnalysisSpec) -> CanonicalStep:
    """Preserve the scope, ranking and references of a validated executable step."""
    period = TimeScope.model_validate(spec.model_dump(include=set(TimeScope.model_fields)))
    filters: dict[LabelDimension, LabelFilter] = {}
    if spec.categories is not None:
        filters["category"] = spec.categories
    if spec.products is not None:
        filters["product"] = spec.products
    if spec.regions is not None:
        filters["region"] = spec.regions

    semantic = spec.semantic
    if semantic is not None:
        order = list(semantic.sort_keys)
        if not order and semantic.order_by is not None:
            order.append(PlanSort(key=semantic.order_by.measure, direction=semantic.order_by.direction))
        timeline: list[Dimension] = [key for key in semantic.dimensions if key in TIME_DIMENSIONS]
        chronological = bool(timeline) and not order
        labels: list[Dimension] = [key for key in semantic.dimensions if key not in TIME_DIMENSIONS]
        order.extend(
            PlanSort(key=key, direction="desc" if chronological else "asc")
            for key in (timeline + labels if chronological else semantic.dimensions)
            if key not in {sort.key for sort in order}
        )
        return CanonicalStep(
            measures=semantic.measures, dimensions=semantic.dimensions, label_filters=filters,
            period=period, numeric_filters=semantic.numeric_filters, limit=semantic.limit,
            order_by=order, reverse_rows=chronological, anomaly_measure=semantic.anomaly_measure,
            reference=ShareReference(selection=semantic.share_selection or "each_group", region=semantic.share_subject) if any(
                MEASURES[name].unit == "percent" for name in semantic.measures
            ) else None,
            comparison=PlanComparison(
                change=semantic.comparison_change or "both", sort_change=semantic.comparison_sort_change,
                **semantic.comparison.model_dump(),
            )
            if semantic.comparison is not None else None,
        )

    operation = spec.operation
    group: Group | None = _FIXED_GROUPS.get(operation, spec.group_by)
    metric: MeasureName = spec.metric or "revenue"
    if operation == "top_product":
        metric = "units_sold"
    elif operation == "percentage_share":
        metric = "revenue_share"
    comparison = None
    if operation == "group_comparison":
        assert group in ("category", "product", "region")
        comparison = PlanComparison(
            dimension=group, values=filters.pop(group), change="absolute",
        )
        group = None
    elif spec.periods is not None:
        comparison = PlanComparison(
            periods=spec.periods,
            change="percent" if operation == "percentage_change" else "absolute",
        )

    measures: list[MeasureName] = [metric]
    reference = None
    if metric == "revenue_share":
        measures.append("revenue")
        if spec.region is not None:
            reference = ShareReference(selection="named_region", region=spec.region)
        elif operation == "percentage_share":
            reference = ShareReference(selection="combined_ranking")
        else:
            reference = ShareReference(selection="each_group")
    elif metric == "units_sold" and operation in {"top_product", "top_n"}:
        measures.append("revenue")

    dimensions: list[Dimension] = []
    order = []
    chronological = operation == "monthly_revenue" or (
        operation == "aggregate" and group in {"month", "year"} and spec.sort is None
    )
    if group is not None:
        dimensions.append(group)
        if not chronological:
            rank_key = "revenue" if metric == "revenue_share" else metric
            order.append(PlanSort(key=rank_key, direction=spec.sort or "desc"))
            if operation == "top_product":
                order.append(PlanSort(key="revenue", direction="desc"))
        order.append(PlanSort(key=group, direction="desc" if chronological else "asc"))
    return CanonicalStep(
        measures=measures, dimensions=dimensions, label_filters=filters,
        period=period, order_by=order, limit=1 if operation == "top_product" else spec.top_n,
        reverse_rows=chronological, reference=reference,
        label_grouping="stored" if group in ("category", "product", "region") else "canonical",
        comparison=comparison,
    )


def adapt_analysis_plan(plan: AnalysisPlan) -> CanonicalPlan:
    """Translate validated legacy plans without reading the question or executing SQL."""
    specs = [plan, *(plan.additional_analyses or [])]
    # The existing API checks all steps before executing any of them.
    for spec in specs:
        if spec.operation == "clarify":
            return CanonicalPlan(
                version="1", language=plan.language,
                intent=ClarifyIntent.model_validate({"reason": spec.reason}),
            )
        if spec.operation == "unsupported":
            return CanonicalPlan(
                version="1", language=plan.language,
                intent=UnsupportedIntent.model_validate({"reason": spec.reason}),
            )
    return CanonicalPlan(
        version="1", language=plan.language,
        intent=AnalyzeIntent(steps=[adapt_analysis_step(spec) for spec in specs]),
    )


def project_analysis_steps(plan: CanonicalPlan) -> list[AnalysisStep]:
    """Describe a native plan using the existing API result vocabulary."""
    intent = plan.intent
    if not isinstance(intent, AnalyzeIntent):
        return [AnalysisStep(operation=intent.kind, language=plan.language, reason=intent.reason)]

    result = []
    for step in intent.steps:
        sort = step.order_by[0] if step.order_by else None
        result_fields = {
            **step.period.model_dump(),
            "categories": step.label_filters.get("category"),
            "products": step.label_filters.get("product"),
            "regions": step.label_filters.get("region"),
            "language": plan.language,
        }
        reference = step.reference
        selected = reference is not None and reference.selection != "each_group"
        if (
            selected and not step.numeric_filters and step.measures == ["revenue_share"]
            and len(step.order_by) <= 1 and len(step.dimensions) <= 1
            and (not step.dimensions or step.dimensions[0] in get_args(Group))
        ):
            result.append(AnalysisStep.model_validate({
                **result_fields, "operation": "percentage_share", "region": reference.region,
                "group_by": step.dimensions[0] if step.dimensions else None,
                "top_n": step.limit, "sort": sort.direction if sort else None,
            }))
            continue

        comparison = step.comparison
        result.append(AnalysisStep.model_validate({
            **result_fields, "operation": "semantic", "semantic": {
                "measures": step.measures, "dimensions": step.dimensions,
                "numeric_filters": step.numeric_filters, "limit": step.limit,
                "order_by": {"measure": sort.key, "direction": sort.direction}
                if sort and sort.key in step.measures else None,
                "sort_keys": [entry.model_dump() for entry in step.order_by]
                if len(step.order_by) > 1 or (sort and sort.key in step.dimensions) else [],
                "share_selection": reference.selection if selected else None,
                "share_subject": reference.region if selected else None,
                "comparison": comparison.model_dump(exclude={"change", "sort_change"}) if comparison else None,
                "comparison_change": comparison.change if comparison and comparison.change != "both" else None,
                "comparison_sort_change": comparison.sort_change if comparison else None,
                "anomaly_measure": step.anomaly_measure,
            },
        }))
    return result


class ComparisonResult(BaseModel):
    difference: str | None = None
    percentage_change: str | None = None
    missing: list[str] = Field(default_factory=list)
    zero_baseline: bool = False
    direction: Literal["increase", "decrease", "unchanged"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


class AnalysisEvidence(BaseModel):
    dataset_start: date | None = None
    dataset_end: date | None = None
    outside_date_coverage: bool = False
    denominators: dict[Literal[
        "revenue", "units_sold", "revenue_baseline", "revenue_current", "units_sold_baseline", "units_sold_current",
    ], str] = Field(default_factory=dict)
    comparison_labels: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class AnalysisResult(BaseModel):
    plan: AnalysisStep
    status: Literal["ok", "no_data"]
    currency: Literal["TRY"] = "TRY"
    rows: list[dict[str, str]]
    truncated: bool = False
    outcome: Outcome | None = Field(default=None, exclude_if=lambda value: value is None)
    comparison: ComparisonResult | None = Field(default=None, exclude_if=lambda value: value is None)
    changes: dict[MeasureName, ComparisonResult] | None = Field(default=None, exclude_if=lambda value: value is None)
    anomaly_status: Literal["assessed", "insufficient_history", "zero_dispersion"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    evidence: AnalysisEvidence | None = Field(default=None, exclude_if=lambda value: value is None)
