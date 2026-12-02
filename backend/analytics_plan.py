"""Validate the structured analysis operations before any database access."""

from datetime import date, timedelta
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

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
Reason = Literal[
    "ranking_metric_required", "product_ranking_metric_required",
    "metric_required", "period_required", "comparison_targets_required",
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
        if not timedelta(0) <= self.end_date - self.start_date < timedelta(days=MAX_RANGE_DAYS):
            raise ValueError("The inclusive date range must be ordered and within the day limit.")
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
    value: Annotated[Decimal, Field(ge=0, le=1_000_000_000_000, allow_inf_nan=False)]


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


class SemanticQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measures: Annotated[list[MeasureName], Field(min_length=1, max_length=4)]
    dimensions: Annotated[list[Dimension], Field(max_length=3)] = Field(default_factory=list)
    numeric_filters: Annotated[list[NumericFilter], Field(max_length=4)] = Field(default_factory=list)
    order_by: SemanticSort | None = None
    limit: Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_N)] | None = None
    comparison: SemanticComparison | None = None
    anomaly_measure: MeasureName | None = None

    @model_validator(mode="after")
    def validate_composition(self) -> Self:
        if len(set(self.measures)) != len(self.measures) or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("Measures and dimensions must be distinct.")
        time_count = sum(item in TIME_DIMENSIONS for item in self.dimensions)
        if time_count > 1:
            raise ValueError("Use a single time grain.")
        has_share = any(MEASURES[name].unit == "percent" for name in self.measures)
        if has_share and not self.dimensions:
            raise ValueError("Shares require grouping.")
        if self.order_by and (not self.dimensions or self.order_by.measure not in self.measures):
            raise ValueError("Sort by a selected measure on a grouped query.")
        if self.limit is not None and not self.order_by:
            raise ValueError("A ranking limit requires sorting.")
        if self.comparison is not None and (self.dimensions or self.anomaly_measure is not None):
            raise ValueError("Comparison targets replace grouping and anomaly detection.")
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
            clarification = {
                "ranking_metric_required", "product_ranking_metric_required", "metric_required", "period_required",
                "comparison_targets_required",
            }
            reasons = clarification if self.operation == "clarify" else {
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


class ComparisonResult(BaseModel):
    difference: str | None = None
    percentage_change: str | None = None
    missing: list[str] = Field(default_factory=list)
    zero_baseline: bool = False
    direction: Literal["increase", "decrease", "unchanged"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )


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
