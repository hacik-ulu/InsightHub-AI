"""Validate the structured analysis operations before any database access."""

from datetime import date, timedelta
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from localization import Language, canonical_label

MAX_TOP_N = 20
MAX_RESULT_ROWS = 50
MAX_ADDITIONAL_ANALYSES = 2
MAX_RANGE_DAYS = 3660

Metric = Literal["revenue", "units_sold", "order_count", "average_order_value", "revenue_share"]
Group = Literal["category", "product", "region", "month", "year"]
Operation = Literal[
    "total_revenue", "top_product", "revenue_by_category", "revenue_by_region",
    "monthly_revenue", "top_n", "percentage_share", "aggregate", "group_comparison",
    "period_comparison", "percentage_change", "clarify", "unsupported",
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
    start_date: ISODate | None = Field(default=None, exclude_if=lambda value: value is None)
    end_date: ISODate | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def validate_date_range(self) -> Self:
        if self.start_date is None and self.end_date is None:
            return self
        if self.start_date is None or self.end_date is None:
            raise ValueError("A date range requires both dates.")
        if self.year is not None or self.month is not None:
            raise ValueError("Use a date range or calendar filters, not both.")
        if not timedelta(0) <= self.end_date - self.start_date < timedelta(days=MAX_RANGE_DAYS):
            raise ValueError("The inclusive date range must be ordered and within the day limit.")
        return self


class ComparisonPeriod(TimeScope):
    @model_validator(mode="after")
    def require_period(self) -> Self:
        if self.year is None and self.month is None and self.start_date is None:
            raise ValueError("A comparison period requires a calendar filter or a date range.")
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

    @model_validator(mode="after")
    def validate_operation_fields(self) -> Self:
        has_scope = any(value is not None for value in (
            self.year, self.month, self.start_date, self.categories, self.regions, self.products,
        ))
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
                or any(value is not None for value in (self.year, self.month, self.start_date, self.group_by, self.sort))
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
