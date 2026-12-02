"""Business definitions and allowlists for the sales dataset."""

from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func
from sqlalchemy.sql import ColumnElement, FromClause

Dimension = Literal["product", "category", "region", "day", "month", "quarter", "half_year", "year"]
MeasureName = Literal[
    "revenue", "units_sold", "order_count", "product_count", "average_order_value",
    "min_order_value", "max_order_value", "average_unit_price", "min_unit_price",
    "max_unit_price", "revenue_share", "units_share",
]
NumericField = Literal["quantity", "unit_price", "order_value"]

FIELDS = {
    "order_id": "text, primary key; one persisted sales record per order",
    "order_date": "date; calendar date of the order",
    "product_name": "text; product display name",
    "category": "text; merchandise category",
    "region": "text; sales region",
    "quantity": "positive integer; units sold in the order",
    "unit_price": "positive numeric; selling price per unit in TRY",
}
LABEL_DIMENSIONS = {"product": "product_name", "category": "category", "region": "region"}
TIME_DIMENSIONS = ("day", "month", "quarter", "half_year", "year")
UNAVAILABLE = "Profit, margin, costs, expenses, forecasts, customer metrics and inventory levels"


@dataclass(frozen=True)
class Measure:
    label: str
    aggregation: str
    field: str
    formula: str
    unit: Literal["money", "count", "percent"]


MEASURES: dict[MeasureName, Measure] = {
    "revenue": Measure("Total Revenue", "sum", "order_value", "SUM(quantity × unit_price)", "money"),
    "units_sold": Measure("Units Sold", "sum", "quantity", "SUM(quantity)", "count"),
    "order_count": Measure("Total Orders", "distinct", "order_id", "COUNT(DISTINCT order_id)", "count"),
    "product_count": Measure("Distinct products", "distinct", "product_name", "COUNT(DISTINCT product_name)", "count"),
    "average_order_value": Measure("Average Order Value", "avg", "order_value", "AVG(quantity × unit_price)", "money"),
    "min_order_value": Measure("Minimum order value", "min", "order_value", "MIN(quantity × unit_price)", "money"),
    "max_order_value": Measure("Maximum order value", "max", "order_value", "MAX(quantity × unit_price)", "money"),
    "average_unit_price": Measure("Average selling price", "avg", "unit_price", "AVG(unit_price), unweighted by units", "money"),
    "min_unit_price": Measure("Minimum selling price", "min", "unit_price", "MIN(unit_price)", "money"),
    "max_unit_price": Measure("Maximum selling price", "max", "unit_price", "MAX(unit_price)", "money"),
    "revenue_share": Measure("Revenue share", "share", "order_value", "group revenue / filtered revenue × 100", "percent"),
    "units_share": Measure("Units sold share", "share", "quantity", "group units / filtered units × 100", "percent"),
}


def field_expression(source: FromClause, field: str) -> ColumnElement:
    """Build an expression only for an internally declared field."""
    if field == "order_value":
        return source.c.quantity * source.c.unit_price
    return source.c[field]


def measure_expression(source: FromClause, name: MeasureName) -> ColumnElement:
    """Compile a catalog measure into a bounded SQLAlchemy aggregate."""
    measure = MEASURES[name]
    field = field_expression(source, measure.field)
    if measure.aggregation == "distinct":
        return func.count(field.distinct())
    if measure.aggregation == "share":
        grouped = func.sum(field)
        return grouped * 100 / func.nullif(func.sum(grouped).over(), 0)
    aggregate = {"sum": func.sum, "avg": func.avg, "min": func.min, "max": func.max}
    return aggregate[measure.aggregation](field)


def planner_catalog() -> str:
    """Describe capabilities without supplying data, credentials, or SQL access."""
    fields = "; ".join(f"{name}: {meaning}" for name, meaning in FIELDS.items())
    measures = "; ".join(f"{name}: {measure.formula}" for name, measure in MEASURES.items())
    return (
        f"Sales fields: {fields}. Measures: {measures}. "
        f"Dimensions: {', '.join((*LABEL_DIMENSIONS, *TIME_DIMENSIONS))}. "
        f"Numeric filters: quantity, unit_price, order_value (quantity × unit_price). "
        f"Unavailable: {UNAVAILABLE}."
    )
