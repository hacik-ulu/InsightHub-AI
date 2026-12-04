"""Business definitions and allowlists for the sales dataset."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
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
LABEL_GROUP_TERMS = {
    "region": ("region", "regions", "bölge", "bölgeler"),
    "category": ("category", "categories", "kategori", "kategoriler"),
    "product": ("product", "products", "ürün", "ürünler"),
}
TIME_DIMENSIONS = ("day", "month", "quarter", "half_year", "year")
ORDER_VALUE_FIELDS = ("quantity", "unit_price")
DIMENSIONS: tuple[Dimension, ...] = (
    "product", "category", "region", "day", "month", "quarter", "half_year", "year",
)
UNAVAILABLE = "Profit, margin, costs, expenses, returns, refunds, forecasts, customer and inventory metrics"


@dataclass(frozen=True)
class Measure:
    english: str
    turkish: str
    aggregation: Literal["sum", "distinct", "avg", "avg_order", "min", "max", "share"]
    field: str
    definition: str
    unit: Literal["money", "count", "percent"]
    grain: Literal["order"] = "order"
    allowed_dimensions: tuple[Dimension, ...] = DIMENSIONS
    empty: Literal["no_matching_records"] = "no_matching_records"


MEASURES: dict[MeasureName, Measure] = {
    "revenue": Measure("Revenue", "Ciro", "sum", "order_value", "sum of quantity × unit price", "money"),
    "units_sold": Measure("Units Sold", "Satış Adedi", "sum", "quantity", "sum of quantity", "count"),
    "order_count": Measure("Order Count", "Sipariş Sayısı", "distinct", "order_id", "distinct order IDs", "count"),
    "product_count": Measure(
        "Distinct products", "Farklı ürün sayısı", "distinct", "product_name", "distinct product names", "count",
    ),
    "average_order_value": Measure(
        "Average Order Value", "Ortalama Sipariş Tutarı", "avg_order", "order_value", "revenue / orders", "money",
    ),
    "min_order_value": Measure(
        "Minimum order value", "En düşük sipariş tutarı", "min", "order_value", "smallest order value", "money",
    ),
    "max_order_value": Measure(
        "Maximum order value", "En yüksek sipariş tutarı", "max", "order_value", "largest order value", "money",
    ),
    "average_unit_price": Measure(
        "Average selling price", "Ortalama satış fiyatı", "avg", "unit_price",
        "mean unit price across order records, unweighted by quantity", "money",
    ),
    "min_unit_price": Measure(
        "Minimum selling price", "En düşük satış fiyatı", "min", "unit_price", "lowest unit price", "money",
    ),
    "max_unit_price": Measure(
        "Maximum selling price", "En yüksek satış fiyatı", "max", "unit_price", "highest unit price", "money",
    ),
    "revenue_share": Measure(
        "Revenue share", "Ciro payı", "share", "order_value", "selected revenue / filtered revenue × 100", "percent",
    ),
    "units_share": Measure(
        "Units sold share", "Satış adedi payı", "share", "quantity", "selected units / filtered units × 100", "percent",
    ),
}

MEASURE_ALIASES: dict[MeasureName, tuple[str, ...]] = {
    "revenue": ("sales revenue", "turnover", "sales total", "satış geliri", "satış cirosu"),
    "units_sold": ("sales units", "sales volume", "satış adedi", "adet"),
    "average_order_value": (
        "average revenue per order", "mean revenue per order", "revenue per order",
        "average order revenue", "avg order value", "aov",
        "sipariş başına ortalama gelir", "sipariş başına ortalama ciro", "sipariş başına gelir",
    ),
}


def measure_terms(name: MeasureName) -> tuple[str, ...]:
    measure = MEASURES[name]
    return (name.replace("_", " "), measure.english, measure.turkish, *MEASURE_ALIASES.get(name, ()))


def average_order_value(revenue: Decimal, orders: int | Decimal) -> Decimal | None:
    """Return the order-level business average before display rounding."""
    if not orders:
        return None
    with localcontext() as context:
        context.prec = max(40, len(revenue.as_tuple().digits) + len(str(orders)) + 12)
        return revenue / orders


def field_expression(source: FromClause, field: str) -> ColumnElement:
    """Build an expression only for an internally declared field."""
    if field == "order_value":
        quantity, unit_price = ORDER_VALUE_FIELDS
        return source.c[quantity] * source.c[unit_price]
    return source.c[field]


def measure_expression(source: FromClause, name: MeasureName) -> ColumnElement:
    """Compile a catalog measure into a bounded SQLAlchemy aggregate."""
    measure = MEASURES[name]
    field = field_expression(source, measure.field)
    if measure.aggregation == "distinct":
        return func.count(field.distinct())
    if measure.aggregation == "avg_order":
        return measure_expression(source, "revenue") / func.nullif(
            measure_expression(source, "order_count"), 0,
        )
    if measure.aggregation == "share":
        grouped = func.sum(field)
        return grouped * 100 / func.nullif(func.sum(grouped).over(), 0)
    aggregate = {"sum": func.sum, "avg": func.avg, "min": func.min, "max": func.max}
    return aggregate[measure.aggregation](field)


def planner_catalog() -> str:
    """Describe capabilities without supplying data, credentials, or SQL access."""
    measures = "; ".join(
        f"{name} ({measure.english} / {measure.turkish}): {measure.definition}"
        for name, measure in MEASURES.items()
    )
    return (
        f"{FIELDS['order_id']}. Unit prices and money measures are in TRY. Measures: {measures}. "
        f"Dimensions: {', '.join(DIMENSIONS)}. "
        f"Numeric filters: quantity, unit_price, order_value (quantity × unit_price). "
        f"Unavailable: {UNAVAILABLE}."
    )
