"""Calculate sales analytics from records accepted by the data engine."""

from decimal import ROUND_HALF_UP, Decimal, localcontext
from math import isfinite
from typing import TypedDict

import pandas as pd
from sqlalchemy import extract, select
from sqlalchemy.engine import Connection
from sqlalchemy.sql import FromClause

from .analysis_runtime import execute_analysis_select
from .sales_semantics import MEASURES, ORDER_VALUE_FIELDS, average_order_value, measure_expression
from .sales_storage import DEMO_SALES

Money = float | str
RevenueRow = dict[str, Money]


class SalesAnalytics(TypedDict):
    currency: str
    total_revenue: Money
    total_orders: int
    units_sold: int
    average_order_value: Money
    monthly_revenue: list[RevenueRow]
    revenue_by_category: list[RevenueRow]
    revenue_by_region: list[RevenueRow]
    top_products: list[RevenueRow]


def read_sales_analytics(connection: Connection, sales: FromClause = DEMO_SALES) -> SalesAnalytics | None:
    """Read only aggregated dashboard results from the persisted sales snapshot."""
    revenue = measure_expression(sales, "revenue").label("revenue")
    orders = measure_expression(sales, "order_count")
    units = measure_expression(sales, "units_sold")
    total, count, quantity = execute_analysis_select(connection, select(revenue, orders, units)).one()
    if not count:
        return None
    year = extract("year", sales.c.order_date).label("year")
    month = extract("month", sales.c.order_date).label("month")
    monthly = execute_analysis_select(
        connection, select(year, month, revenue).group_by(year, month).order_by(year, month),
    )
    monthly_revenue = [{"month": f"{int(y):04d}-{int(m):02d}", "revenue": _money(value)} for y, m, value in monthly]
    grouped: dict[str, list[RevenueRow]] = {}
    for field in ("category", "region", "product_name"):
        column = sales.c[field]
        statement = select(column, revenue).group_by(column)
        statement = (statement.order_by(revenue.desc(), column).limit(5)
                     if field == "product_name" else statement.order_by(column))
        grouped[field] = [
            {field: label, "revenue": _money(value)}
            for label, value in execute_analysis_select(connection, statement)
        ]
    return {
        "currency": "TRY", "total_revenue": _money(total), "total_orders": count,
        "units_sold": int(quantity), "average_order_value": _money(average_order_value(total, count) or Decimal(0)),
        "monthly_revenue": monthly_revenue, "revenue_by_category": grouped["category"],
        "revenue_by_region": grouped["region"], "top_products": grouped["product_name"],
    }


def calculate_sales_analytics(cleaned: pd.DataFrame) -> SalesAnalytics:
    """Summarize all cleaned sales in TRY without modifying the DataFrame."""
    if cleaned.empty:
        return {
            "currency": "TRY",
            "total_revenue": 0.0,
            "total_orders": 0,
            "units_sold": 0,
            "average_order_value": 0.0,
            "monthly_revenue": [],
            "revenue_by_category": [],
            "revenue_by_region": [],
            "top_products": [],
        }

    quantity_field, price_field = ORDER_VALUE_FIELDS
    revenue = pd.Series(
        [
            int(quantity) * Decimal(str(price))
            for quantity, price in zip(
                cleaned[quantity_field], cleaned[price_field], strict=True
            )
        ],
        index=cleaned.index,
        dtype=object,
    )
    total_revenue = revenue.sum()
    total_orders = int(cleaned[MEASURES["order_count"].field].nunique())
    order_average = average_order_value(total_revenue, total_orders)
    months = cleaned["order_date"].dt.strftime("%Y-%m")
    product_revenue = revenue.groupby(cleaned["product_name"], sort=True).sum()
    top_products = product_revenue.sort_values(
        ascending=False, kind="stable"
    ).head(5)

    return {
        "currency": "TRY",
        "total_revenue": _money(total_revenue),
        "total_orders": total_orders,
        "units_sold": sum(int(quantity) for quantity in cleaned[MEASURES["units_sold"].field]),
        "average_order_value": _money(order_average if order_average is not None else Decimal(0)),
        "monthly_revenue": _revenue_rows(
            revenue.groupby(months, sort=True).sum(), "month"
        ),
        "revenue_by_category": _revenue_rows(
            revenue.groupby(cleaned["category"], sort=True).sum(), "category"
        ),
        "revenue_by_region": _revenue_rows(
            revenue.groupby(cleaned["region"], sort=True).sum(), "region"
        ),
        "top_products": _revenue_rows(top_products, "product_name"),
    }


def _revenue_rows(totals: pd.Series, label: str) -> list[RevenueRow]:
    """Serialize grouped revenues while preserving their calculated order."""
    return [
        {label: str(name), "revenue": _money(total)}
        for name, total in totals.items()
    ]


def _money(value: Decimal) -> Money:
    """Round to kuruş and keep values outside the JSON float range as text."""
    with localcontext() as context:
        context.prec = max(context.prec, value.adjusted() + 4)
        rounded = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    number = float(rounded)
    return number if isfinite(number) else format(rounded, "f")
