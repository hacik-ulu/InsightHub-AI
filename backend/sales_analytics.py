"""Calculate sales analytics from records accepted by the data engine."""

from decimal import ROUND_HALF_UP, Decimal, localcontext
from math import isfinite
from typing import TypedDict

import pandas as pd

from .sales_semantics import MEASURES, ORDER_VALUE_FIELDS, average_order_value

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
