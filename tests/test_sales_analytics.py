"""Verify sales totals, breakdowns, ranking, and TRY rounding."""

from io import StringIO

import pandas as pd

from backend.data_cleaning import clean_sales
from backend.data_validation import read_sales_csv
from backend.sales_analytics import calculate_sales_analytics

HEADER = "order_id,order_date,product_name,category,quantity,unit_price,region\n"


def test_aggregates_all_cleaned_sales_and_ranks_products() -> None:
    source = StringIO(
        HEADER
        + "01,2025-02-01,F,Furniture,1,5,East\n"
        + "02,2025-01-01,B,Tech,2,10,West\n"
        + "03,2025-01-09,A,Tech,3,10,East\n"
        + "04,2024-12-25,B,Tech,1,12,East\n"
        + "05,2025-02-10,C,Furniture,1,20,West\n"
        + "06,2025-02-14,D,Furniture,2,5,East\n"
        + "07,2025-01-11,E,Tech,1,10,West\n"
        + "08,2025-01-11,G,Tech,1000,500,\n"
    )
    cleaned, report = clean_sales(read_sales_csv(source))
    original = cleaned.copy(deep=True)

    result = calculate_sales_analytics(cleaned)

    assert report["removed_records"] == 1
    assert result == {
        "currency": "TRY",
        "total_revenue": 107.0,
        "total_orders": 7,
        "units_sold": 11,
        "average_order_value": 15.29,
        "monthly_revenue": [
            {"month": "2024-12", "revenue": 12.0},
            {"month": "2025-01", "revenue": 60.0},
            {"month": "2025-02", "revenue": 35.0},
        ],
        "revenue_by_category": [
            {"category": "Furniture", "revenue": 35.0},
            {"category": "Tech", "revenue": 72.0},
        ],
        "revenue_by_region": [
            {"region": "East", "revenue": 57.0},
            {"region": "West", "revenue": 50.0},
        ],
        "top_products": [
            {"product_name": "B", "revenue": 32.0},
            {"product_name": "A", "revenue": 30.0},
            {"product_name": "C", "revenue": 20.0},
            {"product_name": "D", "revenue": 10.0},
            {"product_name": "E", "revenue": 10.0},
        ],
    }
    pd.testing.assert_frame_equal(cleaned, original)


def test_rounds_after_aggregating_in_try() -> None:
    source = StringIO(
        HEADER
        + "01,2025-02-01,A,Tech,1,2.675,East\n"
        + "02,2025-02-02,A,Tech,1,2.675,East\n"
    )
    cleaned, _ = clean_sales(read_sales_csv(source))

    result = calculate_sales_analytics(cleaned)

    assert result["total_revenue"] == 5.35
    assert result["average_order_value"] == 2.68
    assert result["monthly_revenue"] == [{"month": "2025-02", "revenue": 5.35}]


def test_reports_zero_metrics_and_empty_breakdowns_without_records() -> None:
    assert calculate_sales_analytics(pd.DataFrame()) == {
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
