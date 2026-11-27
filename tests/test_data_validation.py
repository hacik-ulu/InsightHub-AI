"""Tests for sales CSV validation and row-level error reporting."""

from pathlib import Path

import pandas as pd
import pytest

from backend.data_validation import validate_sales, validate_sales_csv

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "sample_data"
DATE_ERROR = "Expected a valid date in YYYY-MM-DD format."


@pytest.fixture
def valid_sale() -> dict[str, str]:
    return {
        "order_id": "ORD-0001",
        "order_date": "2025-01-07",
        "product_name": "Wireless Mouse",
        "category": "Electronics",
        "quantity": "2",
        "unit_price": "549.90",
        "region": "Marmara",
    }


def test_accepts_clean_csv() -> None:
    result = validate_sales_csv(SAMPLE_DATA / "retail_sales.csv")

    assert result == {
        "total_records": 500,
        "valid_records": 500,
        "invalid_records": 0,
        "errors": [],
    }


def test_reports_invalid_csv_records() -> None:
    result = validate_sales_csv(SAMPLE_DATA / "retail_sales_invalid.csv")

    assert result["total_records"] == 27
    assert result["valid_records"] == 5
    assert result["invalid_records"] == 22
    error_rows = {error["row_number"] for error in result["errors"]}
    assert error_rows == set(range(7, 29))


def test_reports_missing_required_columns(valid_sale: dict[str, str]) -> None:
    sales = pd.DataFrame([valid_sale]).drop(columns=["category", "region"])

    result = validate_sales(sales)

    assert result["total_records"] == 1
    assert result["valid_records"] == 0
    assert result["invalid_records"] == 1
    locations = {
        (error["row_number"], error["column"]) for error in result["errors"]
    }
    assert locations == {(1, "category"), (1, "region")}


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("product_name", None, "Value is missing or blank."),
        ("quantity", "", "Value is missing or blank."),
        ("region", "   ", "Value is missing or blank."),
        ("order_date", "2025-02-30", DATE_ERROR),
        ("order_date", "2025-1-07", DATE_ERROR),
        ("order_date", "not-a-date", DATE_ERROR),
        ("quantity", "-2", "Expected a positive integer."),
        ("quantity", "0", "Expected a positive integer."),
        ("quantity", "1.5", "Expected a positive integer."),
        ("quantity", "two", "Expected a positive integer."),
        ("unit_price", "-3.50", "Expected a positive finite number."),
        ("unit_price", "0.00", "Expected a positive finite number."),
        ("unit_price", "free", "Expected a positive finite number."),
        ("unit_price", "inf", "Expected a positive finite number."),
    ],
)
def test_reports_invalid_field(
    valid_sale: dict[str, str], column: str, value: str | None, message: str
) -> None:
    sales = pd.DataFrame([{**valid_sale, column: value}])

    result = validate_sales(sales)

    assert result["valid_records"] == 0
    assert result["invalid_records"] == 1
    assert result["errors"] == [
        {"row_number": 2, "column": column, "message": message}
    ]


def test_flags_all_duplicate_order_ids(valid_sale: dict[str, str]) -> None:
    sales = pd.DataFrame(
        [valid_sale, {**valid_sale, "order_id": "ORD-0002"}, valid_sale]
    )

    result = validate_sales(sales)

    assert result["valid_records"] == 1
    assert result["invalid_records"] == 2
    assert [error["row_number"] for error in result["errors"]] == [2, 4]
    assert {error["column"] for error in result["errors"]} == {"order_id"}
