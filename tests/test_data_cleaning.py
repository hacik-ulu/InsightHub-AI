"""Tests for sales cleaning, column types, and source preservation."""

from pathlib import Path

import pandas as pd
import pytest
from pandas.api.types import (
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)

from backend.data_cleaning import clean_sales, clean_sales_csv

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "sample_data"


@pytest.mark.parametrize(
    ("filename", "total", "kept"),
    [("retail_sales.csv", 500, 500), ("retail_sales_invalid.csv", 27, 5)],
)
def test_cleans_csv_without_changing_source(
    tmp_path: Path, filename: str, total: int, kept: int
) -> None:
    original = (SAMPLE_DATA / filename).read_bytes()
    source = tmp_path / filename
    source.write_bytes(original)

    cleaned, report = clean_sales_csv(source)

    assert len(cleaned) == kept
    assert report["total_records"] == total
    assert report["kept_records"] == kept
    assert report["removed_records"] == total - kept
    assert {error["row_number"] for error in report["errors"]} == set(
        range(kept + 2, total + 2)
    )
    assert cleaned["order_id"].tolist() == [
        f"ORD-{number:04d}" for number in range(1, kept + 1)
    ]
    assert is_datetime64_any_dtype(cleaned["order_date"])
    assert is_integer_dtype(cleaned["quantity"])
    assert is_numeric_dtype(cleaned["unit_price"])
    assert source.read_bytes() == original


def test_trims_fields_and_preserves_input_dataframe() -> None:
    sales = pd.DataFrame(
        {
            "order_id": [" ORD-0001 ", " ORD-0002 "],
            "order_date": [" 2025-01-07 ", " 2025-01-08 "],
            "product_name": [" Wireless Mouse ", " USB-C Charger "],
            "category": [" Electronics ", " Electronics "],
            "quantity": [" 2 ", " 0 "],
            "unit_price": [" 549.90 ", " free "],
            "region": [" Marmara ", " Aegean "],
        },
        index=[42, 99],
    )
    original = sales.copy(deep=True)

    cleaned, report = clean_sales(sales)

    assert cleaned.iloc[0].to_dict() == {
        "order_id": "ORD-0001",
        "order_date": pd.Timestamp("2025-01-07"),
        "product_name": "Wireless Mouse",
        "category": "Electronics",
        "quantity": 2,
        "unit_price": 549.90,
        "region": "Marmara",
    }
    assert report["removed_records"] == 1
    locations = {
        (error["row_number"], error["column"]) for error in report["errors"]
    }
    assert locations == {(3, "quantity"), (3, "unit_price")}
    pd.testing.assert_frame_equal(sales, original)


def test_stops_when_csv_lacks_a_required_column(tmp_path: Path) -> None:
    source = tmp_path / "missing_region.csv"
    original = (
        b"order_id,order_date,product_name,category,quantity,unit_price\n"
        b"ORD-0001,2025-01-07,Wireless Mouse,Electronics,2,549.90\n"
    )
    source.write_bytes(original)

    with pytest.raises(ValueError, match="Missing required columns: region"):
        clean_sales_csv(source)

    assert source.read_bytes() == original
