"""Clean validated sales records without modifying their source."""

from decimal import Decimal
from pathlib import Path
from typing import TypedDict

import pandas as pd

from .data_validation import (
    REQUIRED_COLUMNS,
    ValidationError,
    read_sales_csv,
    validate_sales,
)


class CleaningReport(TypedDict):
    total_records: int
    kept_records: int
    removed_records: int
    errors: list[ValidationError]


class MissingColumnsError(ValueError):
    """Raised when required columns are absent from a sales dataset."""


def clean_sales_csv(path: str | Path) -> tuple[pd.DataFrame, CleaningReport]:
    """Read and clean a CSV without writing to it."""
    return clean_sales(read_sales_csv(path))


def clean_sales(sales: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned copy and a report with original CSV record numbers."""
    validation = validate_sales(sales)
    errors = validation["errors"]
    missing_columns = [error["column"] for error in errors if error["row_number"] == 1]
    if missing_columns:
        raise MissingColumnsError(
            f"Missing required columns: {', '.join(missing_columns)}"
        )

    invalid_rows = {error["row_number"] for error in errors}
    keep = [number not in invalid_rows for number in range(2, len(sales) + 2)]
    cleaned = sales.iloc[keep].reset_index(drop=True)

    for column in REQUIRED_COLUMNS:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%Y-%m-%d")
    quantities = [int(Decimal(value)) for value in cleaned["quantity"]]
    # Keep exact Python integers when a validated quantity exceeds int64.
    quantity_dtype = "int64" if max(quantities, default=0) < 2**63 else "object"
    cleaned["quantity"] = pd.Series(quantities, dtype=quantity_dtype)
    cleaned["unit_price"] = pd.to_numeric(cleaned["unit_price"])

    report: CleaningReport = {
        "total_records": validation["total_records"],
        "kept_records": validation["valid_records"],
        "removed_records": validation["invalid_records"],
        "errors": errors,
    }
    return cleaned, report
