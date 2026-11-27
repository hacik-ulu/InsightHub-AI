"""Validate retail sales CSV records without changing the source data."""

from pathlib import Path
from typing import TextIO, TypedDict

import pandas as pd

REQUIRED_COLUMNS = (
    "order_id",
    "order_date",
    "product_name",
    "category",
    "quantity",
    "unit_price",
    "region",
)


class ValidationError(TypedDict):
    row_number: int
    column: str
    message: str


class ValidationResult(TypedDict):
    total_records: int
    valid_records: int
    invalid_records: int
    errors: list[ValidationError]


def read_sales_csv(source: str | Path | TextIO) -> pd.DataFrame:
    """Read raw sales values as text for validation and cleaning."""
    try:
        return pd.read_csv(
            source,
            dtype="string",
            keep_default_na=False,
            skip_blank_lines=False,
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def validate_sales_csv(path: str | Path) -> ValidationResult:
    """Read a sales CSV and return its validation report."""
    return validate_sales(read_sales_csv(path))


def validate_sales(sales: pd.DataFrame) -> ValidationResult:
    """Validate sales records, numbering the header as 1 and the first record as 2."""
    total_records = len(sales)
    errors: list[ValidationError] = [
        {"row_number": 1, "column": column, "message": "Required column is missing."}
        for column in REQUIRED_COLUMNS
        if column not in sales.columns
    ]
    if errors:
        return {
            "total_records": total_records,
            "valid_records": 0,
            "invalid_records": total_records,
            "errors": errors,
        }

    values = sales.loc[:, list(REQUIRED_COLUMNS)].apply(
        lambda column: column.astype("string").str.strip()
    )
    blank = values.fillna("").eq("")

    for column in REQUIRED_COLUMNS:
        errors.extend(_row_errors(blank[column], column, "Value is missing or blank."))

    dates = values["order_date"]
    iso_format = dates.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False)
    parsed_dates = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
    valid_dates = iso_format & parsed_dates.notna()

    valid_quantities = values["quantity"].str.fullmatch(r"\+?0*[1-9][0-9]*", na=False)
    prices = pd.to_numeric(values["unit_price"], errors="coerce")
    valid_prices = (prices.gt(0) & prices.lt(float("inf"))).fillna(False)
    duplicate_ids = values["order_id"].duplicated(keep=False)

    checks = (
        ("order_date", ~valid_dates, "Expected a valid date in YYYY-MM-DD format."),
        ("quantity", ~valid_quantities, "Expected a positive integer."),
        ("unit_price", ~valid_prices, "Expected a positive finite number."),
        ("order_id", duplicate_ids, "Order ID is duplicated."),
    )
    for column, invalid, message in checks:
        errors.extend(_row_errors(invalid & ~blank[column], column, message))

    errors.sort(key=lambda error: error["row_number"])
    invalid_records = len({error["row_number"] for error in errors})
    return {
        "total_records": total_records,
        "valid_records": total_records - invalid_records,
        "invalid_records": invalid_records,
        "errors": errors,
    }


def _row_errors(mask: pd.Series, column: str, message: str) -> list[ValidationError]:
    """Turn a rule's failure mask into errors with CSV record numbers."""
    return [
        {"row_number": row_number, "column": column, "message": message}
        for row_number, failed in enumerate(mask, start=2)
        if failed
    ]
