"""HTTP upload endpoint for the sales data engine."""

import csv
from io import StringIO

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError

from . import database
from .authentication import require_app_access, require_sales_dataset
from .data_cleaning import MissingColumnsError, clean_sales
from .data_validation import read_sales_csv
from .database import DatabaseConfigurationError
from .sales_analytics import SalesAnalytics, calculate_sales_analytics, read_sales_analytics
from .sales_storage import DatasetUnavailable, discard_dataset, replace_dataset, sales_source

MAX_FILE_SIZE = 5 * 1024 * 1024
CSV_CONTENT_TYPES = {
    "application/csv",
    "application/octet-stream",
    "application/vnd.ms-excel",
    "text/csv",
    "text/plain",
}

router = APIRouter()


@router.delete("/sales/dataset", status_code=204, dependencies=[Depends(require_app_access)])
def delete_personal_dataset(dataset: str | None = Depends(require_sales_dataset)) -> None:
    """Remove only the active personal dataset authenticated by the request."""
    try:
        if dataset is None:
            raise DatasetUnavailable
        discard_dataset(dataset)
    except DatasetUnavailable:
        raise HTTPException(410, "The personal dataset has expired or is unavailable.") from None
    except (DatabaseConfigurationError, SQLAlchemyError):
        raise HTTPException(503, "Sales data is temporarily unavailable.") from None


@router.get("/sales/analytics", dependencies=[Depends(require_app_access)])
def stored_sales_analytics(dataset: str | None = Depends(require_sales_dataset)) -> SalesAnalytics | None:
    """Return persisted aggregates, or null when sales storage is empty."""
    try:
        with database.get_engine().begin() as connection:
            if connection.dialect.name == "postgresql":
                connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            return read_sales_analytics(connection, sales_source(connection, dataset))
    except DatasetUnavailable:
        raise HTTPException(410, "The personal dataset has expired or is unavailable.") from None
    except (DatabaseConfigurationError, SQLAlchemyError):
        raise HTTPException(503, "Sales data is temporarily unavailable.") from None


@router.post(
    "/upload",
    dependencies=[Depends(require_app_access)],
    responses={
        400: {"description": "Empty or malformed CSV"},
        401: {"description": "Missing or invalid application key"},
        413: {"description": "File exceeds 5 MiB"},
        415: {"description": "Unsupported file type"},
        422: {"description": "Missing upload field or required CSV columns"},
        503: {"description": "Application key or sales storage unavailable"},
    },
)
def upload_sales(file: UploadFile, dataset: str | None = Depends(require_sales_dataset)) -> dict[str, object]:
    """Validate an uploaded CSV and report analytics and a five-record preview."""
    media_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if not (file.filename or "").lower().endswith(".csv") or (
        media_type and media_type not in CSV_CONTENT_TYPES
    ):
        raise HTTPException(415, "Upload a CSV file.")

    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(413, "CSV file exceeds the 5 MiB limit.")
    content = file.file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, "CSV file exceeds the 5 MiB limit.")

    sales = _read_uploaded_csv(content)
    try:
        cleaned, report = clean_sales(sales)
    except MissingColumnsError as error:
        raise HTTPException(422, str(error)) from error

    analytics = calculate_sales_analytics(cleaned)
    preview = cleaned.head(5).copy()
    preview["order_date"] = preview["order_date"].dt.strftime("%Y-%m-%d")
    try:
        credentials = replace_dataset(cleaned, dataset) if not cleaned.empty else None
    except DatasetUnavailable:
        raise HTTPException(410, "The personal dataset has expired or is unavailable.") from None
    except (DatabaseConfigurationError, SQLAlchemyError):
        raise HTTPException(
            503, "Sales records could not be saved. Try again later."
        ) from None

    return {
        "total_records": report["total_records"],
        "valid_records": report["kept_records"],
        "invalid_records": report["removed_records"],
        "errors": report["errors"],
        "preview": preview.to_dict(orient="records"),
        "analytics": analytics,
        **({"dataset_token": credentials[0], "dataset_expires_at": credentials[1]} if credentials else {}),
    }


def _read_uploaded_csv(content: bytes) -> pd.DataFrame:
    """Check CSV structure before passing the input to the shared reader."""
    try:
        text = content.decode("utf-8-sig")
        if not text.strip():
            raise HTTPException(400, "CSV file is empty.")
        if "\x00" in text:
            raise csv.Error("Unexpected null character")

        with StringIO(text, newline="") as source:
            rows = csv.reader(source, strict=True)
            header = next(rows)
            if not header or len(set(header)) != len(header):
                raise csv.Error("Invalid CSV header")
            for row in rows:
                if row and len(row) != len(header):
                    raise csv.Error("Record does not match header width")
            source.seek(0)
            sales = read_sales_csv(source)
    except (UnicodeDecodeError, csv.Error, pd.errors.ParserError) as error:
        raise HTTPException(400, "Malformed CSV. Use UTF-8 and comma separators.") from error

    if sales.empty:
        raise HTTPException(400, "CSV file contains no records.")
    return sales
