"""HTTP client for the InsightHub AI frontend."""

import os
from typing import NotRequired, TypedDict, cast

import requests

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 2.0
UPLOAD_TIMEOUT_SECONDS = (2.0, 30.0)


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


class UploadReport(TypedDict):
    total_records: int
    valid_records: int
    invalid_records: int
    errors: list[dict[str, object]]
    preview: list[dict[str, object]]
    analytics: NotRequired[SalesAnalytics]


class UploadError(Exception):
    """An upload failure with a message suitable for the interface."""


def _api_base_url() -> str:
    base_url = os.getenv("API_BASE_URL", "").strip() or DEFAULT_API_BASE_URL
    return base_url.rstrip("/")


def is_backend_online() -> bool:
    """Return whether the backend reports a healthy status."""
    try:
        response = requests.get(
            f"{_api_base_url()}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        if response.status_code != 200:
            return False
        payload = response.json()
    except requests.RequestException:
        return False

    return isinstance(payload, dict) and payload.get("status") == "ok"


def upload_sales_csv(filename: str, content: bytes) -> UploadReport:
    """Upload a CSV and return the backend's validation report and preview."""
    try:
        response = requests.post(
            f"{_api_base_url()}/upload",
            files={"file": (filename, content, "text/csv")},
            timeout=UPLOAD_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.Timeout as error:
        raise UploadError("The analysis timed out. Please try again.") from error
    except requests.RequestException as error:
        raise UploadError(
            "Could not reach the backend. Check that it is running and try again."
        ) from error

    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError:
        payload = None

    if response.status_code != 200:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if response.status_code in {400, 413, 415, 422} and isinstance(detail, str):
            raise UploadError(detail)
        raise UploadError(f"The analysis failed (HTTP {response.status_code}).")

    if isinstance(payload, dict):
        has_counts = all(
            type(payload.get(key)) is int
            for key in ("total_records", "valid_records", "invalid_records")
        )
        has_tables = all(
            isinstance(payload.get(key), list)
            and all(isinstance(row, dict) for row in payload[key])
            for key in ("errors", "preview")
        )
        if has_counts and has_tables:
            return cast(UploadReport, payload)

    raise UploadError("The backend returned an unexpected analysis response.")
