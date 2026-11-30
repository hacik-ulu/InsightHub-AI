"""Exercise sales CSV uploads through the FastAPI application."""

import csv
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import upload

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "sample_data"
HEADER = b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
SALE = b"ORD-0001,2025-01-07,Wireless Mouse,Electronics,2,549.90,Marmara\n"

@pytest.mark.parametrize(
    ("name", "total", "valid"),
    [("retail_sales.csv", 500, 500), ("retail_sales_invalid.csv", 27, 5)],
)
def test_upload_reports_results_and_preview(
    authenticated_client: TestClient, name: str, total: int, valid: int,
) -> None:
    with (SAMPLE_DATA / name).open("rb") as source:
        response = authenticated_client.post("/upload", files={"file": (name, source, "text/csv")})

    assert response.status_code == 200
    result = response.json()
    assert (result["total_records"], result["valid_records"], result["invalid_records"]) == (
        total, valid, total - valid,
    )
    assert {error["row_number"] for error in result["errors"]} == set(
        range(valid + 2, total + 2)
    )
    assert [row["order_id"] for row in result["preview"]] == [
        f"ORD-{number:04d}" for number in range(1, 6)
    ]
    first = result["preview"][0]
    assert first["order_date"] in {"2025-11-24", "2025-01-07"}
    assert isinstance(first["quantity"], int)
    assert isinstance(first["unit_price"], (int, float))
    if result["errors"]:
        assert result["errors"][0] == {
            "row_number": 7,
            "column": "product_name",
            "message": "Value is missing or blank.",
        }

    with (SAMPLE_DATA / name).open(encoding="utf-8", newline="") as source:
        sales = list(csv.DictReader(source))[:valid]
    quantities = [int(row["quantity"]) for row in sales]
    expected_revenue = sum(
        quantity * Decimal(row["unit_price"])
        for quantity, row in zip(quantities, sales, strict=True)
    )
    analytics = result["analytics"]
    assert analytics["currency"] == "TRY"
    assert analytics["total_orders"] == valid
    assert analytics["units_sold"] == sum(quantities)
    assert Decimal(str(analytics["total_revenue"])) == expected_revenue


def test_upload_returns_empty_analytics_when_all_records_are_invalid(
    authenticated_client: TestClient,
) -> None:
    invalid_sale = b"ORD-0001,2025-01-07,Wireless Mouse,Electronics,0,549.90,Marmara\n"
    response = authenticated_client.post(
        "/upload", files={"file": ("sales.csv", HEADER + invalid_sale, "text/csv")}
    )

    assert response.status_code == 200
    result = response.json()
    assert result["valid_records"] == 0
    assert result["invalid_records"] == 1
    assert result["preview"] == []
    assert result["analytics"]["average_order_value"] == 0.0
    assert result["analytics"]["monthly_revenue"] == []


@pytest.mark.parametrize(
    ("name", "content", "media_type", "status", "detail"),
    [
        ("sales.txt", HEADER + SALE, "text/plain", 415, "Upload a CSV file."),
        ("sales.csv", HEADER + SALE, "image/png", 415, "Upload a CSV file."),
        ("sales.csv", b"", "text/csv", 400, "CSV file is empty."),
        ("sales.csv", HEADER, "text/csv", 400, "CSV file contains no records."),
        ("sales.csv", HEADER + b'"unterminated', "text/csv", 400, "Malformed CSV"),
        ("sales.csv", HEADER + b"too,few\n", "text/csv", 400, "Malformed CSV"),
        ("sales.csv", HEADER + b"\xff", "text/csv", 400, "Malformed CSV"),
        ("sales.csv", b"order_id\n1\n", "text/csv", 422, "Missing required columns"),
    ],
)
def test_upload_rejects_invalid_files(
    authenticated_client: TestClient,
    name: str, content: bytes, media_type: str, status: int, detail: str,
) -> None:
    response = authenticated_client.post("/upload", files={"file": (name, content, media_type)})

    assert response.status_code == status
    assert detail in response.json()["detail"]


def test_upload_rejects_files_over_five_mib(authenticated_client: TestClient) -> None:
    size = 5 * 1024 * 1024 + 1
    response = authenticated_client.post(
        "/upload", files={"file": ("large.csv", b"x" * size, "text/csv")}
    )

    assert response.status_code == 413


def test_upload_accepts_file_at_size_limit(
    authenticated_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = HEADER + SALE
    monkeypatch.setattr(upload, "MAX_FILE_SIZE", len(content))
    response = authenticated_client.post("/upload", files={"file": ("sales.csv", content, "text/csv")})

    assert response.status_code == 200
    assert response.json()["valid_records"] == 1


def test_health_still_returns_ok(authenticated_client: TestClient) -> None:
    response = authenticated_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
