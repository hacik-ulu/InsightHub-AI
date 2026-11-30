"""Test database configuration, duplicate handling, and upload transactions."""

from decimal import Decimal
from io import StringIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend import database
from backend.data_cleaning import clean_sales
from backend.data_validation import read_sales_csv
from backend.sales_storage import Sale, save_sales

HEADER = "order_id,order_date,product_name,category,quantity,unit_price,region\n"
FIRST = "ORD-0001,2025-01-07,Mouse,Electronics,2,549.90,Marmara\n"


def test_reads_neon_settings_with_environment_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "DATABASE_URL=postgresql://demo.neon.tech/dotenv_db\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(database, "DOTENV_PATH", dotenv)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    url = database._database_url()
    assert url.drivername == "postgresql+psycopg"
    assert url.database == "dotenv_db"
    assert url.query["sslmode"] == "require"
    assert url.query["channel_binding"] == "require"

    monkeypatch.setenv(
        "DATABASE_URL", "postgresql://demo.neon.tech/env_db"
    )
    assert database._database_url().database == "env_db"


def test_upload_preserves_first_record_and_inserts_new_orders(
    test_database: Engine, authenticated_client: TestClient,
) -> None:
    invalid = "ORD-0002,2025-01-07,Mouse,Electronics,0,549.90,Marmara\n"
    def upload(body: str):
        return authenticated_client.post(
            "/upload", files={"file": ("sales.csv", body.encode(), "text/csv")}
        )

    response = upload(HEADER + FIRST + invalid)
    assert response.status_code == 200
    assert response.json()["valid_records"] == 1
    assert response.json()["analytics"]["total_orders"] == 1
    assert upload(HEADER + FIRST).status_code == 200
    changed = "ORD-0001,2025-02-03,Keyboard,Electronics,3,199.95,Aegean\n"
    new = "ORD-0003,2025-02-04,Keyboard,Electronics,1,100.00,Aegean\n"
    response = upload(HEADER + changed + new)
    assert response.status_code == 200
    assert response.json()["analytics"]["total_orders"] == 2

    with Session(test_database) as session:
        sale, added = session.scalars(select(Sale).order_by(Sale.order_id)).all()
        assert sale.order_id == "ORD-0001"
        assert sale.order_date.isoformat() == "2025-01-07"
        assert sale.product_name == "Mouse"
        assert sale.quantity == 2
        assert sale.unit_price == Decimal("549.90")
        assert sale.region == "Marmara"
        assert added.order_id == "ORD-0003"


def test_failed_batch_rolls_back_new_records(test_database: Engine) -> None:
    batch, _ = clean_sales(read_sales_csv(StringIO(HEADER + FIRST)))
    save_sales(batch)

    incoming = (
        "ORD-0001,2025-02-03,Keyboard,Electronics,3,199.95,Aegean\n"
        "ORD-0002,2025-02-03,Keyboard,Electronics,4,199.95,Aegean\n"
        "ORD-0003,2025-02-04,Mouse,Electronics,2,10.00,Marmara\n"
    )
    batch, _ = clean_sales(read_sales_csv(StringIO(HEADER + incoming)))
    batch.loc[2, "quantity"] = 0

    with pytest.raises(IntegrityError):
        save_sales(batch)

    with Session(test_database) as session:
        sale = session.scalars(select(Sale)).one()
        assert sale.order_id == "ORD-0001"
        assert sale.product_name == "Mouse"
        assert sale.quantity == 2


def test_upload_reports_database_failure_without_exposing_details(
    monkeypatch: pytest.MonkeyPatch, authenticated_client: TestClient,
) -> None:
    def unavailable() -> Engine:
        raise database.DatabaseConfigurationError("private connection detail")

    monkeypatch.setattr(database, "get_engine", unavailable)
    response = authenticated_client.post(
        "/upload", files={"file": ("sales.csv", (HEADER + FIRST).encode(), "text/csv")}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Sales records could not be saved. Try again later."}
