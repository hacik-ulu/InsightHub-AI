"""Verify sales credentials, dataset lifetimes and request-level isolation."""

from io import StringIO
from secrets import token_urlsafe
from time import time
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend import ai_analyst, ai_rate_limit, sales_storage
from backend.analytics_plan import AnalysisPlan
from backend.data_cleaning import clean_sales
from backend.data_validation import read_sales_csv
from backend.main import app

HEADER = "order_id,order_date,product_name,category,quantity,unit_price,region\n"
DATASET_HEADER = "X-Sales-Dataset"


def _csv(price: int) -> str:
    return HEADER + f"same-order,2025-01-01,Test item,Test category,2,{price},Marmara\n"


def _upload(client: TestClient, price: int, token: str | None = None):
    return client.post(
        "/upload", files={"file": ("sales.csv", _csv(price).encode(), "text/csv")},
        headers={DATASET_HEADER: token} if token else {},
    )


def test_sales_visitors_are_isolated_and_expired_datasets_are_purged(app_access_key, test_database, monkeypatch):
    clock = [0.0]
    wall = [int(time())]
    monkeypatch.setitem(vars(sales_storage), "time", lambda: wall[0])
    monkeypatch.setattr(ai_rate_limit, "limiter", ai_rate_limit.AIRateLimiter(clock=lambda: clock[0]))
    monkeypatch.setattr(
        ai_analyst, "classify_question", lambda *args, **kwargs: AnalysisPlan(operation="total_revenue", language="en"),
    )
    old, _ = clean_sales(read_sales_csv(StringIO(_csv(999))))
    sales_storage.save_sales(old)
    headers = {"X-App-Key": app_access_key}
    with TestClient(app, headers=headers) as a, TestClient(app, headers=headers) as b:
        baseline = a.get("/sales/analytics").json()
        assert baseline["total_orders"] == 500
        assert baseline["total_revenue"] == 1478763.10
        personal_a = _upload(a, 13).json()["dataset_token"]
        personal_b = _upload(b, 29).json()["dataset_token"]
        assert personal_a != personal_b
        scope_a = str(uuid4())

        def dashboard(client, token=None):
            return client.get("/sales/analytics", headers={DATASET_HEADER: token} if token else {})

        def ask(client, token=None, session_id=scope_a, conversation_token=None):
            clock[0] += 61
            return client.post("/ai/ask", json={
                "question": "What was total revenue?",
                "conversation": {"session_id": session_id, "token": conversation_token},
            }, headers={DATASET_HEADER: token} if token else {})

        for client, token, total in ((a, personal_a, 26), (b, personal_b, 58)):
            response = dashboard(client, token)
            assert response.json()["total_revenue"] == total
            assert response.headers["Cache-Control"] == "no-store"
            assert ask(client, token).json()["analysis"]["rows"] == [{"revenue": f"{total}.00"}]
        assert dashboard(a).json() == dashboard(b).json() == baseline
        assert ask(b).json()["analysis"]["rows"] == [{"revenue": "1478763.10"}]
        assert TestClient(app).get("/sales/analytics", headers={DATASET_HEADER: personal_a}).status_code == 401
        assert dashboard(b, token_urlsafe(32)).status_code == 410
        assert ask(b, scope_a).status_code == 410
        assert b.get("/sales/analytics", headers=[
            (DATASET_HEADER, personal_a), (DATASET_HEADER, personal_b),
        ]).status_code == 410

        old_context = ask(a, personal_a).json()["conversation_token"]
        assert ask(b, personal_b, conversation_token=old_context).status_code == 422
        assert ask(a, personal_a, session_id=str(uuid4()), conversation_token=old_context).status_code == 422
        rejected = a.post("/upload", files={"file": ("bad.csv", b"", "text/csv")}, headers={DATASET_HEADER: personal_a})
        assert rejected.status_code == 400
        assert "dataset_token" not in _upload(a, 0, personal_a).json()
        assert dashboard(a, personal_a).json()["total_revenue"] == 26

        replacement = _upload(a, 41, personal_a).json()["dataset_token"]
        assert dashboard(a, personal_a).status_code == 410
        assert ask(a, replacement, conversation_token=old_context).status_code == 422
        assert ask(a, replacement).json()["analysis"]["rows"] == [{"revenue": "82.00"}]
        assert dashboard(b, personal_b).json()["total_revenue"] == 58
        with test_database.connect() as connection:
            stored_keys = set(connection.execute(select(sales_storage.DATASETS.c.id)).scalars())
        assert stored_keys == {sales_storage.dataset_key(replacement), sales_storage.dataset_key(personal_b)}

        assert TestClient(app).delete("/sales/dataset", headers={DATASET_HEADER: replacement}).status_code == 401
        assert b.delete("/sales/dataset", headers={DATASET_HEADER: sales_storage.dataset_key(replacement)}).status_code == 410
        removed = a.delete(
            "/sales/dataset", headers={DATASET_HEADER: replacement},
            params={"dataset_id": sales_storage.dataset_key(personal_b)},
        )
        assert removed.status_code == 204
        assert removed.headers["Cache-Control"] == "no-store"
        assert dashboard(a, replacement).status_code == 410
        assert dashboard(a).json() == baseline
        assert dashboard(b, personal_b).json()["total_revenue"] == 58

        wall[0] += 60
        newer = _upload(a, 50).json()["dataset_token"]
        wall[0] += sales_storage.DATASET_SECONDS - 59
        assert ask(b, personal_b).status_code == 410
        sales_storage.purge_expired_datasets()
        with test_database.connect() as connection:
            assert connection.execute(select(sales_storage.DATASETS.c.id)).scalar_one() == sales_storage.dataset_key(newer)
            assert connection.execute(select(sales_storage.PRIVATE_SALES.c.dataset_id)).scalar_one() == sales_storage.dataset_key(newer)
        assert dashboard(a, newer).json()["total_revenue"] == 100
        assert dashboard(a).json() == baseline
