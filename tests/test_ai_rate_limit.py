"""Exercise the AI limit without contacting Gemini or production PostgreSQL."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import ai_analyst, ai_rate_limit
from backend.main import app

QUESTION = {"question": "What was total revenue?"}
CSV = (
    b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
    b"1,2025-01-02,Mouse,Tech,2,20.25,West\n"
)


@pytest.fixture
def classify(monkeypatch: pytest.MonkeyPatch) -> Mock:
    call = Mock(return_value=ai_analyst.AnalysisPlan(
        operation="total_revenue", language="en",
    ))
    monkeypatch.setattr(ai_analyst, "classify_question", call)
    return call


def test_limit_ignores_spoofed_headers_and_leaves_other_endpoints_available(
    monkeypatch: pytest.MonkeyPatch, classify: Mock, app_access_key: str,
) -> None:
    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("TRUST_RENDER_FREE_PROXY", "true")
    auth = {"X-App-Key": app_access_key}
    client = TestClient(app, client=("203.0.113.10", 50000), headers=auth)

    for index in range(5):
        headers = {"X-Forwarded-For": f"192.0.2.{index}", "CF-Connecting-IP": f"192.0.2.{index}"}
        assert client.post("/ai/ask", json=QUESTION, headers=headers).status_code == 200

    response = client.post(
        "/ai/ask", json=QUESTION,
        headers={"X-Forwarded-For": "192.0.2.200", "CF-Connecting-IP": "192.0.2.200"},
    )
    assert response.status_code == 429
    assert 1 <= int(response.headers["Retry-After"]) <= 60
    assert classify.call_count == 5

    assert client.get("/health").status_code == 200
    upload = client.post("/upload", files={"file": ("sales.csv", CSV, "text/csv")})
    assert upload.status_code == 200
    assert upload.json()["valid_records"] == 1
    other = TestClient(app, client=("203.0.113.11", 50000), headers=auth)
    assert other.post("/ai/ask", json=QUESTION).status_code == 200


def test_render_free_limits_by_edge_ip_and_ignores_forwarded_for(
    monkeypatch: pytest.MonkeyPatch, classify: Mock, app_access_key: str,
) -> None:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("TRUST_RENDER_FREE_PROXY", "true")
    client = TestClient(app, client=("10.0.0.5", 50000), headers={"X-App-Key": app_access_key})

    for index in range(5):
        response = client.post("/ai/ask", json=QUESTION, headers={
            "CF-Connecting-IP": "203.0.113.10",
            "X-Forwarded-For": f"192.0.2.{index}, 203.0.113.10, 10.0.0.9",
        })
        assert response.status_code == 200

    # IPv4-mapped IPv6 must belong to the same bucket as IPv4.
    response = client.post(
        "/ai/ask", json=QUESTION, headers={"CF-Connecting-IP": "::ffff:203.0.113.10"},
    )
    assert response.status_code == 429
    assert classify.call_count == 5
    response = client.post(
        "/ai/ask", json=QUESTION, headers={"CF-Connecting-IP": "203.0.113.11"},
    )
    assert response.status_code == 200


def test_missing_or_ambiguous_edge_ips_share_a_fallback_bucket(
    monkeypatch: pytest.MonkeyPatch, classify: Mock, authenticated_client: TestClient,
) -> None:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("TRUST_RENDER_FREE_PROXY", "true")
    client = authenticated_client

    for index in range(5):
        response = client.post("/ai/ask", json=QUESTION, headers={
            "X-Forwarded-For": f"192.0.2.{index}",
        })
        assert response.status_code == 200
    for headers in (
        {"CF-Connecting-IP": "not-an-ip"},
        {"CF-Connecting-IP": "203.0.113.10, 203.0.113.11"},
        [("CF-Connecting-IP", "203.0.113.10"), ("CF-Connecting-IP", "203.0.113.11")],
    ):
        assert client.post("/ai/ask", json=QUESTION, headers=headers).status_code == 429
    assert classify.call_count == 5


def test_retry_after_uses_first_request_in_the_sliding_window() -> None:
    clock = Mock(return_value=100.0)
    limiter = ai_rate_limit.AIRateLimiter(clock=clock)
    for second in (100.0, 101.0, 102.0, 103.0, 104.0):
        clock.return_value = second
        assert limiter.retry_after("203.0.113.10") is None
    clock.return_value = 159.2
    assert limiter.retry_after("203.0.113.10") == 1
    clock.return_value = 160.0
    assert limiter.retry_after("203.0.113.10") is None
    assert limiter.retry_after("203.0.113.10") == 1


def test_full_limiter_keeps_existing_buckets_until_they_expire() -> None:
    clock = Mock(return_value=100.0)
    limiter = ai_rate_limit.AIRateLimiter(clock=clock, max_clients=1)
    for _ in range(5):
        assert limiter.retry_after("203.0.113.10") is None
    assert limiter.retry_after("203.0.113.11") == 60
    assert limiter.retry_after("203.0.113.10") == 60
    clock.return_value = 160.0
    assert limiter.retry_after("203.0.113.11") is None
