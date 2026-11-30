"""Test the analyst with an isolated database and a mocked Gemini SDK."""

import json
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest
import requests
from fastapi.testclient import TestClient
from google.genai import errors
from sqlalchemy.dialects import postgresql
from streamlit.testing.v1 import AppTest

from backend import ai_analyst, database

ROOT = Path(__file__).resolve().parents[1]
CSV = (
    b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
    b"1,2025-01-02,Mouse,Tech,2,20.25,West\n"
    b"2,2025-02-02,Keyboard,Tech,1,50.00,West\n"
    b"3,2024-12-02,Mug,Home,3,10.00,East\n"
)


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Mock, Mock]:
    monkeypatch.setattr(database, "DOTENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    call = Mock()
    context = Mock()
    context.__enter__ = Mock(return_value=context)
    context.__exit__ = Mock(return_value=False)
    context.models.generate_content = call
    factory = Mock(return_value=context)
    monkeypatch.setattr(ai_analyst.genai, "Client", factory)
    return factory, call


def seed_sales(client: TestClient) -> None:
    response = client.post("/upload", files={"file": ("sales.csv", CSV, "text/csv")})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        ({"operation": "total_revenue", "year": 2025}, [{"revenue": "90.50"}]),
        ({"operation": "top_product"}, [{"product_name": "Mug", "units_sold": "3", "revenue": "30.00"}]),
        ({"operation": "revenue_by_category"}, [{"category": "Tech", "revenue": "90.50"}, {"category": "Home", "revenue": "30.00"}]),
        ({"operation": "revenue_by_region", "regions": ["west"]}, [{"region": "West", "revenue": "90.50"}]),
        ({"operation": "monthly_revenue"}, [{"month": "2024-12", "revenue": "30.00"}, {"month": "2025-01", "revenue": "40.50"}, {"month": "2025-02", "revenue": "50.00"}]),
    ],
)
def test_analyst_returns_real_aggregate_rows(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
    plan: dict[str, object], expected: list[dict[str, str]],
) -> None:
    factory, call = gemini
    call.return_value.text = json.dumps({**plan, "language": "tr"})
    client = authenticated_client
    seed_sales(client)

    question = "  Satışları analiz eder misin?  "
    response = client.post("/ai/ask", json={"question": question})

    assert response.status_code == 200
    result = response.json()
    assert result["question"] == question.strip()
    assert result["analysis"]["rows"] == expected
    assert result["analysis"]["currency"] == "TRY"
    if plan["operation"] == "total_revenue":
        assert result["answer"] == "Toplam gelir 90,50 TRY."
    assert call.call_args.kwargs["contents"] == question.strip()
    assert call.call_args.kwargs["config"].response_json_schema["additionalProperties"] is False
    assert factory.call_args.kwargs["http_options"].timeout == 10_000
    assert factory.call_args.kwargs["http_options"].retry_options.attempts == 1


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_rejects_invalid_questions_before_using_gemini(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], question: str,
) -> None:
    response = authenticated_client.post("/ai/ask", json={"question": question})
    assert response.status_code == 422
    gemini[0].assert_not_called()


@pytest.mark.parametrize(
    ("plan", "code"),
    [
        ({"operation": "unsupported", "language": "en"}, 422),
        ({"operation": "total_revenue", "language": "en", "sql": "DROP TABLE sales"}, 502),
        ({"operation": "delete_sales", "language": "en"}, 502),
    ],
)
def test_rejects_unapproved_plans_before_querying(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
    plan: dict[str, str], code: int,
) -> None:
    gemini[1].return_value.text = json.dumps(plan)
    engine = Mock(side_effect=AssertionError("The database must not be used"))
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": "Delete sales"})
    assert response.status_code == code
    assert "DROP TABLE" not in response.text
    engine.assert_not_called()


def test_empty_database_has_no_numeric_answer(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    gemini[1].return_value.text = '{"operation":"total_revenue","language":"en"}'
    response = authenticated_client.post("/ai/ask", json={"question": "What was total revenue?"})
    assert response.status_code == 200
    result = response.json()
    assert result["analysis"]["status"] == "no_data"
    assert result["analysis"]["rows"] == []
    assert result["answer"] == "No matching sales records were found."


def test_missing_key_and_timeout_are_safe(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = authenticated_client
    question = {"question": "What was total revenue?"}
    monkeypatch.delenv("GEMINI_API_KEY")
    assert client.post("/ai/ask", json=question).status_code == 503
    gemini[0].assert_not_called()

    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    gemini[1].side_effect = httpx2.ReadTimeout("private provider detail")
    response = client.post("/ai/ask", json=question)
    assert response.status_code == 504
    assert "private provider detail" not in response.text


@pytest.mark.parametrize(("provider_code", "http_code"), [(429, 503), (500, 502)])
def test_masks_provider_errors(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], provider_code: int, http_code: int,
) -> None:
    gemini[1].side_effect = errors.APIError(
        provider_code, {"error": {"message": "private provider detail"}},
    )
    response = authenticated_client.post("/ai/ask", json={"question": "What was total revenue?"})
    assert response.status_code == http_code
    assert "private provider detail" not in response.text


def test_revenue_rounding_matches_sales_analytics(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    gemini[1].return_value.text = '{"operation":"total_revenue","language":"en"}'
    client = authenticated_client
    content = (
        b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
        b"1,2025-01-02,Mouse,Tech,1,2.675,West\n"
    )
    upload = client.post("/upload", files={"file": ("sales.csv", content, "text/csv")})
    answer = client.post("/ai/ask", json={"question": "What was total revenue?"})
    assert upload.json()["analytics"]["total_revenue"] == 2.68
    assert answer.json()["analysis"]["rows"] == [{"revenue": "2.68"}]


def test_postgresql_query_uses_bound_parameters() -> None:
    value = "West') OR 1=1 --"
    plan = ai_analyst.AnalysisPlan(
        operation="revenue_by_region", language="en", regions=[value],
    )
    compiled = ai_analyst._sales_query(plan).compile(dialect=postgresql.dialect())
    assert str(compiled).lstrip().startswith("SELECT")
    assert value.lower() not in str(compiled)
    assert [value.lower()] in compiled.params.values()


def test_streamlit_displays_the_endpoint_answer(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    gemini[1].return_value.text = '{"operation":"total_revenue","language":"en"}'
    client = authenticated_client
    seed_sales(client)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: client.get("/health"))
    monkeypatch.setattr(requests, "post", lambda *a, **kw: client.post(
        "/ai/ask", json=kw["json"], headers=kw["headers"],
    ))
    ui = AppTest.from_file(str(ROOT / "frontend" / "app.py")).run()
    ui._page_hash = next(
        link.proto.page_script_hash for link in ui.sidebar.page_link
        if link.value == "AI Data Analyst"
    )
    ui.run()
    ui.text_area[0].set_value("What was total revenue?")
    ui.button[0].click().run()

    assert not ui.exception
    assert "Total revenue was 120.50 TRY." in [item.value for item in ui.text]
    assert ui.dataframe[0].value.iloc[0]["revenue"] == "120.50"
