"""Test the analyst with an isolated database and a mocked Gemini SDK."""

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pyarrow as pa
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
        assert result["answer"] == "Toplam ciro 90,50 ₺."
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


@pytest.fixture
def ranked_sales(authenticated_client: TestClient) -> TestClient:
    content = CSV.splitlines()[0] + b"\n"
    content += (
        b"1,2025-01-01,One,A,1,100,Marmara\n"
        b"2,2025-01-01,Two,C,1,80,Central\n"
        b"3,2025-01-01,Three,B,1,80,Aegean\n"
        b"4,2025-01-01,Four,D,1,40,West\n"
        b"5,2025-01-01,Five,E,1,30,South\n"
        b"6,2025-01-01,Six,F,1,20,East\n"
        b"7,2025-01-01,Seven,G,1,10,North\n"
    )
    response = authenticated_client.post(
        "/upload", files={"file": ("sales.csv", content, "text/csv")},
    )
    assert response.status_code == 200
    assert response.json()["valid_records"] == 7
    return authenticated_client


@pytest.mark.parametrize(
    ("question", "language", "group_by", "size", "expected"),
    [
        ("En çok ciro yapan ilk 3 kategori hangileri?", "tr", "category", 3, ["A", "B", "C"]),
        ("Which are the top 3 categories by revenue?", "en", "category", 3, ["A", "B", "C"]),
        ("En yüksek satışa sahip ilk 5 bölgeyi göster.", "tr", "region", 5,
         ["Marmara", "Aegean", "Central", "West", "South"]),
    ],
)
def test_top_groups(
    ranked_sales: TestClient, gemini: tuple[Mock, Mock], question: str,
    language: str, group_by: str, size: int, expected: list[str],
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "top_n", "language": language,
        "group_by": group_by, "top_n": size, "metric": "revenue",
    })
    response = ranked_sales.post("/ai/ask", json={"question": question})
    assert response.status_code == 200
    result = response.json()["analysis"]
    assert [row[group_by] for row in result["rows"]] == expected
    assert result["truncated"] is False
    assert "additional_analyses" not in response.json()


def test_top_groups_can_rank_by_units_sold(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    seed_sales(authenticated_client)
    gemini[1].return_value.text = json.dumps({
        "operation": "top_n", "language": "en", "group_by": "category",
        "top_n": 1, "metric": "units_sold",
    })
    response = authenticated_client.post("/ai/ask", json={
        "question": "Which category sold the most units?",
    })
    assert response.status_code == 200
    assert response.json()["analysis"]["rows"] == [
        {"category": "Home", "units_sold": "3", "revenue": "30.00"},
    ]


@pytest.mark.parametrize(
    ("question", "language", "fields", "revenue", "share"),
    [
        ("Marmara bölgesinin toplam cirodaki payı yüzde kaç?", "tr",
         {"region": "Marmara"}, "100.00", "27.78"),
        ("What percentage of total revenue comes from Marmara?", "en",
         {"region": "Marmara"}, "100.00", "27.78"),
        ("En çok ciro yapan 3 kategorinin toplam cirodaki payı nedir?", "tr",
         {"group_by": "category", "top_n": 3}, "260.00", "72.22"),
    ],
)
def test_revenue_share(
    ranked_sales: TestClient, gemini: tuple[Mock, Mock], question: str,
    language: str, fields: dict[str, object], revenue: str, share: str,
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "percentage_share", "language": language, **fields,
    })
    response = ranked_sales.post("/ai/ask", json={"question": question})
    assert response.status_code == 200
    row, = response.json()["analysis"]["rows"]
    assert row["revenue"] == revenue
    assert row["total_revenue"] == "360.00"
    assert row["percentage_share"] == share
    assert (f"%{share.replace('.', ',')}" if language == "tr" else f"{share}%") in response.json()["answer"]


def test_share_uses_unrounded_revenue_and_explicit_year_scope(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    content = CSV.splitlines()[0] + b"\n" + (
        b"1,2025-01-01,One,A,1,0.005,Marmara\n"
        b"2,2025-01-02,Two,A,1,0.035,East\n"
        b"3,2024-01-01,Three,A,1,1.00,Marmara\n"
    )
    upload = authenticated_client.post(
        "/upload", files={"file": ("sales.csv", content, "text/csv")},
    )
    assert upload.json()["valid_records"] == 3
    gemini[1].return_value.text = json.dumps({
        "operation": "percentage_share", "language": "en", "year": 2025,
        "region": "marmara",
    })
    response = authenticated_client.post(
        "/ai/ask", json={"question": "What was Marmara's revenue share in 2025?"},
    )
    assert response.status_code == 200
    assert response.json()["analysis"]["rows"] == [{
        "region": "marmara", "revenue": "0.01", "total_revenue": "0.04",
        "percentage_share": "12.50",
    }]


@pytest.mark.parametrize("size", [0, -1, 21, 1.5, "3", True])
def test_top_n_rejects_invalid_size_before_querying(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch, size: object,
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "top_n", "language": "en", "group_by": "category", "top_n": size,
    })
    engine = Mock(side_effect=AssertionError("The database must not be used"))
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": f"Top {size} categories"})
    assert response.status_code == 502
    engine.assert_not_called()


@pytest.mark.parametrize(
    "invalid_spec",
    [
        {"operation": "top_n", "group_by": "order_id", "top_n": 3},
        {"operation": "top_n", "group_by": "region", "top_n": 3, "metric": "unit_price"},
        {"operation": "percentage_share", "region": "Marmara", "top_n": 3, "group_by": "region"},
        {"operation": "percentage_share", "top_n": 3},
        {"operation": "total_revenue", "sql": "raw statement"},
    ],
)
def test_rejects_invalid_additional_analysis_before_querying(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch, invalid_spec: dict[str, object],
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "total_revenue", "language": "en", "additional_analyses": [invalid_spec],
    })
    engine = Mock(side_effect=AssertionError("The database must not be used"))
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": "Analyze sales"})
    assert response.status_code == 502
    assert "order_id" not in response.text
    engine.assert_not_called()


def test_multiple_analyses_keep_the_original_response_fields(
    ranked_sales: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "top_n", "language": "en", "group_by": "category", "top_n": 3,
        "additional_analyses": [
            {"operation": "percentage_share", "region": "Marmara"},
            {"operation": "total_revenue"},
        ],
    })
    response = ranked_sales.post("/ai/ask", json={
        "question": "Show the top 3 categories, Marmara's revenue share, and total revenue.",
    })
    assert response.status_code == 200
    payload = response.json()
    assert "A, B, C" in payload["answer"]
    assert "27.78%" in payload["answer"]
    assert "₺360.00" in payload["answer"]
    assert payload["analysis"]["plan"]["operation"] == "top_n"
    assert [result["plan"]["operation"] for result in payload["additional_analyses"]] == [
        "percentage_share", "total_revenue",
    ]


def test_postgresql_share_uses_bound_region() -> None:
    region = "Marmara's Region"
    plan = ai_analyst.AnalysisPlan(operation="percentage_share", language="en", region=region)
    compiled = ai_analyst._sales_query(plan).compile(dialect=postgresql.dialect())
    assert region.lower() not in str(compiled).lower()
    assert region.lower() in compiled.params.values()


def test_streamlit_displays_the_endpoint_answer(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    gemini[1].return_value.text = json.dumps({
        "operation": "total_revenue", "language": "en",
        "additional_analyses": [{"operation": "percentage_share", "region": "West"}],
    })
    client = authenticated_client
    seed_sales(client)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: client.get("/health"))
    post = Mock(side_effect=lambda *a, **kw: client.post(
        "/ai/ask", json=kw["json"], headers=kw["headers"],
    ))
    monkeypatch.setattr("requests.post", post)
    ui = AppTest.from_file(str(ROOT / "frontend" / "app.py")).run()
    ui._page_hash = next(
        link.proto.page_script_hash for link in ui.sidebar.page_link
        if link.value == "AI Data Analyst"
    )
    ui.run()
    ui.text_area[0].set_value("What was total revenue, and what was West's share?")
    ui.button[0].click().run()

    assert not ui.exception
    assert any("Total revenue was ₺120.50." in item.value for item in ui.text)
    assert any("West accounted for 75.10%" in item.value for item in ui.text)
    assert ui.dataframe[0].value.iloc[0]["revenue"] == Decimal("120.50")
    assert ui.dataframe[1].value.iloc[0]["percentage_share"] == Decimal("75.10")

    ui.sidebar.selectbox[0].set_value("tr").run()

    assert not ui.exception
    assert any("Toplam ciro 120,50 ₺." in item.value for item in ui.text)
    assert any("%75,10" in item.value for item in ui.text)
    revenue_table = ui.dataframe[0].proto.arrow_data
    assert pa.types.is_decimal(pa.ipc.open_stream(revenue_table.data).schema.field("revenue").type)
    display = pa.ipc.open_stream(revenue_table.styler.display_values).read_all()
    assert display.column("revenue").to_pylist() == ["120,50 ₺"]
    post.assert_called_once()
    assert post.call_args.kwargs["json"]["language"] == "en"
    gemini[1].assert_called_once()


@pytest.mark.parametrize(
    ("question", "plan_language", "language", "answer"),
    [
        ("Toplam ciro nedir?", "tr", "en", "Total revenue was ₺120.50."),
        ("What was total revenue?", "en", "tr", "Toplam ciro 120,50 ₺."),
    ],
)
def test_requested_language_controls_answer_without_changing_rows(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock], question: str,
    plan_language: str, language: str, answer: str,
) -> None:
    seed_sales(authenticated_client)
    gemini[1].return_value.text = json.dumps({
        "operation": "total_revenue", "language": plan_language,
    })
    response = authenticated_client.post("/ai/ask", json={"question": question, "language": language})

    assert response.status_code == 200
    assert response.json()["answer"] == answer
    assert response.json()["analysis"]["rows"] == [{"revenue": "120.50"}]
    gemini[1].assert_called_once()
    assert gemini[1].call_args.kwargs["contents"] == question


def test_analyst_rejects_unknown_language(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
) -> None:
    response = authenticated_client.post(
        "/ai/ask", json={"question": "What was total revenue?", "language": "fr"},
    )
    assert response.status_code == 422
    gemini[0].assert_not_called()


@pytest.mark.parametrize(
    ("operation", "status", "key", "expected"),
    [
        ("total_revenue", 200, "answer", "Eşleşen satış kaydı bulunamadı."),
        ("unsupported", 422, "detail", "Bu soru desteklenmiyor."),
    ],
)
def test_analyst_localizes_empty_and_unsupported_answers(
    authenticated_client: TestClient, gemini: tuple[Mock, Mock],
    operation: str, status: int, key: str, expected: str,
) -> None:
    gemini[1].return_value.text = json.dumps({"operation": operation, "language": "en"})
    response = authenticated_client.post(
        "/ai/ask", json={"question": "Analyze my sales", "language": "tr"},
    )
    assert response.status_code == status
    assert response.json()[key].startswith(expected)
