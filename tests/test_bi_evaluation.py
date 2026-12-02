"""Evaluate bilingual BI requests against independently calculated synthetic outcomes."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from streamlit.testing.v1 import AppTest

from backend import database
from backend.analytics_engine import build_query
from backend.analytics_plan import AnalysisPlan

CASES = json.loads(Path(__file__).with_name("bi_evaluation.json").read_text(encoding="utf-8"))
CSV = (
    "order_id,order_date,product_name,category,quantity,unit_price,region\n"
    "A,2025-01-02,Laptop,Electronics,2,100,Marmara\n"
    "B,2025-01-15,Mug,Home & Kitchen,3,10,Aegean\n"
    "C,2025-02-02,Laptop,Electronics,1,100,Marmara\n"
    "D,2025-02-15,Mug,Home & Kitchen,2,10,Aegean\n"
    "E,2025-03-02,Shirt,Apparel,3,20,Marmara\n"
    "F,2025-04-02,Shirt,Apparel,4,20,Marmara\n"
    "G,2025-05-02,Mug,Home & Kitchen,10,10,Aegean\n"
    "H,2025-06-02,Laptop,Electronics,1,100,Marmara\n"
    "I,2025-07-02,Shirt,Apparel,6,20,Marmara\n"
    "J,2025-08-02,Laptop,Electronics,2,100,Marmara\n"
    "K,2025-09-02,Laptop,Electronics,12,100,Marmara\n"
    "L,2025-10-02,Shirt,Apparel,7,20,Marmara\n"
    "M,2024-11-02,Mug,Home & Kitchen,1,10,Aegean\n"
)


@pytest.fixture
def seeded_client(authenticated_client: TestClient) -> TestClient:
    response = authenticated_client.post("/upload", files={"file": ("bi.csv", CSV.encode(), "text/csv")})
    assert response.status_code == 200
    assert response.json()["valid_records"] == 13
    return authenticated_client


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    generate = Mock()
    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    monkeypatch.setenv("GEMINI_API_KEY", "mock-only")
    monkeypatch.setattr("google.genai.Client", lambda **_: nullcontext(client))
    return generate


def _subset(actual, expected):
    if isinstance(expected, dict):
        return all(key in actual and _subset(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_subset(a, e) for a, e in zip(actual, expected, strict=True))
    return actual == expected


@pytest.mark.parametrize("language", ["tr", "en"])
@pytest.mark.parametrize("case", CASES, ids=[item["id"] for item in CASES])
def test_bi_evaluation(seeded_client, provider, case, language):
    expected = case["expected"]
    plan = {**case["plan"], "language": language}
    provider.return_value.text = json.dumps(plan)
    question = case["questions"][language]
    body = {"question": question, "language": language}
    if "contexts" in expected:
        body["context"] = expected["contexts"][language == "en"]
    response = seeded_client.post("/ai/ask", json=body)
    assert response.status_code == expected.get("status", 200), response.text
    assert provider.call_count == (0 if expected.get("no_provider") else 1)
    if response.status_code != 200:
        return
    payload = response.json()
    result = payload["analysis"]
    assert _subset(result["plan"], {key: value for key, value in plan.items() if key != "additional_analyses"})
    assert result["outcome"] == expected.get("outcome", "supported")
    if "contexts" in expected:
        assert json.loads(provider.call_args.kwargs["contents"])["previous_questions"] == body["context"]
    actual = result["rows"]
    if "rows" not in expected:
        assert actual == []
    for row in expected.get("rows", []):
        assert any(_subset(candidate, row) for candidate in actual), (row, actual)
    if "count" in expected:
        assert len(actual) == expected["count"]
    if "first" in expected:
        assert expected["first"] in actual[0].values()
    if "change" in expected:
        assert _subset(result["changes"], expected["change"])
    if "anomaly" in expected:
        assert result["anomaly_status"] == expected["anomaly"]
    if "additional" in expected:
        extra = payload["additional_analyses"][0]
        assert _subset(extra["plan"], plan["additional_analyses"][0])
        assert any(_subset(row, expected["additional"]) for row in extra["rows"])
    assert payload["answer"]


def test_semantic_invalid_composition_gets_one_repair(seeded_client, provider):
    initial = {"operation": "semantic", "language": "en", "semantic": {"measures": ["revenue", "revenue"]}}
    corrected = {**initial, "year": 2025, "semantic": {"measures": ["revenue", "units_sold"]}}
    provider.side_effect = [SimpleNamespace(text=json.dumps(value)) for value in (initial, corrected)]
    response = seeded_client.post("/ai/ask", json={"question": "Revenue and units in 2025?"})
    assert response.status_code == 200
    assert response.json()["analysis"]["rows"] == [{"revenue": "2350.00", "units_sold": "53"}]
    assert provider.call_count == 2
    assert "previous plan was inconsistent" in provider.call_args.kwargs["config"].system_instruction


def test_second_invalid_semantic_plan_does_not_execute(authenticated_client, provider, monkeypatch):
    provider.return_value.text = '{"operation":"semantic","language":"tr","semantic":{"measures":[]}}'
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": "2025 cirosu?", "language": "tr"})
    assert response.status_code == 502
    assert "Bu analizi hazırlayamadım" in response.json()["detail"]
    assert provider.call_count == 2
    engine.assert_not_called()


def test_semantic_groups_merge_known_bilingual_labels(seeded_client, provider):
    payload = CSV.splitlines()[0] + "\nN,2025-01-20,Mug,Ev ve Mutfak,3,10,Ege\n"
    uploaded = seeded_client.post("/upload", files={"file": ("aliases.csv", payload.encode(), "text/csv")})
    assert uploaded.json()["valid_records"] == 1
    provider.return_value.text = json.dumps({
        "language": "tr", "operation": "semantic", "year": 2025, "month": 1,
        "semantic": {"measures": ["revenue"], "dimensions": ["category", "region"]},
    })
    response = seeded_client.post("/ai/ask", json={"question": "Ocak 2025 kategori ve bölge cirosu"})
    assert response.status_code == 200
    assert {"category": "Home & Kitchen", "region": "Aegean", "revenue": "60.00"} in response.json()["analysis"]["rows"]
    assert len(response.json()["analysis"]["rows"]) == 2


def test_unknown_semantic_field_stops_before_sql(authenticated_client, provider, monkeypatch):
    provider.return_value.text = json.dumps({
        "operation": "semantic", "language": "en",
        "semantic": {"measures": ["revenue"], "numeric_filters": [{"field": "unlisted", "operator": "eq", "value": 1}]},
    })
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": "Use a field outside the catalog"})
    assert response.status_code == 502
    provider.assert_called_once()
    engine.assert_not_called()


@pytest.mark.parametrize("semantic", [
    {"measures": ["revenue"], "dimensions": ["quarter", "month"]},
    {"measures": ["revenue"], "numeric_filters": [{"field": "order_value", "operator": "gte", "value": "NaN"}]},
    {"measures": ["revenue"], "numeric_filters": [{"field": "unknown", "operator": "eq", "value": 1}]},
    {"measures": ["revenue"], "dimensions": ["region"], "limit": 21, "order_by": {"measure": "revenue", "direction": "asc"}},
    {"measures": ["revenue"], "dimensions": ["region"], "order_by": {"measure": "order_count", "direction": "asc"}},
])
def test_semantic_composition_rejects_unsafe_or_unbounded_fields(semantic):
    with pytest.raises(ValidationError):
        AnalysisPlan.model_validate({"operation": "semantic", "language": "en", "semantic": semantic})


def test_postgresql_binds_semantic_labels_and_numeric_filter():
    name = "O'Reilly"
    plan = AnalysisPlan.model_validate({
        "operation": "semantic", "language": "en", "products": [name],
        "semantic": {"measures": ["revenue"], "dimensions": ["quarter", "region"],
                     "numeric_filters": [{"field": "unit_price", "operator": "gte", "value": "123.45"}]},
    })
    compiled = build_query(plan).compile(dialect=postgresql.dialect())
    assert name not in str(compiled)
    assert "123.45" not in str(compiled)
    assert any(isinstance(value, list) and name in value for value in compiled.params.values())
    assert any(str(value) == "123.45" for value in compiled.params.values())


def test_streamlit_shows_localized_semantic_chart_and_table(seeded_client, provider, monkeypatch):
    plan = {"operation": "semantic", "year": 2025, "language": "en",
            "semantic": {"measures": ["revenue"], "dimensions": ["quarter"]}}
    provider.return_value.text = json.dumps(plan)
    monkeypatch.setattr(
        "requests.post", lambda _url, **kwargs: seeded_client.post("/ai/ask", json=kwargs["json"]),
    )
    ui = AppTest.from_string("from frontend.ai_analyst import render_ai_analyst\nrender_ai_analyst()")
    ui.session_state["workspace_language"] = "tr"
    ui.run()
    for _ in range(2):
        ui.chat_input[0].set_value("2025 çeyreklik ciro").run()
        assert not ui.exception
    assert len(ui.get("vega_lite_chart")) == 2
    assert len(ui.dataframe) == 2
    assert any("Çeyrek 1" in item.value for item in ui.text)
