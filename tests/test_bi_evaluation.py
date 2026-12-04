"""Evaluate bilingual BI requests against independently calculated synthetic outcomes."""

import json
import logging
from contextlib import nullcontext
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from google.genai.errors import APIError
from httpx2 import ConnectError, ConnectTimeout, ReadTimeout
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from streamlit.testing.v1 import AppTest

from backend import ai_analyst, database
from backend import analysis_runtime
from backend import sales_conversation
from backend.analytics_engine import build_query
from backend.analytics_plan import AnalysisPlan
from frontend.ai_analyst import _display_answer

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
        assert provider.call_args.kwargs["contents"] == question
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
    assert "inconsistent fields: semantic" in provider.call_args.kwargs["config"].system_instruction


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


def _native_plan(language, *steps):
    return {
        "version": "1", "language": language,
        "intent": {"kind": "analyze", "steps": steps},
    }


@pytest.mark.parametrize("language", ["tr", "en"])
def test_native_plan_uses_shared_order_measures_and_legacy_response(seeded_client, provider, language):
    provider.return_value.text = json.dumps(_native_plan(language, {
        "measures": ["revenue", "units_sold", "order_count", "average_order_value"],
        "period": {"year": 2025},
    }))
    question = "2025 ciro, adet, sipariş ve ortalama tutar" if language == "tr" else "2025 sales and orders"
    response = seeded_client.post("/ai/ask", json={"question": question, "language": language})
    assert response.status_code == 200, response.text
    result = response.json()["analysis"]
    assert result["plan"]["operation"] == "semantic"
    assert result["rows"] == [{
        "revenue": "2350.00", "units_sold": "53", "order_count": "12",
        "average_order_value": "195.83",
    }]
    provider.assert_called_once()


def test_pandas_and_native_sql_share_order_grain_and_amounts(authenticated_client, provider):
    selected_rows = "\n".join(row for row in CSV.splitlines() if "2024" not in row)
    uploaded = authenticated_client.post(
        "/upload", files={"file": ("sales.csv", selected_rows.encode(), "text/csv")},
    )
    assert uploaded.status_code == 200
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue", "units_sold", "order_count", "average_order_value"],
    }))
    response = authenticated_client.post("/ai/ask", json={"question": "Sales and orders"})
    assert response.status_code == 200, response.text
    dashboard = uploaded.json()["analytics"]
    row, = response.json()["analysis"]["rows"]
    assert dashboard["total_revenue"] == float(row["revenue"]) == 2350.00
    assert dashboard["units_sold"] == int(row["units_sold"]) == 53
    assert dashboard["total_orders"] == int(row["order_count"]) == 12
    assert dashboard["average_order_value"] == float(row["average_order_value"]) == 195.83


def test_native_combined_and_group_shares_use_untruncated_denominator(seeded_client, provider):
    ranking = {
        "measures": ["revenue_share"], "dimensions": ["category"], "period": {"year": 2025},
        "order_by": [{"key": "revenue_share", "direction": "desc"}], "limit": 2,
    }
    provider.return_value.text = json.dumps(_native_plan(
        "en",
        {**ranking, "reference": {"selection": "combined_ranking"}},
        {**ranking, "reference": {"selection": "each_group"}},
    ))
    response = seeded_client.post("/ai/ask", json={"question": "Top two revenue shares in 2025"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["analysis"]["rows"] == [{
        "percentage_share": "93.62", "revenue": "2200.00", "total_revenue": "2350.00",
    }]
    assert payload["additional_analyses"][0]["rows"] == [
        {"category": "Electronics", "revenue_share": "76.60"},
        {"category": "Apparel", "revenue_share": "17.02"},
    ]


def test_native_percent_comparison_keeps_baseline_and_localizes_requested_change(seeded_client, provider):
    provider.return_value.text = json.dumps(_native_plan("tr", {
        "measures": ["revenue"],
        "comparison": {"periods": [{"month": 1}, {"month": 2}], "change": "percent"},
    }))
    response = seeded_client.post(
        "/ai/ask", json={"question": "Ocaktan şubata ciro yüzde kaç değişti?", "language": "tr"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["analysis"]["changes"]["revenue"]["percentage_change"] == "-47.83"
    assert "47,83" in payload["answer"]
    assert "110,00" not in payload["answer"]


@pytest.mark.parametrize("intent", [
    {"kind": "clarify", "reason": "ranking_metric_required"},
    {"kind": "unsupported", "reason": "other"},
])
def test_native_non_analysis_intent_does_not_access_database(authenticated_client, provider, monkeypatch, intent):
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    provider.return_value.text = json.dumps({"version": "1", "language": "en", "intent": intent})
    response = authenticated_client.post("/ai/ask", json={"question": "Analyze sales"})
    assert response.status_code == 200
    assert response.json()["analysis"]["plan"]["operation"] == intent["kind"]
    engine.assert_not_called()


def test_native_plan_gets_one_repair_for_dropped_explicit_date(seeded_client, provider):
    initial = _native_plan("en", {"measures": ["revenue"]})
    repaired = _native_plan("en", {"measures": ["revenue"], "period": {"year": 2025}})
    provider.side_effect = [SimpleNamespace(text=json.dumps(plan)) for plan in (initial, repaired)]
    response = seeded_client.post("/ai/ask", json={"question": "What was revenue in 2025?"})
    assert response.status_code == 200
    assert response.json()["analysis"]["rows"] == [{"revenue": "2350.00"}]
    assert provider.call_count == 2


def test_native_plan_with_unknown_fields_is_rejected_before_database(authenticated_client, provider, monkeypatch):
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "sql": "SELECT 1",
    }))
    response = authenticated_client.post("/ai/ask", json={"question": "What was revenue?"})
    assert response.status_code == 502
    provider.assert_called_once()
    engine.assert_not_called()


def _turn(client, session, question, language, token=None):
    conversation = {"session_id": session}
    if token is not None:
        conversation["token"] = token
    return client.post("/ai/ask", json={
        "question": question, "language": language, "conversation": conversation,
    })


@pytest.mark.parametrize(("language", "questions"), [
    ("en", [
        "Rank the top two categories by units in Marmara in January 2025",
        "And in March, by revenue instead?",
        "What about the Aegean in May?",
        "What was total 2025 revenue?",
    ]),
    ("tr", [
        "Ocak 2025'te Marmara'daki ilk iki kategoriyi adede göre sırala",
        "Peki martta, ciroya göre?",
        "Peki mayısta Ege'de?",
        "2025 toplam cirosu neydi?",
    ]),
])
def test_sales_follow_up_inherits_only_referenced_fields(seeded_client, provider, language, questions):
    session = str(uuid4())
    initial = _native_plan(language, {
        "measures": ["units_sold"], "dimensions": ["category"],
        "label_filters": {"region": ["Marmara"]}, "period": {"year": 2025, "month": 1},
        "order_by": [{"key": "units_sold", "direction": "desc"}], "limit": 2,
    })
    provider.return_value.text = json.dumps(initial)
    first = _turn(seeded_client, session, questions[0], language)
    assert first.status_code == 200, first.text
    assert first.json()["analysis"]["rows"] == [{"category": "Electronics", "units_sold": "2"}]

    provider.return_value.text = json.dumps({
        **_native_plan(language, {
            "measures": ["revenue"], "period": {"month": 3},
            "order_by": [{"key": "revenue", "direction": "desc"}],
        }),
        "follow_up": {"source": 1, "inherit": [
            "measures", "dimensions", "label_filters", "order_by", "limit",
        ]},
    })
    second = _turn(seeded_client, session, questions[1], language, first.json()["conversation_token"])
    assert second.status_code == 200, second.text
    assert second.json()["analysis"]["rows"] == [{"category": "Apparel", "revenue": "60.00"}]
    effective = second.json()["analysis"]["plan"]
    assert effective["year"] == 2025 and effective["month"] == 3
    assert effective["regions"] == ["Marmara"]
    assert effective["semantic"]["limit"] == 2
    assert effective["semantic"]["order_by"]["measure"] == "revenue"
    supplied = json.loads(provider.call_args.kwargs["contents"])
    assert supplied["question"] == questions[1]
    assert questions[0] not in provider.call_args.kwargs["contents"]
    assert supplied["sales_scope"]["references"] == [[{"category": "Electronics"}]]

    provider.return_value.text = json.dumps({
        **_native_plan(language, {"label_filters": {"region": ["Ege"]}, "period": {"month": 5}}),
        "follow_up": {"source": 1, "inherit": [
            "measures", "dimensions", "label_filters", "period", "order_by", "limit",
        ]},
    })
    third = _turn(seeded_client, session, questions[2], language, second.json()["conversation_token"])
    assert third.status_code == 200, third.text
    assert third.json()["analysis"]["rows"] == [{"category": "Home & Kitchen", "revenue": "100.00"}]
    assert third.json()["analysis"]["plan"]["semantic"]["order_by"] == {
        "measure": "revenue", "direction": "desc",
    }

    provider.return_value.text = json.dumps(_native_plan(language, {
        "measures": ["revenue"], "period": {"year": 2025},
    }))
    fourth = _turn(seeded_client, session, questions[3], language, third.json()["conversation_token"])
    assert fourth.status_code == 200
    assert fourth.json()["analysis"]["rows"] == [{"revenue": "2350.00"}]


def test_follow_up_replaces_one_filter_and_keeps_metric_and_other_filters(seeded_client, provider):
    session = str(uuid4())
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "period": {"year": 2025},
        "label_filters": {"region": ["Marmara"], "category": ["Electronics"]},
    }))
    first = _turn(seeded_client, session, "2025 electronics revenue in Marmara", "en").json()
    provider.return_value.text = json.dumps({
        **_native_plan("en", {"label_filters": {"category": ["Ev ve Mutfak"], "region": []}}),
        "follow_up": {"source": 1, "inherit": ["measures", "label_filters", "period"]},
    })
    second = _turn(
        seeded_client, session, "And for Home & Kitchen across all regions?", "en",
        first["conversation_token"],
    )
    assert second.status_code == 200, second.text
    assert second.json()["analysis"]["rows"] == [{"revenue": "150.00"}]
    assert second.json()["analysis"]["plan"]["categories"] == ["Home & Kitchen"]
    assert second.json()["analysis"]["plan"]["regions"] is None


@pytest.mark.parametrize(("language", "question", "labels"), [
    ("en", "What sold best by category?", ["Revenue", "Units sold"]),
    ("tr", "En iyi kategori hangisi?", ["Ciro", "Satış adedi"]),
])
def test_numbered_clarification_resumes_validated_analysis(
    seeded_client, provider, monkeypatch, language, question, labels,
):
    session = str(uuid4())
    build_query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setattr(ai_analyst, "_sales_query", build_query)
    provider.return_value.text = json.dumps({
        "version": "1", "language": language,
        "intent": {"kind": "clarify", "reason": "ranking_metric_required"},
        "options": [{
            "label": label, "step": {
                "measures": [measure], "dimensions": ["category"], "limit": 1,
                "order_by": [{"key": measure, "direction": "desc"}],
            },
        } for label, measure in zip(labels, ["revenue", "units_sold"], strict=True)],
    })
    response = _turn(seeded_client, session, question, language)
    assert response.status_code == 200, response.text
    pending = response.json()
    assert pending["analysis"]["outcome"] == "ambiguous"
    assert pending["clarification"]["options"] == labels
    assert f"2. {labels[1]}" in pending["answer"]
    build_query.assert_not_called()
    provider.assert_called_once()

    invalid = _turn(seeded_client, session, "4", language, pending["conversation_token"])
    assert invalid.json()["clarification"]["options"] == labels
    build_query.assert_not_called()
    resolved = _turn(seeded_client, session, "2", language, invalid.json()["conversation_token"])
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["analysis"]["rows"] == [{"category": "Apparel", "units_sold": "20"}]
    assert "clarification" not in resolved.json()
    provider.assert_called_once()
    build_query.assert_called_once()


def test_entity_resolution_asks_once_and_accepts_the_named_candidate(seeded_client, provider, monkeypatch):
    extra = (
        CSV.splitlines()[0] + "\n"
        "N,2025-01-10,Mug Blue,Home & Kitchen,1,50,Aegean\n"
        "O,2025-01-11,Mug Green,Home & Kitchen,2,50,Aegean\n"
    )
    uploaded = seeded_client.post("/upload", files={"file": ("more.csv", extra.encode(), "text/csv")})
    assert uploaded.status_code == 200
    session = str(uuid4())
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "label_filters": {"product": ["Mug G"]},
    }))
    unique = _turn(seeded_client, session, "Revenue for Mug G?", "en")
    assert unique.status_code == 200, unique.text
    assert unique.json()["analysis"]["rows"] == [{"revenue": "100.00"}]
    assert unique.json()["analysis"]["plan"]["products"] == ["Mug Green"]

    build_query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setattr(ai_analyst, "_sales_query", build_query)
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "label_filters": {"product": ["Mu"]},
    }))
    ambiguous = _turn(seeded_client, session, "Revenue for Mu?", "en", unique.json()["conversation_token"])
    assert ambiguous.status_code == 200, ambiguous.text
    assert ambiguous.json()["clarification"]["options"] == ["Mug", "Mug Blue", "Mug Green"]
    build_query.assert_not_called()
    resolved = _turn(seeded_client, session, "Mug Blue", "en", ambiguous.json()["conversation_token"])
    assert resolved.json()["analysis"]["rows"] == [{"revenue": "50.00"}]
    build_query.assert_called_once()
    assert provider.call_count == 2


def test_pending_choice_cannot_be_used_after_a_new_question(seeded_client, provider):
    session = str(uuid4())
    provider.return_value.text = json.dumps({
        "version": "1", "language": "en",
        "intent": {"kind": "clarify", "reason": "period_required"},
        "options": [
            {"label": str(year), "step": {"measures": ["revenue"], "period": {"year": year}}}
            for year in (2024, 2025)
        ],
    })
    pending = _turn(seeded_client, session, "Which year's revenue?", "en").json()
    provider.return_value.text = json.dumps(_native_plan("en", {"measures": ["units_sold"]}))
    independent = _turn(seeded_client, session, "Total units?", "en", pending["conversation_token"])
    assert independent.json()["analysis"]["rows"] == [{"units_sold": "54"}]
    provider.return_value.text = '{"version":"1","language":"en","choice":1}'
    rejected = _turn(seeded_client, session, "1", "en", independent.json()["conversation_token"])
    assert rejected.status_code == 502
    assert "pending" not in json.loads(provider.call_args.kwargs["contents"])["sales_scope"]


def test_token_cannot_be_reused_in_another_session_or_modified(seeded_client, provider):
    session = str(uuid4())
    provider.return_value.text = json.dumps(_native_plan("en", {"measures": ["order_count"]}))
    first = _turn(seeded_client, session, "How many orders?", "en").json()
    token = first["conversation_token"]
    assert _turn(seeded_client, str(uuid4()), "And in 2025?", "en", token).status_code == 422
    assert _turn(seeded_client, session, "And in 2025?", "en", token + "x").status_code == 422
    provider.assert_called_once()


def test_natural_clarification_reply_reuses_the_selected_pending_scope(seeded_client, provider):
    session = str(uuid4())
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "period": {"year": 2025},
        "label_filters": {"region": ["Marmara"]},
    }))
    first = _turn(seeded_client, session, "2025 revenue for Marmara", "en").json()
    provider.return_value.text = json.dumps({
        "version": "1", "language": "en",
        "intent": {"kind": "clarify", "reason": "period_required"},
        "follow_up": {"source": 1, "inherit": ["measures", "label_filters", "period"]},
        "options": [
            {"label": label, "step": {"measures": ["revenue"], "period": {"month": month}}}
            for label, month in [("March", 3), ("April", 4)]
        ],
    })
    pending = _turn(
        seeded_client, session, "How about March or April?", "en", first["conversation_token"],
    )
    assert pending.status_code == 200, pending.text
    assert pending.json()["clarification"]["options"] == ["March", "April"]
    provider.return_value.text = '{"version":"1","language":"en","choice":2}'
    chosen = _turn(
        seeded_client, session, "The second month, please.", "en", pending.json()["conversation_token"],
    )
    assert chosen.status_code == 200, chosen.text
    assert chosen.json()["analysis"]["rows"] == [{"revenue": "80.00"}]
    assert chosen.json()["analysis"]["plan"]["regions"] == ["Marmara"]
    assert chosen.json()["analysis"]["plan"]["year"] == 2025


def test_expired_sales_token_does_not_reintroduce_scope(seeded_client, provider, monkeypatch):
    monkeypatch.setattr("backend.sales_conversation.time", lambda: 100)
    session = str(uuid4())
    provider.return_value.text = json.dumps(_native_plan("en", {
        "measures": ["revenue"], "period": {"year": 2025},
    }))
    first = _turn(seeded_client, session, "Revenue in 2025?", "en").json()
    monkeypatch.setattr("backend.sales_conversation.time", lambda: 4000)
    provider.return_value.text = json.dumps(_native_plan("en", {"measures": ["units_sold"]}))
    after = _turn(seeded_client, session, "Total units?", "en", first["conversation_token"])
    assert after.status_code == 200
    assert after.json()["analysis"]["rows"] == [{"units_sold": "54"}]
    assert json.loads(provider.call_args.kwargs["contents"])["sales_scope"]["prior"] == []


@pytest.mark.parametrize(("language", "denominator", "coverage"), [
    ("en", "₺2,350.00 in total revenue", "Stored sales span 2024-11-02 through 2025-10-02."),
    ("tr", "2.350,00 ₺ toplam ciro", "Kayıtlı satışlar 2024-11-02 ile 2025-10-02 arasındadır."),
])
def test_answer_uses_the_verified_denominator_and_date_coverage(
    seeded_client, provider, language, denominator, coverage,
):
    provider.return_value.text = json.dumps(_native_plan(language, {
        "measures": ["revenue_share", "units_share"], "dimensions": ["category"],
        "period": {"year": 2025}, "order_by": [{"key": "revenue_share", "direction": "desc"}],
        "limit": 1, "reference": {"selection": "each_group"},
    }))
    response = seeded_client.post("/ai/ask", json={"question": "2025 share", "language": language})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["analysis"]["rows"] == [
        {"category": "Electronics", "revenue_share": "76.60", "units_share": "33.96"},
    ]
    assert result["analysis"]["evidence"] == {
        "dataset_start": "2024-11-02", "dataset_end": "2025-10-02",
        "outside_date_coverage": True, "denominators": {"revenue": "2350.00", "units_sold": "53"},
    }
    assert denominator in result["answer"]
    assert coverage in result["answer"]
    provider.assert_called_once()


@pytest.mark.parametrize("language", ["en", "tr"])
def test_missing_cohort_reports_its_period_and_filters_without_a_percentage(seeded_client, provider, language):
    provider.return_value.text = json.dumps(_native_plan(language, {
        "measures": ["revenue"], "label_filters": {"region": ["Marmara"]},
        "numeric_filters": [{"field": "unit_price", "operator": "gte", "value": "50"}],
        "comparison": {"periods": [{"year": 2025, "month": 1}, {"year": 2026, "month": 1}], "change": "percent"},
    }))
    response = seeded_client.post("/ai/ask", json={"question": "2025 and 2026", "language": language})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["analysis"]["outcome"] == "missing_data"
    assert payload["analysis"]["changes"]["revenue"]["percentage_change"] is None
    assert "2026" in payload["answer"] and "Marmara" in payload["answer"]
    assert "≥ 50 TRY" in payload["answer"]
    assert "%" not in payload["answer"]


@pytest.mark.parametrize(("step", "code", "stage", "field", "calls"), [
    ({"measures": ["revenue"], "private_field_name": "secret"}, "invalid_plan_format", "format", "steps.0", 1),
    ({"measures": ["revenue", "revenue"]}, "plan_rule_conflict", "business_rule", "steps.0.measures", 2),
    ({"measures": ["revenue"]}, "plan_context_conflict", "context", "steps.period", 2),
    ({
        "measures": ["revenue"], "dimensions": ["region"],
        "order_by": [{"key": "revenue", "direction": "desc"}], "limit": 21,
    }, "plan_budget_exceeded", "budget", "steps.0.limit", 1),
])
def test_plan_validation_reports_safe_stage_path_and_repair_count(
    authenticated_client, provider, monkeypatch, step, code, stage, field, calls,
):
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    provider.return_value.text = json.dumps(_native_plan("en", step))
    response = authenticated_client.post("/ai/ask", json={"question": "Revenue in 2025?"})
    assert response.status_code == 502
    assert response.headers["X-Analysis-Code"] == code
    assert response.headers["X-Analysis-Stage"] == stage
    assert response.headers["X-Analysis-Path"].endswith(field)
    assert "private_field_name" not in str(response.headers)
    assert provider.call_count == calls
    engine.assert_not_called()


@pytest.mark.parametrize(("exception", "status", "code"), [
    (ReadTimeout("provider-secret"), 504, "provider_timeout"),
    (ConnectTimeout("provider-secret"), 504, "provider_connect_timeout"),
    (APIError(504, {"error": {"message": "provider-secret"}}), 504, "provider_upstream_timeout"),
    (APIError(400, {"error": {"message": "Too many states provider-secret"}}), 502, "provider_schema_limit"),
    (APIError(400, {"error": {"message": "provider-secret"}}), 502, "provider_invalid_request"),
    (APIError(403, {"error": {"message": "provider-secret"}}), 502, "provider_access_denied"),
    (APIError(429, {"error": {"message": "provider-secret"}}), 503, "provider_quota"),
])
def test_provider_failures_have_distinct_codes_and_no_retry(authenticated_client, provider, exception, status, code):
    provider.side_effect = exception
    response = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert response.status_code == status
    assert response.headers["X-Analysis-Code"] == code
    assert "provider-secret" not in response.text
    provider.assert_called_once()


@pytest.mark.parametrize(("failure", "code", "exception"), [
    (APIError(503, {"error": {"message": "provider-secret"}}), "provider_unavailable", "APIError"),
    (ConnectError("provider-secret"), "provider_connect_error", "ConnectError"),
])
def test_retry_recovers_once_and_preserves_safe_diagnostics(seeded_client, provider, caplog, failure, code, exception):
    provider.side_effect = [failure, SimpleNamespace(
        text=json.dumps(_native_plan("en", {"measures": ["revenue"]})),
        usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10, thoughts_token_count=2),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )]
    with caplog.at_level(logging.INFO, logger=analysis_runtime.logger.name):
        reply = seeded_client.post("/ai/ask", json={"question": "Revenue? private-question-marker"})
    assert reply.status_code == 200
    assert reply.json()["analysis"]["rows"] == [{"revenue": "2360.00"}]
    assert "retry;dur=" in reply.headers["Server-Timing"]
    request_id = reply.headers["X-Analysis-Request-ID"]
    assert caplog.text.count(f"request_id={request_id}") == 3
    assert f"code={code}" in caplog.text and f"exception={exception}" in caplog.text
    if isinstance(failure, APIError):
        assert "upstream_status=503" in caplog.text
    assert "finish=STOP" in caplog.text and "input_tokens=20 output_tokens=10 thought_tokens=2" in caplog.text
    assert "provider-secret" not in caplog.text and "private-question-marker" not in caplog.text
    assert provider.call_count == 2
    assert all(call.kwargs["config"].http_options.retry_options.attempts == 1 for call in provider.call_args_list)


def test_short_retry_separates_client_budget_from_provider_deadline(seeded_client, provider, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("backend.analysis_runtime.monotonic", lambda: clock[0])
    monkeypatch.setattr("backend.ai_analyst.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def unavailable_then_ok(**kwargs):
        if provider.call_count == 1:
            clock[0] += 8
            raise APIError(503, {"error": {"message": "transient"}})
        options = kwargs["config"].http_options
        assert options.timeout < 7_000
        assert options.headers["X-Server-Timeout"] == "10"
        return SimpleNamespace(text=json.dumps(_native_plan("en", {"measures": ["revenue"]})))

    provider.side_effect = unavailable_then_ok
    response = seeded_client.post("/ai/ask", json={"question": "Revenue?"})
    assert response.status_code == 200
    assert provider.call_count == 2


def test_version_two_invalid_enum_can_be_repaired_without_echoing_payload(seeded_client, provider):
    valid = {"version": "2", "language": "en", "action": "analyze", "queries": [{"measures": ["revenue"]}]}
    invalid = {**valid, "queries": [{"measures": ["private-invalid-measure"]}]}
    provider.side_effect = [SimpleNamespace(text=json.dumps(plan)) for plan in (invalid, valid)]
    response = seeded_client.post("/ai/ask", json={"question": "Revenue?"})
    assert response.status_code == 200
    assert response.json()["analysis"]["rows"] == [{"revenue": "2360.00"}]
    assert provider.call_count == 2
    repair = provider.call_args.kwargs["config"].system_instruction
    assert "queries.0.measures.0" in repair
    assert "private-invalid-measure" not in repair

@pytest.mark.parametrize("retry_first", [True, False])
def test_retry_and_repair_share_one_extra_call(authenticated_client, provider, retry_first):
    unavailable = APIError(503, {"error": {"message": "private"}})
    invalid = SimpleNamespace(text=json.dumps(_native_plan("en", {"measures": ["revenue", "revenue"]})))
    provider.side_effect = [unavailable, invalid] if retry_first else [invalid, unavailable]
    result = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert result.status_code == 502
    assert result.headers["X-Analysis-Code"] == ("plan_rule_conflict" if retry_first else "provider_unavailable")
    assert provider.call_count == 2


def test_provider_retry_skips_backoff_when_work_budget_is_insufficient(authenticated_client, provider, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("backend.analysis_runtime.monotonic", lambda: clock[0])
    delay = Mock()
    monkeypatch.setattr("backend.ai_analyst.sleep", delay)

    def late_error(**_):
        clock[0] += analysis_runtime.PROVIDER_SECONDS - 2
        raise APIError(503, {"error": {"message": "late"}})

    provider.side_effect = late_error
    result = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert result.status_code == 502
    assert result.headers["X-Analysis-Code"] == "provider_unavailable"
    provider.assert_called_once()
    delay.assert_not_called()


@pytest.mark.parametrize(("text", "finish", "code"), [
    ("", None, "provider_empty_response"),
    ('{"intent":', "MAX_TOKENS", "provider_truncated_response"),
    ('{"intent":', "STOP", "provider_invalid_json"),
    ("", "SAFETY", "provider_blocked_response"),
])
def test_provider_response_failures_are_distinguished_before_sql(
    authenticated_client, provider, monkeypatch, text, finish, code,
):
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    provider.return_value = SimpleNamespace(
        text=text, candidates=[SimpleNamespace(finish_reason=finish)] if finish else [],
    )
    reply = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert reply.status_code == 502
    assert reply.headers["X-Analysis-Code"] == code
    provider.assert_called_once()
    engine.assert_not_called()


@pytest.mark.parametrize(("cancelled", "status", "code"), [
    (True, 504, "database_timeout"), (False, 503, "database_unavailable"),
])
def test_database_failures_have_distinct_codes(authenticated_client, provider, monkeypatch, cancelled, status, code):
    error = SQLAlchemyError("database-secret")
    if cancelled:
        class CancelledQuery(RuntimeError):
            sqlstate = "57014"

        error = DBAPIError(None, None, CancelledQuery("database-secret"))
    monkeypatch.setattr(database, "get_engine", Mock(side_effect=error))
    provider.return_value.text = json.dumps(_native_plan("en", {"measures": ["revenue"]}))
    response = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert response.status_code == status
    assert response.headers["X-Analysis-Code"] == code
    assert response.headers["X-Analysis-Stage"] == "db"
    assert "database-secret" not in response.text
    provider.assert_called_once()


def test_request_timings_separate_phases_and_omit_input(seeded_client, provider, monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr("backend.analysis_runtime.monotonic", lambda: clock[0])
    coverage = ai_analyst.read_date_coverage

    def capture_coverage(connection):
        clock[0] += 0.5
        return coverage(connection)

    monkeypatch.setattr("backend.ai_analyst.read_date_coverage", capture_coverage)
    outputs = iter([
        _native_plan("en", {"measures": ["revenue", "revenue"]}),
        _native_plan("en", {"measures": ["revenue"]}),
    ])

    def generate(**_):
        clock[0] += 3
        return SimpleNamespace(text=json.dumps(next(outputs)))

    provider.side_effect = generate
    with caplog.at_level(logging.INFO, logger=analysis_runtime.logger.name):
        response = seeded_client.post("/ai/ask", json={"question": "Revenue? private-question-marker"})
    assert response.status_code == 200, response.text
    assert response.headers["Server-Timing"] == (
        "gemini;dur=3000.0, repair;dur=3000.0, db;dur=500.0, total;dur=6500.0"
    )
    assert "repair_ms=3000.0" in caplog.text
    assert "private-question-marker" not in caplog.text and "mock-only" not in caplog.text


def test_repair_is_skipped_when_it_would_consume_the_database_reserve(
    authenticated_client, provider, monkeypatch,
):
    clock = [100.0]
    monkeypatch.setattr("backend.analysis_runtime.monotonic", lambda: clock[0])

    def generate(**_):
        clock[0] += analysis_runtime.PROVIDER_SECONDS - 0.5
        return SimpleNamespace(text=json.dumps(_native_plan("en", {"measures": ["revenue", "revenue"]})))

    provider.side_effect = generate
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    response = authenticated_client.post("/ai/ask", json={"question": "Revenue?"})
    assert response.status_code == 504
    assert response.headers["X-Analysis-Code"] == "repair_budget_exhausted"
    assert "repair;dur=0.0" in response.headers["Server-Timing"]
    provider.assert_called_once()
    engine.assert_not_called()


def test_production_requires_a_separate_key_and_rotation_invalidates_tokens(seeded_client, provider, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("SALES_STATE_SIGNING_KEY", raising=False)
    session = str(uuid4())
    missing = _turn(seeded_client, session, "Revenue?", "en")
    assert missing.status_code == 503
    assert missing.headers["X-Analysis-Code"] == "sales_state_configuration"
    provider.assert_not_called()

    monkeypatch.setenv("SALES_STATE_SIGNING_KEY", token_urlsafe(32))
    provider.return_value.text = json.dumps(_native_plan("en", {"measures": ["revenue"]}))
    good = _turn(seeded_client, session, "Revenue?", "en")
    assert good.status_code == 200, good.text
    monkeypatch.setenv("SALES_STATE_SIGNING_KEY", token_urlsafe(32))
    rotated = _turn(seeded_client, session, "And last month?", "en", good.json()["conversation_token"])
    assert rotated.status_code == 422
    assert rotated.headers["X-Analysis-Code"] == "sales_state_invalid"
    provider.assert_called_once()


def test_expired_clarification_does_not_call_provider_or_database(authenticated_client, provider, monkeypatch):
    monkeypatch.setattr("backend.sales_conversation.time", lambda: 100)
    session = str(uuid4())
    provider.return_value.text = json.dumps({
        "version": "1", "language": "tr",
        "intent": {"kind": "clarify", "reason": "metric_required"},
        "options": [
            {"label": "Ciro", "step": {"measures": ["revenue"]}},
            {"label": "Adet", "step": {"measures": ["units_sold"]}},
        ],
    })
    pending = _turn(authenticated_client, session, "Toplam satış performansı?", "tr")
    assert pending.status_code == 200, pending.text
    engine = Mock()
    monkeypatch.setattr(database, "get_engine", engine)
    monkeypatch.setattr("backend.sales_conversation.time", lambda: 4000)
    expired = _turn(authenticated_client, session, "2", "tr", pending.json()["conversation_token"])
    assert expired.status_code == 422
    assert expired.headers["X-Analysis-Code"] == "sales_state_expired"
    assert "süresi doldu" in expired.json()["detail"]
    provider.assert_called_once()
    engine.assert_not_called()


def test_malformed_request_reports_a_safe_path_without_echoing_state(authenticated_client, provider):
    response = authenticated_client.post("/ai/ask", json={
        "question": "Revenue?", "conversation": {"session_id": str(uuid4()), "token": ["private-state-marker"]},
    })
    assert response.status_code == 422
    assert response.headers["X-Analysis-Code"] == "invalid_request"
    assert response.headers["X-Analysis-Path"] == "conversation.token"
    assert "private-state-marker" not in response.text
    assert "total;dur=" in response.headers["Server-Timing"]
    provider.assert_not_called()


def test_ranking_clarification_requires_a_draft_and_resumes_with_catalog_choices(
    seeded_client, provider, monkeypatch,
):
    session = str(uuid4())
    intent = {"kind": "clarify", "reason": "product_ranking_metric_required"}
    bare = {"version": "1", "language": "en", "intent": {**intent, "steps": []}}
    scoped = {**bare, "intent": {**intent, "steps": [], "ranking": {
        "dimensions": ["product"], "period": {"year": 2025}, "direction": "desc", "limit": 1,
    }}}
    provider.side_effect = [SimpleNamespace(text=json.dumps(plan)) for plan in (bare, scoped)]
    build_query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setattr(ai_analyst, "_sales_query", build_query)
    pending = _turn(seeded_client, session, "Which product performed best in 2025?", "en")
    assert pending.status_code == 200, pending.text
    reply = pending.json()
    assert reply["clarification"]["options"] == ["Revenue", "Units Sold"]
    assert provider.call_count == 2
    build_query.assert_not_called()
    resolved = _turn(seeded_client, session, "2", "en", reply["conversation_token"])
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["analysis"]["rows"] == [{"product_name": "Shirt", "units_sold": "20"}]
    assert resolved.json()["analysis"]["plan"]["year"] == 2025
    assert provider.call_count == 2
    build_query.assert_called_once()


def test_intent_compiler_keeps_scope_only_for_explicit_follow_up(seeded_client, provider):
    session = str(uuid4())
    common = {"version": "2", "language": "tr", "action": "analyze"}
    provider.return_value.text = json.dumps({**common, "queries": [{
        "measures": ["revenue"], "filters": {"region": ["Marmara"]},
        "period": {"year": 2025, "month": 1},
    }]})
    first = _turn(seeded_client, session, "Ocakta Marmara cirosu nedir (2025)?", "tr")
    assert first.status_code == 200
    provider.return_value.text = json.dumps({
        **common, "source": 1, "queries": [{"period": {"month": 2}, "measures": ["units_sold"]}],
    })
    second = _turn(seeded_client, session, "Şubatta kaç adet peki?", "tr", first.json()["conversation_token"])
    assert second.status_code == 200, second.text
    assert second.json()["analysis"]["rows"] == [{"units_sold": "1"}]
    assert second.json()["analysis"]["plan"]["year"] == 2025
    provider.return_value.text = json.dumps({
        **common, "source": 1, "queries": [{"filters": {"region": []}, "period": {"year": None}}],
    })
    third = _turn(seeded_client, session, "Tüm yılların şubat ayları ve tüm bölgeler?", "tr",
                  second.json()["conversation_token"])
    assert third.status_code == 200, third.text
    assert third.json()["analysis"]["rows"] == [{"units_sold": "3"}]
    assert third.json()["analysis"]["plan"]["year"] is None
    assert third.json()["analysis"]["plan"]["regions"] is None
    provider.return_value.text = json.dumps({**common, "queries": [{"measures": ["units_sold"]}]})
    new = _turn(seeded_client, session, "Toplam kaç adet satıldı?", "tr", third.json()["conversation_token"])
    assert new.json()["analysis"]["rows"] == [{"units_sold": "54"}]


@pytest.mark.parametrize("label", ["Marmara", "Marmra"])
def test_dropped_catalog_filter_is_verified_before_aggregation(seeded_client, provider, label):
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze", "queries": [{"measures": ["revenue"]}],
    })
    response = _turn(seeded_client, str(uuid4()), f"Revenue in {label}?", "en")
    assert response.status_code == 200, response.text
    result = response.json()["analysis"]
    assert result["plan"]["regions"] == ["Marmara"]
    assert result["rows"] == [{"revenue": "2200.00"}]
    provider.assert_called_once()


def test_conflicting_or_ambiguous_catalog_filter_never_runs_the_aggregate(seeded_client, provider, monkeypatch):
    catalog = sales_conversation.known_labels
    monkeypatch.setitem(vars(sales_conversation), "known_labels", lambda dimension: (
        (*catalog(dimension), "Marmira") if dimension == "region" else catalog(dimension)
    ))
    build_query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setitem(vars(ai_analyst), "_sales_query", build_query)
    common = {"version": "2", "language": "en", "action": "analyze"}
    provider.return_value.text = json.dumps({**common, "queries": [{
        "measures": ["revenue"], "filters": {"region": ["Aegean"]},
    }]})
    session = str(uuid4())
    conflict = _turn(seeded_client, session, "Revenue in Marmara?", "en").json()
    assert conflict["analysis"]["outcome"] == "ambiguous"
    assert conflict["analysis"]["rows"] == []
    provider.return_value.text = json.dumps({**common, "queries": [{"measures": ["revenue"]}]})
    ambiguous = _turn(seeded_client, session, "Revenue in Marmra?", "en").json()
    assert ambiguous["analysis"]["rows"] == []
    assert ambiguous["clarification"]["options"] == ["Marmara", "Marmira"]
    build_query.assert_not_called()
    selected = _turn(seeded_client, session, "1", "en", ambiguous["conversation_token"]).json()["analysis"]
    assert selected["plan"]["regions"] == ["Marmara"]
    assert selected["rows"] == [{"revenue": "2200.00"}]
    assert provider.call_count == 2


@pytest.mark.parametrize(("source", "provider_edits"), [
    ({}, {"filters": {}, "period": {"month": 2}}),
    ({"source": 1}, {"filters": {"region": []}, "period": {"year": None, "month": 2}}),
    ({"source": 1}, {"filters": {"region": ["Aegean"]}, "period": {"year": 2025, "month": 2}}),
])
def test_current_month_and_region_override_dropped_follow_up_fields(seeded_client, provider, source, provider_edits):
    session = str(uuid4())
    common = {"version": "2", "language": "tr", "action": "analyze"}
    initial_queries = (
        [{"measures": ["revenue"], "share": "each_group", "period": {"year": 2025, "month": 1}}]
        if source else [{"measures": ["revenue"], "filters": {}}, {}, {"period": {"year": 2025, "month": 1}}]
    )
    cases = [
        ("2025 Ocak ayında Marmara bölgesinin cirosu ne kadar?", {"queries": initial_queries}, {},
         (1, ["Marmara"], "200.00")),
        ("Peki şubatta?", source, provider_edits, (2, ["Marmara"], "100.00")),
        ("Aynı ay Ege bölgesinde durum nasıl?", {"action": "clarify", "reason": "period_required"},
         {"period": {"month": 1}}, (2, ["Aegean"], "20.00")),
        ("2025 toplam ciro ne kadar?", {"source": 1}, {"measures": ["revenue"], "period": {"year": 2025}},
         (None, None, "2350.00")),
    ]
    token = None
    for question, context, query, (month, regions, revenue) in cases:
        provider.return_value.text = json.dumps({**common, "queries": [query], **context})
        response = _turn(seeded_client, session, question, "tr", token)
        assert response.status_code == 200, response.text
        reply = response.json()
        result = reply["analysis"]
        assert (result["plan"]["year"], result["plan"].get("month"), result["plan"]["regions"]) == (2025, month, regions)
        assert result["rows"] == [{"revenue": revenue}]
        token = reply["conversation_token"]


def test_average_revenue_per_order_region_ranking_and_invalid_partial_step(seeded_client, provider, monkeypatch):
    common = {"version": "2", "language": "en", "action": "analyze"}
    ranking = {"dimensions": ["region"], "ranking": {"by": "average_revenue_per_order", "limit": 2}}
    provider.return_value.text = json.dumps({**common, "queries": [ranking]})
    session = str(uuid4())
    top = _turn(seeded_client, session, "Rank regions by average revenue per order.", "en").json()["analysis"]
    assert top["plan"]["semantic"]["order_by"] == {"measure": "average_order_value", "direction": "desc"}
    assert top["rows"] == [
        {"region": "Marmara", "average_order_value": "244.44"},
        {"region": "Aegean", "average_order_value": "40.00"},
    ]
    build_query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setitem(vars(ai_analyst), "_sales_query", build_query)
    provider.return_value.text = json.dumps({**common, "queries": [
        {**ranking, "measures": ["revenue"]}, {"measures": ["order_count"], "filters": {"region": ["Aegean"]}},
    ]})
    reply = _turn(seeded_client, session, "Rank regions by average revenue per order; order count in Aegean?", "en").json()
    assert reply["analysis"]["rows"] == [{"order_count": "4"}]
    assert reply["analysis"]["plan"]["regions"] == ["Aegean"]
    assert reply["additional_analyses"][0]["rows"] == []
    build_query.assert_called_once()


def test_explicit_all_region_ranking_removes_invented_limit(seeded_client, provider):
    data = (CSV.splitlines()[0] + "\nN,2025-01-05,Hat,Apparel,1,25,Black Sea\n"
            "O,2025-01-06,Case,Electronics,2,60,Mediterranean\n"
            "P,2025-01-07,Socks,Apparel,2,10,Central Anatolia\n")
    assert seeded_client.post("/upload", files={"file": ("extra.csv", data.encode(), "text/csv")}).status_code == 200
    provider.return_value.text = json.dumps({
        "version": "2", "language": "tr", "action": "analyze", "queries": [{
            "measures": ["average_order_value"], "dimensions": ["regions"],
            "ranking": {"by": "average_revenue_per_order", "direction": "desc", "limit": 1000},
        }],
    })
    response = _turn(seeded_client, str(uuid4()), "Her bölgenin sipariş başına ortalama gelirini büyükten küçüğe sırala", "tr")
    assert response.status_code == 200, response.text
    result = response.json()["analysis"]
    assert result["plan"]["semantic"]["limit"] is None
    assert [(row["region"], row["average_order_value"]) for row in result["rows"]] == [
        ("Marmara", "244.44"), ("Mediterranean", "120.00"), ("Aegean", "40.00"),
        ("Black Sea", "25.00"), ("Central Anatolia", "20.00"),
    ]


def test_explicit_region_comparison_recovers_from_entity_clarification(seeded_client, provider):
    provider.return_value.text = json.dumps({
        "version": "2", "language": "tr", "action": "clarify", "reason": "entity_required", "queries": [],
    })
    response = _turn(seeded_client, str(uuid4()), (
        "Ege bölgesinin cirosu Marmara'dan neden düşük? Sipariş sayısı ve sipariş başına gelir açısından değerlendir"
    ), "tr")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "clarification" not in payload
    result = payload["analysis"]
    assert result["plan"]["semantic"]["comparison"]["values"] == ["Aegean", "Marmara"]
    assert result["rows"] == [
        {"region": "Aegean", "revenue": "160.00", "order_count": "4", "average_order_value": "40.00"},
        {"region": "Marmara", "revenue": "2200.00", "order_count": "9", "average_order_value": "244.44"},
    ]
    assert result["changes"]["revenue"]["difference"] == "2040.00"
    provider.assert_called_once()


def test_intent_ranking_clarification_compiles_choices_without_model_plans(seeded_client, provider):
    session = str(uuid4())
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "clarify", "reason": "ranking_metric_required",
        "queries": [{"dimensions": ["product"], "period": {"year": 2025}}],
    })
    pending = _turn(seeded_client, session, "Which product led in 2025?", "en")
    assert pending.status_code == 200, pending.text
    assert pending.json()["clarification"]["options"] == ["Revenue", "Units Sold"]
    assert pending.json()["analysis"]["rows"] == []
    resolved = _turn(seeded_client, session, "2", "en", pending.json()["conversation_token"])
    assert resolved.json()["analysis"]["rows"] == [{"product_name": "Shirt", "units_sold": "20"}]
    provider.assert_called_once()


def test_grouped_comparison_keeps_full_cohort_denominators_before_ranking(seeded_client, provider):
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze", "queries": [{
            "measures": ["revenue", "units_sold", "revenue_share", "units_share"],
            "dimensions": ["category", "region"],
            "filters": {"region": ["Marmara", "Aegean"]},
            "numeric_filters": [{"field": "quantity", "operator": "gte", "value": 1}],
            "comparison": {"periods": [{"year": 2025, "month": 1}, {"year": 2025, "month": 2}],
                           "change": "both", "sort_change": "absolute"},
            "ranking": {"by": "revenue", "direction": "desc", "limit": 1,
                        "then_by": [{"key": "category", "direction": "asc"}]},
        }],
    })
    session = str(uuid4())
    response = _turn(seeded_client, session, "Compare January and February 2025 for each category and region.", "en")
    assert response.status_code == 200, response.text
    payload = response.json()
    result = payload["analysis"]
    assert result["rows"] == [{
        "category": "Home & Kitchen", "region": "Aegean",
        "revenue_baseline": "30.00", "revenue_current": "20.00", "revenue_difference": "-10.00",
        "revenue_percentage_change": "-33.33", "units_sold_baseline": "3", "units_sold_current": "2",
        "units_sold_difference": "-1", "units_sold_percentage_change": "-33.33",
        "revenue_share_baseline": "13.04", "revenue_share_current": "16.67", "revenue_share_percentage_points": "3.62",
        "units_share_baseline": "60.00", "units_share_current": "66.67", "units_share_percentage_points": "6.67",
    }]
    assert result["evidence"]["denominators"] == {
        "revenue_baseline": "230.00", "revenue_current": "120.00",
        "units_sold_baseline": "5", "units_sold_current": "3",
    }
    assert [key["key"] for key in result["plan"]["semantic"]["sort_keys"]] == ["revenue", "category"]
    assert result["plan"]["semantic"]["comparison_sort_change"] == "absolute"
    assert "percentage points" in payload["answer"]
    assert "yüzde puan" in _display_answer(payload, "tr", "en")
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze", "source": 1, "queries": [{"ranking": {"limit": 2}}],
    })
    follow_up = _turn(seeded_client, session, "Show the top two instead.", "en", payload["conversation_token"])
    assert follow_up.status_code == 200, follow_up.text
    semantic = follow_up.json()["analysis"]["plan"]["semantic"]
    assert semantic["sort_keys"] == result["plan"]["semantic"]["sort_keys"]
    assert semantic["limit"] == 2
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze", "source": 1,
        "queries": [{"ranking": {"direction": "asc"}}],
    })
    reversed_order = _turn(seeded_client, session, "Lowest first.", "en", follow_up.json()["conversation_token"])
    assert reversed_order.status_code == 200, reversed_order.text
    assert reversed_order.json()["analysis"]["plan"]["semantic"]["sort_keys"] == [
        {"key": "revenue", "direction": "asc"}, {"key": "category", "direction": "asc"},
    ]


def test_partial_intent_preserves_answer_and_resumes_only_the_unresolved_query(seeded_client, provider, monkeypatch):
    provider.return_value.text = json.dumps({
        "version": "2", "language": "tr", "action": "analyze", "queries": [
            {"measures": ["revenue"], "period": {"year": 2025}},
        ], "unresolved": [
            {"reason": "product_ranking_metric_required", "query": {
                "dimensions": ["product"], "period": {"year": 2025},
            }},
            {"reason": "net_profit"},
        ],
    })
    query = Mock(wraps=ai_analyst._sales_query)
    monkeypatch.setattr(ai_analyst, "_sales_query", query)
    session = str(uuid4())
    response = _turn(seeded_client, session, "2025 cirosu ve net kârı ne? En iyi ürün hangisi?", "tr")
    assert response.status_code == 200, response.text
    reply = response.json()
    assert reply["analysis"]["rows"] == [{"revenue": "2350.00"}]
    assert [item["outcome"] for item in reply["additional_analyses"]] == ["ambiguous", "missing_data"]
    assert reply["clarification"]["options"] == ["Ciro", "Satış Adedi"]
    assert "2.350" in reply["answer"]
    assert "2,350" in _display_answer(reply, "en", "tr")
    query.assert_called_once()
    choice = _turn(seeded_client, session, "2", "tr", reply["conversation_token"])
    assert choice.status_code == 200, choice.text
    assert choice.json()["analysis"]["rows"] == [{"product_name": "Shirt", "units_sold": "20"}]
    assert not choice.json().get("additional_analyses")
    assert query.call_count == 2
    provider.assert_called_once()


def test_ambiguous_entity_does_not_block_an_independent_query(authenticated_client, provider):
    data = CSV.replace(",Mug,", ",Mug Blue,", 1).replace(",Mug,", ",Mug Green,")
    uploaded = authenticated_client.post("/upload", files={"file": ("bi.csv", data.encode(), "text/csv")})
    assert uploaded.status_code == 200
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze", "queries": [
            {"measures": ["revenue"], "filters": {"product": ["Mug"]}},
            {"measures": ["order_count"]},
        ],
    })
    session = str(uuid4())
    response = _turn(authenticated_client, session, "Revenue for Mug, and how many orders overall?", "en")
    assert response.status_code == 200, response.text
    reply = response.json()
    assert reply["analysis"]["rows"] == [{"order_count": "13"}]
    assert reply["additional_analyses"][0]["outcome"] == "ambiguous"
    assert reply["clarification"]["options"] == ["Mug Blue", "Mug Green"]
    choice = _turn(authenticated_client, session, "Mug Blue", "en", reply["conversation_token"])
    assert choice.json()["analysis"]["rows"] == [{"revenue": "30.00"}]
    assert not choice.json().get("additional_analyses")


def test_intent_compiles_composable_queries_without_losing_share_or_comparison(seeded_client, provider):
    provider.return_value.text = json.dumps({
        "version": "2", "language": "en", "action": "analyze",
        "queries": [
            {"measures": ["revenue_share"], "share": "combined_ranking",
             "dimensions": ["category"], "limit": 2, "period": {"year": 2025}},
            {"measures": ["revenue", "units_sold"], "numeric_filters": [
                {"field": "quantity", "operator": "gte", "value": 2}],
             "comparison": {"periods": [{"year": 2025, "month": 1}, {"year": 2025, "month": 2}],
                            "change": "both"}},
        ],
    })
    response = seeded_client.post("/ai/ask", json={"question": "Top categories' combined share in 2025 and compare both months"})
    assert response.status_code == 200, response.text
    assert response.json()["analysis"]["rows"][0]["percentage_share"] == "93.62"
    assert response.json()["additional_analyses"][0]["rows"] == [
        {"period": "2025-01", "revenue": "230.00", "units_sold": "5"},
        {"period": "2025-02", "revenue": "20.00", "units_sold": "2"},
    ]
