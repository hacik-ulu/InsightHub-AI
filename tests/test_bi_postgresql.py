"""Opt-in, read-only BI release checks for a dedicated local PostgreSQL fixture."""

import json
import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from backend import ai_analyst, database
from backend.analytics_plan import CanonicalPlan
from backend.sales_storage import Sale


@pytest.mark.skipif(
    not os.getenv("INSIGHTHUB_BI_TEST_POSTGRES_URL"),
    reason="Set INSIGHTHUB_BI_TEST_POSTGRES_URL for the local BI release fixture.",
)
def test_bi_postgresql_release_fixture(authenticated_client, monkeypatch):
    url = make_url(os.environ["INSIGHTHUB_BI_TEST_POSTGRES_URL"])
    if (
        url.drivername != "postgresql+psycopg"
        or url.host not in {"127.0.0.1", "::1"}
        or url.database != "insighthub_bi_test"
        or url.query
    ):
        pytest.fail("Use a direct loopback connection to the dedicated insighthub_bi_test database.")
    engine = create_engine(url, connect_args={"connect_timeout": 3}, hide_parameters=True)
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    # This loopback fixture exercises read-only PostgreSQL expressions, not dataset authorization.
    monkeypatch.setitem(vars(ai_analyst), "sales_source", lambda _connection, _dataset: Sale.__table__)

    def execute(step, *, stateful=False):
        plan = CanonicalPlan.model_validate_json(json.dumps({
            "version": "1", "language": "en", "intent": {"kind": "analyze", "steps": [step]},
        }))
        monkeypatch.setattr(ai_analyst, "classify_question", lambda *args, **kwargs: plan)
        request: dict[str, object] = {"question": "Read the synthetic fixture"}
        if stateful:
            request["conversation"] = {"session_id": str(uuid4())}
        response = authenticated_client.post("/ai/ask", json=request)
        assert response.status_code == 200, response.text
        return response.json()

    try:
        period = {"year": 2025}
        totals = execute({
            "measures": ["revenue", "units_sold", "order_count", "average_order_value"], "period": period,
        })["analysis"]
        assert totals["rows"] == [{
            "revenue": "440.00", "units_sold": "12", "order_count": "5", "average_order_value": "88.00",
        }]
        assert totals["evidence"]["dataset_start"] == "2024-11-02"
        assert totals["evidence"]["dataset_end"] == "2025-03-01"

        ranked = {
            "measures": ["revenue_share"], "dimensions": ["category"], "period": period,
            "order_by": [{"key": "revenue_share", "direction": "desc"}], "limit": 2,
        }
        share = execute({**ranked, "reference": {"selection": "combined_ranking"}})["analysis"]
        assert share["rows"] == [{
            "percentage_share": "86.36", "revenue": "380.00", "total_revenue": "440.00",
        }]
        assert share["evidence"]["denominators"] == {"revenue": "440.00"}
        per_group = execute({**ranked, "reference": {"selection": "each_group"}})["analysis"]
        assert per_group["rows"] == [
            {"category": "Electronics", "revenue_share": "68.18"},
            {"category": "Apparel", "revenue_share": "18.18"},
        ]

        filtered = execute({
            "measures": ["revenue"], "period": period,
            "numeric_filters": [{"field": "unit_price", "operator": "gte", "value": "50"}],
        })["analysis"]
        assert filtered["rows"] == [{"revenue": "300.00"}]

        def compare(month):
            return execute({
                "measures": ["revenue"], "comparison": {
                    "periods": [{"year": 2025, "month": 1}, {"year": 2025, "month": month}],
                    "change": "percent",
                },
            })["analysis"]

        assert compare(2)["changes"]["revenue"]["percentage_change"] == "-43.48"
        missing = compare(4)
        assert missing["outcome"] == "missing_data"
        assert missing["changes"]["revenue"]["missing"] == ["2025-04"]
        assert missing["changes"]["revenue"]["percentage_change"] is None

        entity = execute({"measures": ["revenue"], "label_filters": {"product": ["Mug"]}}, stateful=True)
        assert entity["analysis"]["outcome"] == "ambiguous"
        assert entity["clarification"]["options"] == ["Mug Blue", "Mug Green"]
    finally:
        engine.dispose()
