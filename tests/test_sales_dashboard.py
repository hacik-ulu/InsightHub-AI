"""Exercise the Sales Analytics page with the shared upload report."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"


@pytest.fixture
def dashboard(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[AppTest, Mock]]:
    with TestClient(app) as backend:
        monkeypatch.setattr(
            requests, "get", lambda *_args, **_kwargs: backend.get("/health")
        )
        post = Mock(
            side_effect=lambda _url, **kwargs: backend.post(
                "/upload", files=kwargs["files"], headers=kwargs["headers"],
            )
        )
        monkeypatch.setattr(requests, "post", post)
        ui = AppTest.from_file(str(ROOT / "frontend" / "app.py")).run()
        assert not ui.exception
        yield ui, post


def open_sales_analytics(ui: AppTest) -> None:
    # AppTest's public switch_page only accepts file-based pages.
    ui._page_hash = next(
        link.proto.page_script_hash
        for link in ui.sidebar.page_link
        if link.value == "Sales Analytics"
    )
    ui.run()
    assert not ui.exception
    assert ui.subheader[0].value == "Sales Analytics"


def test_directs_users_to_data_quality_without_a_report(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard

    open_sales_analytics(ui)

    assert "Upload and analyze a sales CSV in Data Quality" in ui.info[0].value
    assert any(link.value == "Go to Data Quality" for link in ui.main.page_link)
    assert not ui.metric and not ui.get("plotly_chart")
    post.assert_not_called()


def test_reuses_full_backend_analytics_and_renders_four_charts(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard
    sample = SAMPLE_DATA / "retail_sales.csv"
    ui.file_uploader[0].set_value((sample.name, sample.read_bytes(), "text/csv")).run()
    ui.button[0].click().run()
    report = ui.session_state["data_quality_report"]
    assert len(report["preview"]) == 5

    open_sales_analytics(ui)

    assert not ui.file_uploader
    assert {metric.label: metric.value for metric in ui.metric} == {
        "Total Revenue": "1,478,763.10 TRY",
        "Total Orders": "500",
        "Units Sold": "2,285",
        "Average Order Value": "2,957.53 TRY",
    }
    charts = [json.loads(chart.proto.spec) for chart in ui.get("plotly_chart")]
    assert [chart["layout"]["title"]["text"] for chart in charts] == [
        "Monthly Revenue", "Revenue by Category", "Revenue by Region", "Top 5 Products"
    ]
    monthly, category, region, product = [chart["data"][0] for chart in charts]
    assert [trace["type"] for trace in (monthly, category, region, product)] == [
        "scatter", "pie", "bar", "bar"
    ]
    assert monthly["mode"] == "lines+markers"
    ticks = charts[0]["layout"]["xaxis"]["tickvals"]
    assert len(ticks) == len(set(ticks)) <= 6
    assert ticks[0] == monthly["x"][0] and ticks[-1] == monthly["x"][-1]
    assert category["hole"] > 0
    assert "%{percent" in category["texttemplate"]
    assert product["orientation"] == "h"
    assert all("TRY" in trace["hovertemplate"] for trace in (monthly, category, region, product))

    analytics = report["analytics"]
    assert monthly["y"] == [row["revenue"] for row in analytics["monthly_revenue"]]
    assert category["values"] == [row["revenue"] for row in analytics["revenue_by_category"]]
    assert region["y"] == [row["revenue"] for row in analytics["revenue_by_region"]]
    assert product["y"] == [row["product_name"] for row in analytics["top_products"]]
    assert product["x"] == [row["revenue"] for row in analytics["top_products"]]
    post.assert_called_once()


def test_shows_no_valid_records_without_empty_charts(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard
    invalid_csv = (
        b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
        b"01,2025-01-01,Mouse,Electronics,0,10,Marmara\n"
    )
    ui.file_uploader[0].set_value(("invalid.csv", invalid_csv, "text/csv")).run()
    ui.button[0].click().run()

    open_sales_analytics(ui)

    assert "No valid sales records were found" in ui.info[0].value
    assert not ui.metric and not ui.get("plotly_chart")
    post.assert_called_once()
