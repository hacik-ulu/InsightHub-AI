"""Exercise the Sales Analytics page with the shared upload report."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
import pyarrow as pa
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = ROOT / "sample_data"


@pytest.fixture
def dashboard(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[AppTest, Mock]]:
    with TestClient(app) as backend:
        monkeypatch.setattr(
            "requests.get", lambda url, **kwargs: backend.get(
                urlsplit(url).path, headers=kwargs.get("headers"),
            )
        )
        post = Mock(
            side_effect=lambda _url, **kwargs: backend.post(
                "/upload", files=kwargs["files"], headers=kwargs["headers"],
            )
        )
        monkeypatch.setattr("requests.post", post)
        monkeypatch.setattr("requests.delete", lambda url, **kwargs: backend.delete(
            urlsplit(url).path, headers=kwargs.get("headers"),
        ))
        ui = AppTest.from_file(str(ROOT / "frontend" / "app.py")).run()
        assert not ui.exception
        yield ui, post


def open_page(ui: AppTest, title: str) -> None:
    # AppTest's public switch_page only accepts file-based pages.
    ui._page_hash = next(
        link.proto.page_script_hash
        for link in ui.sidebar.page_link
        if link.value == title
    )
    ui.run()
    assert not ui.exception
    assert ui.subheader[0].value == title


def test_shows_read_only_demo_without_an_upload(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard

    open_page(ui, "Sales Analytics")

    assert not ui.file_uploader
    assert not ui.expander
    assert any(item.value == "Default Sample Dataset" for item in ui.caption)
    assert len(ui.get("plotly_chart")) == 4
    post.assert_not_called()


def test_return_to_sample_clears_the_dashboard_session(dashboard):
    ui, post = dashboard
    csv = (
        b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
        b"one,2025-01-01,Mouse,Electronics,2,13,Marmara\n"
    )
    ui.file_uploader[0].set_value(("personal.csv", csv, "text/csv")).run()
    next(button for button in ui.button if button.label == "Analyze Data").click().run()
    assert not ui.exception
    open_page(ui, "Sales Analytics")
    assert any(item.value == "Personal Dataset" for item in ui.caption)
    assert {item.label: item.value for item in ui.metric}["Total Revenue"] == "₺26.00"
    assert not any(button.label == "Return to sample data" for button in ui.button)
    ui.session_state["analyst_chat_history"] = ["cached personal result"]
    ui.session_state["analyst_sales_session"] = "previous context"
    open_page(ui, "Data Quality")
    next(button for button in ui.button if button.label == "Return to sample data").click().run()
    assert not ui.exception
    assert any(item.value == "Default Sample Dataset" for item in ui.caption)
    open_page(ui, "Sales Analytics")
    assert {item.label: item.value for item in ui.metric}["Total Revenue"] == "₺1,478,763.10"
    for key in ("sales_dataset", "data_quality_report", "analyst_chat_history", "analyst_sales_session"):
        assert key not in ui.session_state
    post.assert_called_once()


def test_new_session_uses_persisted_sales_without_upload(authenticated_client, dashboard):
    ui, post = dashboard
    sample = SAMPLE_DATA / "retail_sales.csv"
    uploaded = authenticated_client.post("/upload", files={"file": (sample.name, sample.read_bytes(), "text/csv")})
    assert uploaded.status_code == 200
    open_page(ui, "Sales Analytics")
    assert {metric.label: metric.value for metric in ui.metric}["Total Revenue"] == "₺1,478,763.10"
    assert len(ui.get("plotly_chart")) == 4
    post.assert_not_called()


def test_backend_startup_does_not_look_like_missing_sales(dashboard, monkeypatch):
    ui, post = dashboard
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_BASE_URL", "https://backend.example.com")
    monkeypatch.setattr("requests.get", Mock(return_value=Mock(
        status_code=503, headers={"Content-Type": "text/html"},
    )))
    open_page(ui, "Sales Analytics")
    assert "getting ready" in ui.warning[0].value
    assert not ui.metric
    assert any(button.label == "Try again" for button in ui.button)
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

    open_page(ui, "Sales Analytics")

    assert not ui.file_uploader
    assert {metric.label: metric.value for metric in ui.metric} == {
        "Total Revenue": "₺1,478,763.10",
        "Total Orders": "500",
        "Units Sold": "2,285",
        "Average Order Value": "₺2,957.53",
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
    assert all(label.endswith("%") for label in category["text"])
    assert product["orientation"] == "h"
    assert all("₺" in trace["hovertemplate"] for trace in (monthly, category, region, product))

    analytics = report["analytics"]
    assert monthly["y"] == [row["revenue"] for row in analytics["monthly_revenue"]]
    assert category["values"] == [row["revenue"] for row in analytics["revenue_by_category"]]
    assert region["y"] == [row["revenue"] for row in analytics["revenue_by_region"]]
    assert product["y"] == [row["product_name"] for row in analytics["top_products"]]
    assert product["x"] == [row["revenue"] for row in analytics["top_products"]]
    post.assert_called_once()


def test_invalid_upload_keeps_demo_charts(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard
    invalid_csv = (
        b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
        b"01,2025-01-01,Mouse,Electronics,0,10,Marmara\n"
    )
    ui.file_uploader[0].set_value(("invalid.csv", invalid_csv, "text/csv")).run()
    ui.button[0].click().run()

    open_page(ui, "Sales Analytics")

    assert any(item.value == "Default Sample Dataset" for item in ui.caption)
    assert len(ui.get("plotly_chart")) == 4
    post.assert_called_once()


def test_workspace_language_persists_and_localizes_existing_report(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard
    assert ui.sidebar.selectbox[0].value == "en"
    assert ui.subheader[0].value == "Data Quality"
    assert not any("Backend:" in item.value for item in ui.sidebar.markdown)
    sample = SAMPLE_DATA / "retail_sales.csv"
    ui.file_uploader[0].set_value((sample.name, sample.read_bytes(), "text/csv")).run()
    ui.button[0].click().run()

    ui.sidebar.selectbox[0].set_value("tr").run()
    assert not ui.exception
    assert ui.subheader[0].value == "Veri Kalitesi"
    assert ui.button[0].label == "Veriyi Analiz Et"
    assert ui.expander[0].label == "Desteklenen CSV formatı"
    assert any(button.label == "Örnek veriye dön" for button in ui.button)
    assert not any("API:" in item.value for item in ui.sidebar.markdown)
    assert {metric.label: metric.value for metric in ui.metric}["Veri Kalitesi Puanı"] == "%100,00"
    preview = ui.dataframe[0].proto.arrow_data
    assert pa.types.is_decimal(pa.ipc.open_stream(preview.data).schema.field("unit_price").type)
    display = pa.ipc.open_stream(preview.styler.display_values).read_all()
    assert display.column("unit_price")[0].as_py() == "699,90 ₺"
    assert ui.dataframe[0].value["category"].iloc[0] == "Elektronik"
    assert ui.dataframe[0].value["product_name"].iloc[0] == "USB-C Charger"

    open_page(ui, "Satış Analizi")
    assert ui.sidebar.selectbox[0].value == "tr"
    values = {metric.label: metric.value for metric in ui.metric}
    assert values["Toplam Ciro"] == "1.478.763,10 ₺"
    assert values["Satış Adedi"] == "2.285"
    charts = [json.loads(chart.proto.spec) for chart in ui.get("plotly_chart")]
    assert charts[0]["layout"]["title"]["text"] == "Aylık Ciro"
    assert charts[0]["layout"]["separators"] == ",."
    assert charts[0]["layout"]["yaxis"]["ticksuffix"] == " ₺"
    assert charts[0]["layout"]["xaxis"]["ticktext"][0] == "Oca 2025"
    assert charts[1]["data"][0]["labels"][0] == "Giyim"
    assert all(label.startswith("%") for label in charts[1]["data"][0]["text"])
    assert "Ege" in charts[2]["data"][0]["customdata"]
    report = ui.session_state["data_quality_report"]
    assert report["analytics"]["total_revenue"] == 1478763.10
    assert report["analytics"]["units_sold"] == 2285

    open_page(ui, "Yapay Zekâ Veri Analisti")
    assert ui.sidebar.selectbox[0].value == "tr"
    assert ui.chat_input[0].proto.placeholder == "Toplam ciro ne kadardı?"
    assert "En çok ciro yapan ilk 3 kategori hangileri?" in [button.label for button in ui.expander[0].button]
    open_page(ui, "Veri Kalitesi")
    assert ui.sidebar.selectbox[0].value == "tr"
    post.assert_called_once()
