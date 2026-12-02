"""Exercise the Sales Analytics page with the shared upload report."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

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
            "requests.get", lambda *_args, **_kwargs: backend.get("/health")
        )
        post = Mock(
            side_effect=lambda _url, **kwargs: backend.post(
                "/upload", files=kwargs["files"], headers=kwargs["headers"],
            )
        )
        monkeypatch.setattr("requests.post", post)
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


def test_directs_users_to_data_quality_without_a_report(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard

    open_page(ui, "Sales Analytics")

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

    open_page(ui, "Sales Analytics")

    assert "No valid sales records were found" in ui.info[0].value
    assert not ui.metric and not ui.get("plotly_chart")
    post.assert_called_once()


def test_workspace_language_persists_and_localizes_existing_report(
    dashboard: tuple[AppTest, Mock],
) -> None:
    ui, post = dashboard
    assert ui.sidebar.selectbox[0].value == "en"
    assert ui.subheader[0].value == "Data Quality"
    assert any("Backend: Online" in item.value for item in ui.sidebar.markdown)
    sample = SAMPLE_DATA / "retail_sales.csv"
    ui.file_uploader[0].set_value((sample.name, sample.read_bytes(), "text/csv")).run()
    ui.button[0].click().run()

    ui.sidebar.selectbox[0].set_value("tr").run()
    assert not ui.exception
    assert ui.subheader[0].value == "Veri Kalitesi"
    assert ui.button[0].label == "Veriyi Analiz Et"
    assert any("API: Çevrimiçi" in item.value for item in ui.sidebar.markdown)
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
