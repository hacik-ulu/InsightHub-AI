"""Test the Streamlit Data Quality workflow and its session state."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.main import app
from frontend.data_quality import calculate_quality_score

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_NAME = "retail_sales_invalid.csv"


@pytest.fixture
def data_quality_app(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[AppTest, Mock]]:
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
        streamlit_app = AppTest.from_file(str(ROOT / "frontend" / "app.py")).run()
        assert not streamlit_app.exception
        yield streamlit_app, post


@pytest.mark.parametrize(
    ("valid", "total", "expected"),
    [(500, 500, 100.0), (5, 27, 18.5185185185), (0, 10, 0.0), (0, 0, 0.0)],
)
def test_calculates_data_quality_score(valid: int, total: int, expected: float) -> None:
    assert calculate_quality_score(valid, total) == pytest.approx(expected)


def test_analyzes_csv_and_keeps_report_until_file_changes(
    data_quality_app: tuple[AppTest, Mock],
) -> None:
    ui, post = data_quality_app
    assert "preloaded with sample sales data" in ui.info[0].value
    assert ui.expander[0].label == "Supported CSV format"
    assert "`order_date`" in ui.expander[0].markdown[0].value
    assert ui.button[0].label == "Analyze Data"
    assert ui.button[0].disabled
    sample = (ROOT / "sample_data" / UPLOAD_NAME).read_bytes()
    ui.file_uploader[0].set_value((UPLOAD_NAME, sample, "text/csv")).run()
    assert not ui.button[0].disabled
    post.assert_not_called()

    ui.button[0].click().run()

    assert not ui.exception
    assert {metric.label: metric.value for metric in ui.metric} == {
        "Total Records": "27",
        "Valid Records": "5",
        "Invalid Records": "22",
        "Data Quality Score": "18.52%",
    }
    assert ui.get("progress")[0].proto.value == 18
    assert ui.dataframe[0].value.iloc[0].to_dict() == {
        "row_number": 7,
        "column": "product_name",
        "message": "Value is missing or blank.",
    }
    assert len(ui.dataframe[0].value) == 22
    assert ui.dataframe[1].value["order_id"].tolist() == [
        f"ORD-{number:04d}" for number in range(1, 6)
    ]

    ui.run()
    assert len(ui.metric) == 4
    post.assert_called_once()

    ui.file_uploader[0].set_value((UPLOAD_NAME, b"new content", "text/csv")).run()
    assert not ui.metric and not ui.dataframe
    post.assert_called_once()


@pytest.mark.parametrize(
    ("content", "failure", "message"),
    [
        (b"order_id\n1\n", None, "Missing required columns"),
        (b"sample", requests.ConnectionError(), "Check your connection and try again."),
    ],
)
def test_shows_analysis_errors_without_crashing(
    data_quality_app: tuple[AppTest, Mock],
    content: bytes,
    failure: requests.RequestException | None,
    message: str,
) -> None:
    ui, post = data_quality_app
    if failure is not None:
        post.side_effect = failure
    ui.file_uploader[0].set_value(("sales.csv", content, "text/csv")).run()
    ui.button[0].click().run()

    assert not ui.exception
    assert message in ui.error[0].value
    assert not ui.metric
