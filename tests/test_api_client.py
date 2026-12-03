"""Tests for the frontend HTTP client without external requests."""

from unittest.mock import Mock

import pytest
import requests

from frontend.api_client import UploadError, is_backend_online, upload_sales_csv


@pytest.fixture
def mock_get(monkeypatch: pytest.MonkeyPatch) -> Mock:
    get = Mock()
    monkeypatch.setattr("requests.get", get)
    return get


@pytest.mark.parametrize(
    ("base_url", "expected_url"),
    [
        (None, "http://127.0.0.1:8000/health"),
        ("  ", "http://127.0.0.1:8000/health"),
        (" https://api.example.test/v1/ ", "https://api.example.test/v1/health"),
    ],
)
def test_returns_online_for_healthy_backend(
    monkeypatch: pytest.MonkeyPatch,
    mock_get: Mock,
    base_url: str | None,
    expected_url: str,
) -> None:
    if base_url is None:
        monkeypatch.delenv("API_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("API_BASE_URL", base_url)
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = {"status": "ok"}

    assert is_backend_online() is True
    mock_get.assert_called_once_with(
        expected_url, timeout=2.0, allow_redirects=False
    )


@pytest.mark.parametrize("error", [requests.Timeout, requests.ConnectionError])
def test_returns_offline_on_request_failure(
    mock_get: Mock, error: type[requests.RequestException]
) -> None:
    mock_get.side_effect = error("Request failed")

    assert is_backend_online() is False


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (503, b'{"status": "ok"}'),
        (302, b'{"status": "ok"}'),
        (200, b'{"status": "degraded"}'),
        (200, b'[{"status": "ok"}]'),
        (200, b"Not JSON"),
    ],
)
def test_returns_offline_for_unhealthy_response(
    mock_get: Mock, status_code: int, payload: bytes
) -> None:
    response = requests.Response()
    response.status_code = status_code
    response._content = payload
    mock_get.return_value = response

    assert is_backend_online() is False


@pytest.fixture
def mock_post(monkeypatch: pytest.MonkeyPatch) -> Mock:
    post = Mock()
    monkeypatch.setattr("requests.post", post)
    return post


def test_upload_sends_multipart_and_returns_backend_data(
    monkeypatch: pytest.MonkeyPatch, mock_post: Mock, app_access_key: str,
) -> None:
    monkeypatch.setenv("API_BASE_URL", "https://api.example.test/")
    payload = {
        "total_records": 1,
        "valid_records": 1,
        "invalid_records": 0,
        "errors": [],
        "preview": [{"order_id": "ORD-0001"}],
    }
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = payload

    assert upload_sales_csv("sales.csv", b"sample") == payload
    mock_post.assert_called_once_with(
        "https://api.example.test/upload",
        files={"file": ("sales.csv", b"sample", "text/csv")},
        headers={"X-App-Key": app_access_key},
        timeout=(2.0, 30.0),
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    ("error", "message"),
    [(requests.Timeout, "timed out"), (requests.ConnectionError, "Could not reach")],
)
def test_upload_reports_network_errors(
    mock_post: Mock, error: type[requests.RequestException], message: str
) -> None:
    mock_post.side_effect = error()

    with pytest.raises(UploadError, match=message):
        upload_sales_csv("sales.csv", b"sample")


@pytest.mark.parametrize(
    ("status", "content", "message"),
    [
        (422, b'{"detail":"Missing required columns: region"}', "Missing required columns: region"),
        (413, b'{"detail":"CSV file exceeds the 5 MiB limit."}', "5 MiB limit"),
        (503, b"Unavailable", "temporarily unavailable"),
        (200, b"Not JSON", "unexpected analysis response"),
        (200, b'{"total_records":5}', "unexpected analysis response"),
    ],
)
def test_upload_reports_http_or_response_errors(
    mock_post: Mock, status: int, content: bytes, message: str
) -> None:
    response = requests.Response()
    response.status_code = status
    response._content = content
    mock_post.return_value = response

    with pytest.raises(UploadError, match=message):
        upload_sales_csv("sales.csv", b"sample")
