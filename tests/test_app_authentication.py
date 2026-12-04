"""Exercise the application key without contacting Gemini or production data."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from backend import ai_analyst, database
from backend.main import app
from frontend import api_client

QUESTION = {"question": "What was total revenue?"}
CSV = (
    b"order_id,order_date,product_name,category,quantity,unit_price,region\n"
    b"1,2025-01-02,Mouse,Tech,2,20.25,West\n"
)


@pytest.fixture
def operations(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    classify = Mock(return_value=ai_analyst.AnalysisPlan(
        operation="total_revenue", language="en",
    ))
    save = Mock(return_value=("fixture-token", 1))
    monkeypatch.setattr(ai_analyst, "classify_question", classify)
    monkeypatch.setattr("backend.upload.replace_dataset", save)
    return classify, save


def post_protected_requests(
    client: TestClient, headers: dict[str, str] | list[tuple[str, str]],
) -> tuple[Response, Response]:
    return (
        client.post("/ai/ask", json=QUESTION, headers=headers),
        client.post("/upload", files={"file": ("sales.csv", CSV, "text/csv")}, headers=headers),
    )


def test_correct_key_allows_both_operations(
    app_access_key: str, operations: tuple[Mock, Mock],
) -> None:
    result = post_protected_requests(TestClient(app), {"X-App-Key": app_access_key})

    assert [response.status_code for response in result] == [200, 200]
    for response in result:
        assert app_access_key not in response.text
    for operation in operations:
        operation.assert_called_once()


@pytest.mark.parametrize("kind", ["missing", "wrong", "duplicate"])
def test_invalid_credentials_are_denied_before_any_work(
    kind: str, app_access_key: str, operations: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate_check = Mock(side_effect=AssertionError("Rate limiter should not be called"))
    monkeypatch.setattr("backend.ai_rate_limit.limiter", Mock(retry_after=rate_check))
    headers = {
        "missing": [],
        "wrong": [("X-App-Key", "incorrect-value")],
        "duplicate": [("X-App-Key", app_access_key), ("X-App-Key", app_access_key)],
    }[kind]

    for response in post_protected_requests(TestClient(app), headers):
        assert response.status_code == 401
        assert response.json() == {"detail": "Unauthorized."}
    rate_check.assert_not_called()
    for operation in operations:
        operation.assert_not_called()


def test_production_without_environment_key_fails_closed_and_keeps_health_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    app_access_key: str, operations: tuple[Mock, Mock],
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("APP_ACCESS_KEY")
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"APP_ACCESS_KEY={app_access_key}\n", encoding="utf-8")
    monkeypatch.setattr(database, "DOTENV_PATH", dotenv)
    client = TestClient(app)

    for response in post_protected_requests(client, {"X-App-Key": app_access_key}):
        assert response.status_code == 503
        assert response.json() == {"detail": "API access is not configured."}
    assert client.get("/health").json() == {"status": "ok"}
    for operation in operations:
        operation.assert_not_called()


def test_frontend_sends_key_server_side_and_masks_unauthorized_response(
    monkeypatch: pytest.MonkeyPatch, app_access_key: str,
) -> None:
    backend = Mock()
    backend.return_value.status_code = 401
    backend.return_value.json.return_value = {"detail": app_access_key}
    monkeypatch.setattr("requests.post", backend)

    with pytest.raises(api_client.AnalystRequestError, match="API access was denied") as error:
        api_client.ask_sales_question(QUESTION["question"])
    assert app_access_key not in str(error.value)
    assert backend.call_args.kwargs["headers"] == {"X-App-Key": app_access_key}

    monkeypatch.delenv("APP_ACCESS_KEY")
    with pytest.raises(api_client.UploadError, match="temporarily unavailable"):
        api_client.upload_sales_csv("sales.csv", CSV)
    with pytest.raises(api_client.AnalystRequestError, match="temporarily unavailable"):
        api_client.ask_sales_question(QUESTION["question"])
    backend.assert_called_once()
