"""Verify production configuration without using external services."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend import ai_analyst, database
from backend.deployment import configure_cors
from frontend import api_client

ROOT = Path(__file__).resolve().parents[1]
BACKEND_URL = "https://insighthub-api-example.onrender.com"
FRONTEND_URL = "https://insighthub-example.streamlit.app"


def test_streamlit_cloud_entrypoint_does_not_poll_health_on_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_BASE_URL", f"{BACKEND_URL}/")
    get = Mock()
    get.return_value.status_code = 200
    get.return_value.json.return_value = {"status": "ok"}
    monkeypatch.setattr("requests.get", get)

    ui = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()

    assert not ui.exception
    assert not any("Backend:" in item.value for item in ui.sidebar.markdown)
    get.assert_not_called()


@pytest.mark.parametrize("url", ["", "https://localhost:8000", "https://127.0.0.2", "http://api.example.test"])
def test_production_frontend_does_not_try_local_or_invalid_urls(
    monkeypatch: pytest.MonkeyPatch, url: str,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_BASE_URL", url)
    get, post = Mock(), Mock()
    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr("requests.post", post)

    assert not api_client.is_backend_online()
    with pytest.raises(api_client.UploadError, match="temporarily unavailable"):
        api_client.upload_sales_csv("example.csv", b"data")
    with pytest.raises(api_client.AnalystRequestError, match="temporarily unavailable"):
        api_client.ask_sales_question("What was total revenue?")
    get.assert_not_called()
    post.assert_not_called()


def test_production_cold_start_error_does_not_repeat_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_BASE_URL", BACKEND_URL)
    post = Mock(side_effect=requests.ReadTimeout("private detail"))
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(api_client.AnalystRequestError, match="may still be getting ready") as failure:
        api_client.ask_sales_question("What was total revenue?")
    assert "private detail" not in str(failure.value)
    post.assert_called_once()
    assert post.call_args.args == (f"{BACKEND_URL}/ai/ask",)


@pytest.mark.parametrize(("language", "startup"), [
    ("en", "The system may still be getting ready."),
    ("tr", "Sistem hazırlanıyor olabilir."),
])
def test_gateway_response_guides_startup_wait_without_another_request(monkeypatch, language, startup):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("API_BASE_URL", BACKEND_URL)
    response = requests.Response()
    response.status_code = 503
    response.headers["Content-Type"] = "text/html"
    response._content = b"<h1>503 private upstream details</h1>"
    post, get = Mock(return_value=response), Mock()
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.get", get)

    with pytest.raises(api_client.AnalystRequestError, match=startup) as failure:
        api_client.ask_sales_question("What was total revenue?", language)
    assert "503" not in str(failure.value)
    assert "private upstream details" not in str(failure.value)
    post.assert_called_once()
    get.assert_not_called()


def test_production_backend_ignores_local_secret_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "DATABASE_URL=postgresql://demo.neon.tech/local\nGEMINI_API_KEY=local-placeholder\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(database, "DOTENV_PATH", dotenv)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = Mock()
    monkeypatch.setattr("backend.ai_analyst.genai.Client", client)

    with pytest.raises(database.DatabaseConfigurationError, match="not configured"):
        database._database_url()
    with pytest.raises(ai_analyst.AnalystError, match="requires GEMINI_API_KEY"):
        ai_analyst.classify_question("What was total revenue?")
    client.assert_not_called()
    monkeypatch.setenv("DATABASE_URL", "postgresql://demo.neon.tech/deployed")
    assert database._database_url().database == "deployed"


def test_cors_is_opt_in_and_limits_preflight_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    default_app = FastAPI()
    configure_cors(default_app)
    assert not default_app.user_middleware

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", FRONTEND_URL)
    configured_app = FastAPI()
    configure_cors(configured_app)
    client = TestClient(configured_app)

    headers = {
        "Origin": FRONTEND_URL,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    }
    accepted = client.options("/upload", headers=headers)
    assert accepted.status_code == 200
    assert accepted.headers["access-control-allow-origin"] == FRONTEND_URL
    assert "access-control-allow-credentials" not in accepted.headers
    denied = client.options("/upload", headers={**headers, "Origin": "https://other.example.test"})
    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers
    assert client.options(
        "/upload", headers={**headers, "Access-Control-Request-Method": "DELETE"},
    ).status_code == 400


@pytest.mark.parametrize("value", ["*", "https://*.streamlit.app", "http://localhost:8501"])
def test_cors_rejects_broad_or_non_https_production_origins(
    monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", value)
    with pytest.raises(ValueError, match="exact browser origins"):
        configure_cors(FastAPI())
