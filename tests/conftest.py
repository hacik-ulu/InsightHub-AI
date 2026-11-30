"""Keep every automated test isolated from the configured database."""

from collections.abc import Iterator
from secrets import token_urlsafe

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from backend import ai_rate_limit, database
from backend.main import app
from backend.sales_storage import initialize_database


@pytest.fixture(autouse=True)
def app_access_key(monkeypatch: pytest.MonkeyPatch) -> str:
    key = token_urlsafe(32)
    monkeypatch.setenv("APP_ACCESS_KEY", key)
    return key


@pytest.fixture
def authenticated_client(app_access_key: str) -> Iterator[TestClient]:
    with TestClient(app, headers={"X-App-Key": app_access_key}) as client:
        yield client


@pytest.fixture(autouse=True)
def isolate_ai_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_rate_limit, "limiter", ai_rate_limit.AIRateLimiter())
    monkeypatch.delenv("TRUST_RENDER_FREE_PROXY", raising=False)


@pytest.fixture(autouse=True)
def test_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    try:
        initialize_database()
        yield engine
    finally:
        engine.dispose()
