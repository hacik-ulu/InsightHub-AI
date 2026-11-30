"""Keep every automated test isolated from the configured database."""

from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from backend import ai_rate_limit, database
from backend.sales_storage import initialize_database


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
