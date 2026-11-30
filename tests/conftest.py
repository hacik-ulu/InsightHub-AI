"""Keep every automated test isolated from the configured database."""

from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from backend import database
from backend.sales_storage import initialize_database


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
