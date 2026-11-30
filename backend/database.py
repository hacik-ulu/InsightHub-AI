"""PostgreSQL connection configuration and transaction management."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session

from .deployment import is_production

DOTENV_PATH = Path(__file__).resolve().parents[1] / ".env"


class DatabaseConfigurationError(RuntimeError):
    """A database configuration problem safe to report without credentials."""


def _database_url() -> URL:
    value = os.getenv("DATABASE_URL")
    if (not value or not value.strip()) and not is_production():
        try:
            value = dotenv_values(DOTENV_PATH, interpolate=False).get("DATABASE_URL")
        except OSError:
            raise DatabaseConfigurationError("The local .env could not be read.") from None
    if not value or not value.strip():
        raise DatabaseConfigurationError("DATABASE_URL is not configured.")

    try:
        url = make_url(value.strip())
    except (ArgumentError, ValueError):
        raise DatabaseConfigurationError(
            "DATABASE_URL is not a valid URL."
        ) from None

    if url.drivername not in {"postgres", "postgresql", "postgresql+psycopg"}:
        raise DatabaseConfigurationError("DATABASE_URL must use PostgreSQL.")
    if not url.host or not url.database:
        raise DatabaseConfigurationError(
            "DATABASE_URL must include a host and database."
        )

    options = dict(url.query)
    options.setdefault("sslmode", "require")
    if url.host.lower().endswith(".neon.tech"):
        if options["sslmode"] not in {"require", "verify-ca", "verify-full"}:
            raise DatabaseConfigurationError("Neon connections require SSL.")
        options["channel_binding"] = "require"
    return url.set(drivername="postgresql+psycopg", query=options)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Build the connection pool lazily for this backend process."""
    return create_engine(
        _database_url(),
        pool_pre_ping=True,
        pool_timeout=5,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """Commit a successful operation or roll it back and close the session."""
    with Session(get_engine()) as session, session.begin():
        yield session
