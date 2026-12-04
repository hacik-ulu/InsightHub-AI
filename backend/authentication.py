"""Shared server-to-server authentication for protected API endpoints."""

import hmac
import os

from fastapi import HTTPException, Request
from sqlalchemy.exc import SQLAlchemyError

from . import database
from .sales_storage import DatasetUnavailable, dataset_key, sales_source


def require_app_access(request: Request) -> None:
    """Compare the single request header with the configured application key."""
    expected = os.getenv("APP_ACCESS_KEY", "")
    if not expected or any(not "!" <= character <= "~" for character in expected):
        raise HTTPException(503, "API access is not configured.")

    supplied = request.headers.getlist("X-App-Key")
    if len(supplied) != 1 or not hmac.compare_digest(
        supplied[0].encode("utf-8"), expected.encode("ascii")
    ):
        raise HTTPException(401, "Unauthorized.")


def require_sales_dataset(request: Request) -> str | None:
    """Authorize a personal dataset using only its unguessable bearer credential."""
    supplied = request.headers.getlist("X-Sales-Dataset")
    if not supplied:
        return None
    try:
        if len(supplied) != 1:
            raise DatasetUnavailable
        key = dataset_key(supplied[0])
        with database.get_engine().connect() as connection:
            sales_source(connection, key)
    except DatasetUnavailable:
        raise HTTPException(410, "The personal dataset has expired or is unavailable.") from None
    except (database.DatabaseConfigurationError, SQLAlchemyError):
        raise HTTPException(503, "Sales data is temporarily unavailable.") from None
    return key
