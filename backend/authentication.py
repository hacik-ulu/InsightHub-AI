"""Shared server-to-server authentication for protected API endpoints."""

import hmac
import os

from fastapi import HTTPException, Request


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
