"""Environment settings for the deployed API."""

import os
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


def is_production() -> bool:
    return os.getenv("APP_ENV", "").strip().lower() == "production"


def cors_origins() -> list[str]:
    """Accept explicitly configured browser origins; default to none."""
    origins = []
    for value in os.getenv("CORS_ALLOWED_ORIGINS", "").split(","):
        origin = value.strip().rstrip("/")
        if not origin:
            continue
        try:
            parts = urlsplit(origin)
            parts.port  # Validate an optional explicit port.
        except ValueError:
            raise ValueError("CORS_ALLOWED_ORIGINS contains an invalid origin.") from None
        schemes = {"https"} if is_production() else {"http", "https"}
        if (
            parts.scheme not in schemes or not parts.hostname or "*" in origin
            or parts.username is not None or parts.password is not None
            or parts.path or "?" in origin or "#" in origin
            or any(character.isspace() for character in origin)
        ):
            raise ValueError("CORS_ALLOWED_ORIGINS must contain exact browser origins.")
        origins.append(origin)
    return origins


def configure_cors(app: FastAPI) -> None:
    """Enable only the explicitly requested browser cross-origin access."""
    origins = cors_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
