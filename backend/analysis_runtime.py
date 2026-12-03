"""Request-local BI timing and execution deadlines."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from sqlalchemy import Select
from sqlalchemy.engine import Connection, CursorResult

from conversation import SALES_READ_TIMEOUT_SECONDS

logger = logging.getLogger("uvicorn.error.insighthub.bi")

GEMINI_TIMEOUT_MS = 10_000
REPAIR_MIN_MS = 2_500
DB_STATEMENT_TIMEOUT_MS = 5_000
REQUEST_SECONDS = SALES_READ_TIMEOUT_SECONDS - 2
# Leave time for the existing pool checkout, database connect and useful SQL.
PROVIDER_SECONDS = REQUEST_SECONDS - 13

Phase = Literal["gemini", "retry", "repair", "db"]
REQUEST_FIELDS = {"body", "question", "language", "context", "conversation", "session_id", "token"}


class AnalysisDeadline(TimeoutError):
    def __init__(self, phase: Phase) -> None:
        self.phase = phase


@dataclass
class AnalysisTiming:
    started: float = field(default_factory=lambda: monotonic())
    durations: dict[Phase, float] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid4().hex)

    def remaining_ms(self, phase: Phase, maximum: int, *, minimum: int = 1) -> int:
        seconds = REQUEST_SECONDS if phase == "db" else PROVIDER_SECONDS
        remaining = min(maximum, int((self.started + seconds - monotonic()) * 1000))
        if remaining < minimum:
            raise AnalysisDeadline(phase)
        return remaining


_timing: ContextVar[AnalysisTiming | None] = ContextVar("analysis_timing", default=None)


def analysis_request_id() -> str:
    timing = _timing.get()
    return timing.request_id if timing is not None else "unbound"


def phase_timeout(phase: Phase, maximum: int, *, minimum: int = 1) -> int:
    timing = _timing.get()
    return timing.remaining_ms(phase, maximum, minimum=minimum) if timing else maximum


@contextmanager
def measure_phase(phase: Phase) -> Iterator[None]:
    timing = _timing.get()
    started = monotonic()
    try:
        yield
    finally:
        if timing is not None:
            timing.durations[phase] = timing.durations.get(phase, 0.0) + monotonic() - started


def execute_analysis_select(connection: Connection, statement: Select) -> CursorResult:
    """Keep each SELECT within both the statement and remaining request budgets."""
    remaining = phase_timeout("db", DB_STATEMENT_TIMEOUT_MS)
    if connection.dialect.name == "postgresql":
        connection.exec_driver_sql(f"SET LOCAL statement_timeout = {remaining}")
    phase_timeout("db", DB_STATEMENT_TIMEOUT_MS)
    return connection.execute(statement)


class AnalystRoute(APIRoute):
    """Measure only BI requests, including dependency and validation failures."""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def timed(request: Request):
            timing = AnalysisTiming()
            token = _timing.set(timing)
            status = 500
            code = "internal_error"
            headers = None
            try:
                response = await original(request)
                status = response.status_code
                code = "ok"
                headers = response.headers
                return response
            except HTTPException as error:
                status = error.status_code
                headers = dict(error.headers or {})
                code = headers.get("X-Analysis-Code", {
                    401: "access_denied", 429: "request_rate_limit", 503: "access_configuration",
                }.get(status, "http_error"))
                headers["X-Analysis-Code"] = code
                if status == 429:
                    headers.setdefault("X-Analysis-Stage", "rate_limit")
                error.headers = headers
                raise
            except RequestValidationError as error:
                status = 422
                code = "invalid_request"
                problems = [{
                    "type": item["type"],
                    "loc": [part for part in item["loc"] if isinstance(part, int) or part in REQUEST_FIELDS],
                    "msg": "Invalid sales analysis request.",
                } for item in error.errors()[:4]]
                paths = problems[0]["loc"][1:] if problems else []
                response = JSONResponse(
                    {"detail": problems}, status_code=status, headers={
                        "X-Analysis-Code": code,
                        "X-Analysis-Stage": "format",
                        "X-Analysis-Path": ".".join(map(str, paths)) or "request",
                    },
                )
                headers = response.headers
                return response
            finally:
                gemini = timing.durations.get("gemini", 0.0) * 1000
                retry = timing.durations.get("retry", 0.0) * 1000
                repair = timing.durations.get("repair", 0.0) * 1000
                db = timing.durations.get("db", 0.0) * 1000
                total = (monotonic() - timing.started) * 1000
                if headers is not None:
                    headers["X-Analysis-Request-ID"] = timing.request_id
                    headers["Server-Timing"] = (
                        f"gemini;dur={gemini:.1f}, repair;dur={repair:.1f}, "
                        f"db;dur={db:.1f}, total;dur={total:.1f}"
                    )
                    if "retry" in timing.durations:
                        headers["Server-Timing"] += f", retry;dur={retry:.1f}"
                logger.info(
                    "bi_request request_id=%s status=%d code=%s gemini_ms=%.1f repair_ms=%.1f "
                    "db_ms=%.1f total_ms=%.1f retry_ms=%.1f",
                    timing.request_id, status, code, gemini, repair, db, total, retry,
                )
                _timing.reset(token)

        return timed
