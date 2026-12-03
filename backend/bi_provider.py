"""Gemini transport and response diagnostics for BI planning."""

from enum import Enum
from hashlib import sha256
from json import dumps
from time import monotonic
from typing import Literal

import httpx2
from google.genai import Client, errors, types

from .analysis_runtime import (
    GEMINI_TIMEOUT_MS, PROVIDER_SECONDS, AnalysisDeadline, analysis_request_id,
    logger, measure_phase, phase_timeout,
)

ProviderPhase = Literal["gemini", "retry", "repair"]
# The Gemini endpoint rejects shorter server deadlines. Keep the SDK's local
# I/O timeout separate so a retry or repair still fits the remaining budget.
SERVER_TIMEOUT_SECONDS = "10"
TIMEOUT = "The AI service timed out. Try again."
UNAVAILABLE = "The AI service is temporarily unavailable. Try again later."
INVALID_RESPONSE = "The AI service could not analyze the question."
_TRANSPORT_PHASES = {
    "connect_tcp": "connect", "start_tls": "tls",
    "send_request_headers": "send", "send_request_body": "send",
    "receive_response_headers": "response_headers", "receive_response_body": "response_body",
}
_BLOCKED_FINISHES = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT",
}


class ProviderFailure(Exception):
    def __init__(
        self, code: str, message: str = INVALID_RESPONSE, *, status: int = 502,
        retryable: bool = False, upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retryable = retryable
        self.upstream_status = upstream_status


def _api_failure(error: errors.APIError) -> ProviderFailure:
    status = error.code
    if status == 400:
        # Read the provider diagnostic locally. Only the fixed reason code can leave this layer.
        code = "provider_schema_limit" if "too many states" in (error.message or "").lower() else "provider_invalid_request"
        return ProviderFailure(code, upstream_status=status)
    if status in {401, 403}:
        return ProviderFailure("provider_access_denied", UNAVAILABLE, upstream_status=status)
    if status == 404:
        return ProviderFailure("provider_model_unavailable", UNAVAILABLE, upstream_status=status)
    if status == 429:
        return ProviderFailure(
            "provider_quota", "The AI service is at its usage limit. Try again later.",
            status=503, upstream_status=status,
        )
    if status in {408, 504}:
        return ProviderFailure("provider_upstream_timeout", TIMEOUT, status=504, upstream_status=status)
    if status in {500, 502, 503}:
        return ProviderFailure("provider_unavailable", UNAVAILABLE, retryable=True, upstream_status=status)
    return ProviderFailure("provider_error", upstream_status=status)


def _enum_value(value: object, enum_type: type[Enum]) -> str | None:
    value = getattr(value, "value", value)
    if isinstance(value, str) and value in {member.value for member in enum_type}:
        return value
    return None


class ProviderCall:
    """Observe one client's transport without logging requests or response content."""

    def __init__(self) -> None:
        self.transport_phase = "unobserved"

    def attach_trace(self, request: httpx2.Request) -> None:
        request.extensions["trace"] = self.trace

    def trace(self, event: str, _info: dict) -> None:
        parts = event.rsplit(".", 2)
        if len(parts) == 3:
            self.transport_phase = _TRANSPORT_PHASES.get(parts[1], self.transport_phase)

    def generate(
        self, client: Client, *, model: str, contents: str, config: types.GenerateContentConfig,
        phase: ProviderPhase, timeout_ms: int,
    ) -> str:
        self.transport_phase = "unobserved"
        started = monotonic()
        finish = block = usage = candidate_count = exception = upstream_status = None
        code = "ok"
        schema_id = sha256(dumps(config.response_json_schema, sort_keys=True).encode()).hexdigest()[:12]
        request_config = config.model_copy(update={"http_options": types.HttpOptions(
            timeout=timeout_ms, headers={"X-Server-Timeout": SERVER_TIMEOUT_SECONDS},
            retry_options=types.HttpRetryOptions(attempts=1),
        )})
        try:
            with measure_phase(phase):
                try:
                    response = client.models.generate_content(model=model, contents=contents, config=request_config)
                except errors.APIError as error:
                    exception = type(error).__name__
                    raise _api_failure(error) from None
                except httpx2.ConnectTimeout as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_connect_timeout", TIMEOUT, status=504) from None
                except (httpx2.TimeoutException, TimeoutError) as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_timeout", TIMEOUT, status=504) from None
                except httpx2.ConnectError as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_connect_error", UNAVAILABLE, retryable=True) from None
                except httpx2.NetworkError as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_network_error", UNAVAILABLE) from None
                except (httpx2.HTTPError, ValueError) as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_protocol_error") from None
                candidates = getattr(response, "candidates", None)
                candidate_count = len(candidates) if isinstance(candidates, list) else None
                usage = getattr(response, "usage_metadata", None)
                feedback = getattr(response, "prompt_feedback", None)
                block = _enum_value(getattr(feedback, "block_reason", None), types.BlockedReason)
                if isinstance(candidates, list) and candidates:
                    finish = _enum_value(candidates[0].finish_reason, types.FinishReason)
                if finish == "MAX_TOKENS":
                    raise ProviderFailure("provider_truncated_response")
                if finish in _BLOCKED_FINISHES or (block and block != "BLOCKED_REASON_UNSPECIFIED"):
                    raise ProviderFailure("provider_blocked_response")
                if finish not in {None, "STOP", "FINISH_REASON_UNSPECIFIED"}:
                    raise ProviderFailure("provider_incomplete_response")
                try:
                    text = response.text
                except ValueError as error:
                    exception = type(error).__name__
                    raise ProviderFailure("provider_protocol_error", upstream_status=200) from None
                if not isinstance(text, str) or not text.strip():
                    raise ProviderFailure("provider_empty_response")
            phase_timeout(phase, GEMINI_TIMEOUT_MS)
            upstream_status = 200
            return text
        except ProviderFailure as error:
            code = error.code
            upstream_status = error.upstream_status if exception else 200
            raise
        except AnalysisDeadline:
            code = "provider_deadline_exhausted"
            upstream_status = 200
            raise
        finally:
            try:
                remaining_ms = phase_timeout(phase, PROVIDER_SECONDS * 1000)
            except AnalysisDeadline:
                remaining_ms = 0
            logger.info(
                "bi_provider request_id=%s phase=%s code=%s upstream_status=%s exception=%s transport_phase=%s "
                "model=%s schema=%s candidates=%s finish=%s block=%s input_tokens=%s output_tokens=%s "
                "thought_tokens=%s timeout_ms=%d elapsed_ms=%.1f remaining_ms=%d",
                analysis_request_id(), phase, code, upstream_status, exception, self.transport_phase, model, schema_id,
                candidate_count, finish, block, _tokens(usage, "prompt_token_count"),
                _tokens(usage, "candidates_token_count"), _tokens(usage, "thoughts_token_count"),
                timeout_ms, (monotonic() - started) * 1000, remaining_ms,
            )


def _tokens(usage: object, field: str) -> int | None:
    value = getattr(usage, field, None)
    return value if type(value) is int else None
