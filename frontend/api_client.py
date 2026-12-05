"""HTTP client for the InsightHub AI frontend."""

import os
from collections.abc import Mapping
from ipaddress import ip_address
from typing import Literal, NotRequired, TypedDict, cast
from urllib.parse import urlsplit

import requests

from conversation import SALES_READ_TIMEOUT_SECONDS, SalesConversation
from localization import (
    DEFAULT_LANGUAGE, GEMINI_TEMPORARY_NOTICE, Language, format_number, intent_message, localize_api_detail, translate,
)

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
HEALTH_TIMEOUT_SECONDS = 2.0
UPLOAD_TIMEOUT_SECONDS = (2.0, 30.0)
ASK_TIMEOUT_SECONDS = (2.0, 30.0)
SALES_TIMEOUT_SECONDS = (2.0, SALES_READ_TIMEOUT_SECONDS)
CONTEXTUAL_KNOWLEDGE_TIMEOUT_SECONDS = (2.0, 40.0)
SYSTEM_UNAVAILABLE = "The system is temporarily unavailable. Please try again later."
RETRY_CONNECTION = "Could not reach the system. Check your connection and try again."
GATEWAY_FAILURES = {502, 503, 504}
GEMINI_TEMPORARY_CODES = {
    "provider_quota", "provider_unavailable", "provider_timeout", "provider_upstream_timeout",
    "provider_connect_timeout", "provider_connect_error", "provider_network_error",
}


Money = float | str
RevenueRow = dict[str, Money]


class SalesAnalytics(TypedDict):
    currency: str
    total_revenue: Money
    total_orders: int
    units_sold: int
    average_order_value: Money
    monthly_revenue: list[RevenueRow]
    revenue_by_category: list[RevenueRow]
    revenue_by_region: list[RevenueRow]
    top_products: list[RevenueRow]


class UploadReport(TypedDict):
    total_records: int
    valid_records: int
    invalid_records: int
    errors: list[dict[str, object]]
    preview: list[dict[str, object]]
    analytics: NotRequired[SalesAnalytics]
    dataset_token: NotRequired[str]
    dataset_expires_at: NotRequired[int]


class UploadError(Exception):
    """An upload failure with a message suitable for the interface."""


class DatasetExpired(UploadError):
    """A personal dataset can no longer be read or replaced."""


DATASET_EXPIRED = "The personal dataset has expired or is unavailable."


class ChatRequestError(Exception):
    """An assistant request failure safe to show in the interface."""

    def __init__(self, message: str, *, outcome: str | None = None) -> None:
        super().__init__(message)
        self.outcome = outcome


class AnalystRequestError(ChatRequestError):
    """An AI Analyst request failure."""

    def __init__(
        self, message: str, *, outcome: str | None = None, code: str | None = None,
        stage: str | None = None, path: str | None = None,
    ) -> None:
        super().__init__(message, outcome=outcome)
        self.code = code
        self.stage = stage
        self.path = path

class APIConfigurationError(ValueError):
    """The deployed frontend has no usable backend URL."""


class AnalystResult(TypedDict):
    plan: NotRequired[Mapping[str, object]]
    status: Literal["ok", "no_data"]
    currency: str
    rows: list[dict[str, str]]
    truncated: bool
    outcome: NotRequired[str]
    comparison: NotRequired[Mapping[str, object]]
    changes: NotRequired[Mapping[str, Mapping[str, object]]]
    anomaly_status: NotRequired[str]
    evidence: NotRequired[Mapping[str, object]]


class AnalystReply(TypedDict):
    question: str
    answer: str
    analysis: AnalystResult
    additional_analyses: NotRequired[list[AnalystResult]]
    conversation_token: NotRequired[str]
    clarification: NotRequired["SalesClarification"]


class SalesClarification(TypedDict):
    reason: str
    options: list[str]


class KnowledgeSource(TypedDict):
    document: str
    title: str
    excerpt: str


class KnowledgeReply(TypedDict):
    status: Literal["answered", "insufficient_information"]
    answer: str
    sources: list[KnowledgeSource]


class KnowledgeRequestError(ChatRequestError):
    """A Knowledge Assistant failure safe to display."""


def _is_production() -> bool:
    return os.getenv("APP_ENV", "").strip().lower() == "production"


def _api_base_url() -> str:
    base_url = os.getenv("API_BASE_URL", "").strip().rstrip("/")
    if not _is_production():
        return base_url or DEFAULT_API_BASE_URL

    try:
        parsed = urlsplit(base_url)
        _ = parsed.port
        host = (parsed.hostname or "").rstrip(".").lower()
        local = host == "localhost" or host.endswith(".localhost")
        if host:
            try:
                address = ip_address(host)
                local = address.is_loopback or address.is_unspecified or local
                if getattr(address, "ipv4_mapped", None):
                    local = local or address.ipv4_mapped.is_loopback
            except ValueError:
                pass
        if (
            parsed.scheme == "https" and host and not local
            and parsed.username is None and parsed.password is None
            and "?" not in base_url and "#" not in base_url
            and not any(character.isspace() for character in base_url)
        ):
            return base_url
    except ValueError:
        pass
    raise APIConfigurationError("Set API_BASE_URL to the deployed backend HTTPS URL.")


def _with_cold_start_hint(message: str, language: Language) -> str:
    if _is_production():
        hint = translate("The system may still be getting ready. Wait a moment, then try again.", language)
        return f"{message} {hint}"
    return message


def _unavailable(response: requests.Response, language: Language, message: str = SYSTEM_UNAVAILABLE) -> str:
    notice = translate(message, language)
    content_type = response.headers.get("Content-Type")
    if response.status_code in GATEWAY_FAILURES and not (
        isinstance(content_type, str) and "json" in content_type.lower()
    ):
        return _with_cold_start_hint(notice, language)
    return notice


def _app_access_headers() -> dict[str, str]:
    key = os.getenv("APP_ACCESS_KEY", "")
    if not key or any(not "!" <= character <= "~" for character in key):
        raise APIConfigurationError("API access is not configured on the frontend.")
    return {"X-App-Key": key}


def is_backend_online() -> bool:
    """Return whether the backend reports a healthy status."""
    try:
        response = requests.get(
            f"{_api_base_url()}/health",
            timeout=HEALTH_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        if response.status_code != 200:
            return False
        payload = response.json()
    except (requests.RequestException, APIConfigurationError):
        return False

    return isinstance(payload, dict) and payload.get("status") == "ok"


def _sales_headers(dataset_token: str | None) -> dict[str, str]:
    headers = _app_access_headers()
    if dataset_token is not None:
        headers["X-Sales-Dataset"] = dataset_token
    return headers


def delete_sales_dataset(dataset_token: str, language: Language) -> None:
    """Return to demo data only after the backend confirms the dataset is gone."""
    try:
        response = requests.delete(
            f"{_api_base_url()}/sales/dataset", headers=_sales_headers(dataset_token),
            timeout=SALES_TIMEOUT_SECONDS, allow_redirects=False,
        )
    except APIConfigurationError:
        raise UploadError(translate(SYSTEM_UNAVAILABLE, language)) from None
    except requests.Timeout:
        raise UploadError(_with_cold_start_hint(translate(RETRY_CONNECTION, language), language)) from None
    except requests.RequestException:
        raise UploadError(translate(RETRY_CONNECTION, language)) from None
    if response.status_code not in {204, 410}:
        raise UploadError(_unavailable(response, language))


def fetch_sales_analytics(language: Language, *, dataset_token: str | None = None) -> SalesAnalytics | None:
    """Load only persisted aggregates through the protected backend."""
    try:
        response = requests.get(
            f"{_api_base_url()}/sales/analytics", headers=_sales_headers(dataset_token),
            timeout=SALES_TIMEOUT_SECONDS, allow_redirects=False,
        )
    except APIConfigurationError:
        raise UploadError(translate(SYSTEM_UNAVAILABLE, language)) from None
    except requests.Timeout:
        raise UploadError(_with_cold_start_hint(translate(RETRY_CONNECTION, language), language)) from None
    except requests.RequestException:
        raise UploadError(translate(RETRY_CONNECTION, language)) from None
    if response.status_code == 410:
        raise DatasetExpired(translate(DATASET_EXPIRED, language))
    if response.status_code != 200:
        raise UploadError(_unavailable(response, language))
    try:
        payload = response.json()
    except (ValueError, requests.RequestException):
        raise UploadError(translate(SYSTEM_UNAVAILABLE, language)) from None
    if payload is None:
        return None
    if not isinstance(payload, dict) or not all(key in payload for key in SalesAnalytics.__annotations__):
        raise UploadError(translate(SYSTEM_UNAVAILABLE, language))
    return cast(SalesAnalytics, payload)


def upload_sales_csv(
    filename: str, content: bytes, language: Language = DEFAULT_LANGUAGE,
    *, dataset_token: str | None = None,
) -> UploadReport:
    """Upload a CSV and return the backend's validation report and preview."""
    try:
        response = requests.post(
            f"{_api_base_url()}/upload",
            files={"file": (filename, content, "text/csv")},
            headers=_sales_headers(dataset_token),
            timeout=UPLOAD_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except APIConfigurationError:
        raise UploadError(translate(SYSTEM_UNAVAILABLE, language)) from None
    except requests.Timeout:
        raise UploadError(_with_cold_start_hint(
            translate("The upload timed out. Please try again.", language), language,
        )) from None
    except requests.RequestException:
        raise UploadError(translate(RETRY_CONNECTION, language)) from None

    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError:
        payload = None

    if response.status_code != 200:
        if response.status_code == 410:
            raise DatasetExpired(translate(DATASET_EXPIRED, language))
        unavailable = response.status_code >= 500
        fallback = _unavailable(response, language) if unavailable else translate(
            "We couldn't process your file. Check the file and try again.", language,
        )
        if response.status_code == 401:
            raise UploadError(translate("API access was denied. Check the application configuration.", language))
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if response.status_code in {400, 413, 415, 422, 503} and isinstance(detail, str):
            raise UploadError(localize_api_detail(detail, language, fallback))
        raise UploadError(fallback)

    if isinstance(payload, dict):
        has_counts = all(
            type(payload.get(key)) is int
            for key in ("total_records", "valid_records", "invalid_records")
        )
        has_tables = all(
            isinstance(payload.get(key), list)
            and all(isinstance(row, dict) for row in payload[key])
            for key in ("errors", "preview")
        )
        if has_counts and has_tables:
            return cast(UploadReport, payload)

    raise UploadError(translate("The backend returned an unexpected analysis response.", language))


def ask_sales_question(
    question: str, language: Language | None = None, *, context: list[str] | None = None,
    conversation: SalesConversation | None = None,
    dataset_token: str | None = None,
) -> AnalystReply:
    """Submit a sales question to FastAPI and return its grounded answer."""
    display_language = language or DEFAULT_LANGUAGE
    body: dict[str, object] = {"question": question}
    if language is not None:
        body["language"] = language
    if conversation is not None:
        body["conversation"] = conversation.model_dump(mode="json", exclude_none=True)
    elif context:
        body["context"] = context
    try:
        response = requests.post(
            f"{_api_base_url()}/ai/ask",
            json=body,
            headers=_sales_headers(dataset_token),
            timeout=SALES_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except APIConfigurationError:
        raise AnalystRequestError(translate(SYSTEM_UNAVAILABLE, display_language)) from None
    except requests.Timeout:
        raise AnalystRequestError(_with_cold_start_hint(
            translate("The request timed out. Please try again.", display_language), display_language,
        ), outcome="temporary_service_error", code="frontend_timeout", stage="transport") from None
    except requests.RequestException:
        raise AnalystRequestError(
            translate(RETRY_CONNECTION, display_language),
            outcome="temporary_service_error", code="backend_unreachable", stage="transport",
        ) from None

    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError:
        payload = None

    if response.status_code != 200:
        if response.status_code == 410:
            raise AnalystRequestError(translate(DATASET_EXPIRED, display_language), code="dataset_expired")
        diagnostics = {
            "code": response.headers.get("X-Analysis-Code"),
            "stage": response.headers.get("X-Analysis-Stage"),
            "path": response.headers.get("X-Analysis-Path"),
        }
        unavailable = response.status_code >= 500
        fallback = _unavailable(response, display_language) if unavailable else translate(
            "We couldn't answer your question. Please try again.", display_language,
        )
        if response.status_code == 401:
            raise AnalystRequestError(translate(
                "API access was denied. Check the application configuration.", display_language,
            ), **diagnostics)
        if response.status_code == 429:
            seconds = response.headers.get("Retry-After", "")
            if seconds.isascii() and seconds.isdecimal() and len(seconds) <= 6:
                raise AnalystRequestError(translate(
                    "Too many AI requests. Try again in {seconds} seconds.", display_language,
                    seconds=format_number(seconds, display_language),
                ), **diagnostics)
            raise AnalystRequestError(
                translate("Too many AI requests. Try again shortly.", display_language), **diagnostics,
            )
        if response.status_code in GATEWAY_FAILURES and diagnostics["code"] in GEMINI_TEMPORARY_CODES:
            raise AnalystRequestError(
                translate(GEMINI_TEMPORARY_NOTICE, display_language),
                outcome=response.headers.get("X-Analysis-Outcome") or "temporary_service_error",
                **diagnostics,
            )
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if response.status_code == 422 and isinstance(detail, list):
            raise AnalystRequestError(translate(
                "Enter a valid sales question of up to 500 characters and choose English or Turkish.",
                display_language,
            ), outcome="invalid_request", **diagnostics)
        if response.status_code in {422, 502, 503, 504} and isinstance(detail, str):
            outcome = response.headers.get("X-Analysis-Outcome")
            if not outcome:
                outcome = "unsupported" if response.status_code == 422 else "temporary_service_error"
            if outcome == "missing_data":
                fallback = translate("The data needed for this analysis is unavailable.", display_language)
            elif outcome == "unsupported":
                fallback = intent_message(None, display_language)
            raise AnalystRequestError(
                localize_api_detail(detail, display_language, fallback), outcome=outcome, **diagnostics,
            )
        if unavailable:
            raise AnalystRequestError(fallback, outcome="temporary_service_error", **diagnostics)
        raise AnalystRequestError(fallback, **diagnostics)

    if isinstance(payload, dict) and isinstance(payload.get("answer"), str):
        analysis = payload.get("analysis")
        if (
            isinstance(analysis, dict)
            and analysis.get("status") in ("ok", "no_data")
            and isinstance(analysis.get("rows"), list)
            and all(isinstance(row, dict) for row in analysis["rows"])
        ):
            return cast(AnalystReply, payload)
    raise AnalystRequestError(translate("The backend returned an unexpected answer.", display_language))


def ask_knowledge_question(
    question: str, language: Language, *, context: list[str] | None = None,
) -> KnowledgeReply:
    """Submit a policy question through the authenticated backend."""
    unavailable = "The Knowledge Assistant is temporarily unavailable. Please try again later."
    body: dict[str, str | list[str]] = {"question": question, "language": language}
    if context:
        body["context"] = context
    try:
        response = requests.post(
            f"{_api_base_url()}/knowledge/ask",
            json=body,
            headers=_app_access_headers(),
            timeout=CONTEXTUAL_KNOWLEDGE_TIMEOUT_SECONDS if context else ASK_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
        if response.status_code == 401:
            raise KnowledgeRequestError(translate(
                "API access was denied. Check the application configuration.", language,
            ))
        if response.status_code == 429:
            seconds = response.headers.get("Retry-After", "")
            if seconds.isascii() and seconds.isdecimal() and len(seconds) <= 6:
                raise KnowledgeRequestError(translate(
                    "Too many AI requests. Try again in {seconds} seconds.", language,
                    seconds=format_number(seconds, language),
                ))
            raise KnowledgeRequestError(translate("Too many AI requests. Try again shortly.", language))
        if response.status_code != 200:
            if response.status_code == 504:
                # The Knowledge API reserves this JSON error for its provider
                # timeout. Its 502/503 responses have multiple possible causes.
                try:
                    error = response.json()
                except requests.exceptions.JSONDecodeError:
                    error = None
                if isinstance(error, dict) and error.get("detail") == "The Knowledge Assistant is temporarily unavailable.":
                    raise KnowledgeRequestError(translate(GEMINI_TEMPORARY_NOTICE, language))
            raise KnowledgeRequestError(_unavailable(response, language, unavailable))
        payload = response.json()
    except APIConfigurationError:
        raise KnowledgeRequestError(translate(SYSTEM_UNAVAILABLE, language)) from None
    except requests.Timeout:
        raise KnowledgeRequestError(_with_cold_start_hint(
            translate("The request timed out. Please try again.", language), language,
        )) from None
    except requests.RequestException:
        raise KnowledgeRequestError(translate(RETRY_CONNECTION, language)) from None

    if (
        isinstance(payload, dict)
        and payload.get("status") in ("answered", "insufficient_information")
        and isinstance(payload.get("answer"), str)
        and isinstance(payload.get("sources"), list)
        and all(
            isinstance(source, dict)
            and all(isinstance(source.get(field), str) for field in ("document", "title", "excerpt"))
            for source in payload["sources"]
        )
    ):
        return cast(KnowledgeReply, payload)
    raise KnowledgeRequestError(translate("The backend returned an unexpected answer.", language))
