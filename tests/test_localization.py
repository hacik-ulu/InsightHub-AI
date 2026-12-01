"""Verify localized display values and user-facing errors."""

from decimal import Decimal
from unittest.mock import Mock

import pytest
import requests

from frontend import api_client
from frontend.ai_analyst import _display_answer
from frontend.api_client import AnalystReply
from localization import Language, distinct_labels, format_analysis_answer, format_currency, format_number, format_percent


@pytest.mark.parametrize(
    ("language", "currency", "quantity", "share"),
    [
        ("en", "₺505,764.50", "2,285", "23.59%"),
        ("tr", "505.764,50 ₺", "2.285", "%23,59"),
    ],
)
def test_numbers_use_the_selected_locale(
    language: Language, currency: str, quantity: str, share: str,
) -> None:
    assert format_currency(Decimal("505764.50"), language) == currency
    assert format_number(2285, language) == quantity
    assert format_percent("23.59", language) == share


def test_display_formatting_keeps_decimal_precision_until_rounding() -> None:
    amount = Decimal("123456789012345678.125")
    assert format_currency(amount, "en") == "₺123,456,789,012,345,678.13"
    assert amount == Decimal("123456789012345678.125")
    assert distinct_labels("category", ["Apparel", "Giyim"], "tr") == ["Apparel", "Giyim"]


@pytest.mark.parametrize(
    ("status", "detail", "retry_after", "expected"),
    [
        (401, "Unauthorized.", "", "API erişimi reddedildi."),
        (429, "Too many requests.", "12", "12 saniye sonra tekrar deneyin."),
        (503, "Sales data is temporarily unavailable.", "", "Satış verilerine geçici olarak erişilemiyor."),
        (422, "This question is not supported. Ask about revenue, best-selling products, or sales trends.",
         "", "Bu soru desteklenmiyor."),
    ],
)
def test_analyst_client_localizes_http_errors(
    monkeypatch: pytest.MonkeyPatch, status: int, detail: str, retry_after: str, expected: str,
) -> None:
    response = Mock(status_code=status, headers={"Retry-After": retry_after})
    response.json.return_value = {"detail": detail}
    post = Mock(return_value=response)
    monkeypatch.setattr("requests.post", post)
    with pytest.raises(api_client.AnalystRequestError) as error:
        api_client.ask_sales_question("What was total revenue?", "tr")
    assert expected in str(error.value)
    assert post.call_args.kwargs["json"]["language"] == "tr"


def test_connection_and_upload_errors_use_selected_language(monkeypatch: pytest.MonkeyPatch) -> None:
    post = Mock(side_effect=requests.ConnectionError("private detail"))
    monkeypatch.setattr("requests.post", post)
    with pytest.raises(api_client.AnalystRequestError, match="API’ye bağlanılamadı"):
        api_client.ask_sales_question("What was total revenue?", "tr")

    post.side_effect = None
    post.return_value.status_code = 422
    post.return_value.json.return_value = {"detail": "Missing required columns: region"}
    with pytest.raises(api_client.UploadError, match=r"Eksik zorunlu sütunlar: Bölge \(region\)"):
        api_client.upload_sales_csv("sales.csv", b"invalid", "tr")


def test_legacy_comparison_payload_does_not_replace_authoritative_answer() -> None:
    reply: AnalystReply = {
        "question": "Compare revenue in two regions", "answer": "Fark: 25,00 ₺.",
        "analysis": {
            "plan": {"operation": "group_comparison", "metric": "revenue", "group_by": "region"},
            "status": "ok", "currency": "TRY", "truncated": False,
            "rows": [{"region": "A", "revenue": "50.00"}, {"region": "B", "revenue": "25.00"}],
        },
    }
    assert _display_answer(reply, "tr", "tr") == reply["answer"]
    assert _display_answer(reply, "en", "tr") == reply["answer"]

    reply["analysis"]["comparison"] = {"difference": "-25.00", "direction": "decrease"}
    assert "Difference: ₺25.00." in _display_answer(reply, "en", "tr")


def test_legacy_missing_data_has_an_explanation_during_a_mixed_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = Mock(status_code=422, headers={"X-Analysis-Outcome": "missing_data"})
    response.json.return_value = {"detail": "Unrecognized error from an older backend"}
    monkeypatch.setattr("requests.post", Mock(return_value=response))
    with pytest.raises(api_client.AnalystRequestError) as exc:
        api_client.ask_sales_question("What was net profit?", "tr")
    assert exc.value.outcome == "missing_data"
    assert str(exc.value) == "Bu analiz için gereken veriler mevcut değil."


@pytest.mark.parametrize("language", ["tr", "en"])
def test_zero_baseline_preserves_financial_difference_without_percentage(language: Language) -> None:
    answer = format_analysis_answer(
        {"operation": "percentage_change", "metric": "revenue"},
        [{"period": "2024", "revenue": "0.00"}, {"period": "2025", "revenue": "1.55"}],
        language, comparison={"difference": "1.55", "direction": "increase", "zero_baseline": True},
    )
    assert ("Fark: 1,55 ₺." if language == "tr" else "Difference: ₺1.55.") in answer
    assert ("Başlangıç değeri sıfır" if language == "tr" else "baseline is zero") in answer
    assert "%" not in answer
