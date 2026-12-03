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
    with pytest.raises(api_client.AnalystRequestError, match="Sisteme ulaşılamadı"):
        api_client.ask_sales_question("What was total revenue?", "tr")

    post.side_effect = None
    post.return_value.status_code = 422
    post.return_value.json.return_value = {"detail": "Missing required columns: region"}
    with pytest.raises(api_client.UploadError, match=r"Eksik zorunlu sütunlar: Bölge \(region\)"):
        api_client.upload_sales_csv("sales.csv", b"invalid", "tr")


@pytest.mark.parametrize(("language", "message"), [
    ("en", "The system is temporarily unavailable."),
    ("tr", "Sistem geçici olarak kullanılamıyor."),
])
def test_unknown_api_details_are_hidden_on_sales_and_upload(monkeypatch, language, message):
    response = Mock(status_code=503, headers={"Content-Type": "application/json"})
    response.json.return_value = {"detail": "RuntimeError: private upstream HTTP 503"}
    monkeypatch.setattr("requests.post", Mock(return_value=response))
    for request, error_type in (
        (lambda: api_client.ask_sales_question("Revenue?", language), api_client.AnalystRequestError),
        (lambda: api_client.upload_sales_csv("sales.csv", b"data", language), api_client.UploadError),
    ):
        with pytest.raises(error_type) as failure:
            request()
        assert message in str(failure.value)
        assert "RuntimeError" not in str(failure.value)
        assert "503" not in str(failure.value)


def test_sales_client_distinguishes_database_timeout_from_transport_timeout(monkeypatch):
    response = Mock(status_code=504, headers={
        "X-Analysis-Code": "database_timeout", "X-Analysis-Stage": "db",
    })
    response.json.return_value = {"detail": "The sales database timed out. Try again."}
    post = Mock(side_effect=[response, requests.ReadTimeout("private details")])
    monkeypatch.setattr("requests.post", post)
    with pytest.raises(api_client.AnalystRequestError) as database_error:
        api_client.ask_sales_question("Revenue?", "tr")
    assert database_error.value.code == "database_timeout"
    assert database_error.value.stage == "db"
    assert "veritabanı zaman aşımına uğradı" in str(database_error.value)
    with pytest.raises(api_client.AnalystRequestError) as transport_error:
        api_client.ask_sales_question("Revenue?", "tr")
    assert transport_error.value.code == "frontend_timeout"
    assert transport_error.value.stage == "transport"
    assert post.call_args.kwargs["timeout"] == (2.0, 30)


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
    assert _display_answer(reply, "en", "tr") == "A earned ₺25.00 more in revenue than B."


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
def test_zero_baseline_explains_why_percentage_is_unavailable(language: Language) -> None:
    answer = format_analysis_answer(
        {"operation": "percentage_change", "metric": "revenue"},
        [{"period": "2024", "revenue": "0.00"}, {"period": "2025", "revenue": "1.55"}],
        language, comparison={"difference": "1.55", "direction": "increase", "zero_baseline": True},
    )
    assert ("sıfırdan başladığı" if language == "tr" else "2024 started at zero") in answer
    assert "%" not in answer


@pytest.mark.parametrize(
    ("difference", "direction", "language", "expected"),
    [
        ("65528.70", "increase", "en", "Marmara earned ₺65,528.70 more in revenue than Aegean."),
        ("-65528.70", "decrease", "tr", "Ege, Marmara ile karşılaştırıldığında 65.528,70 ₺ daha fazla ciro elde etti."),
        ("0.00", "unchanged", "en", "Aegean and Marmara had the same total revenue."),
        ("0.00", "unchanged", "tr", "Ege ve Marmara için toplam ciro aynıydı."),
    ],
)
def test_group_comparison_uses_direction_without_repeating_table_values(
    difference: str, direction: str, language: Language, expected: str,
) -> None:
    rows = [{"region": "Aegean", "revenue": "283259.00"}, {"region": "Marmara", "revenue": "283259.00"}]
    if direction != "unchanged":
        higher_index = 1 if direction == "increase" else 0
        rows[higher_index]["revenue"] = "348787.70"
    summary: dict[str, object] = {"difference": difference, "direction": direction}
    answer = format_analysis_answer(
        {"operation": "group_comparison", "group_by": "region", "metric": "revenue"},
        rows, language, comparison=summary,
    )
    assert answer == expected
    assert summary["difference"] == difference


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "Total revenue was unchanged in February compared with January."),
        ("tr", "Şubat ayında toplam ciro, Ocak ayına göre değişmedi."),
    ],
)
def test_unchanged_period_uses_plain_language(language: Language, expected: str) -> None:
    answer = format_analysis_answer(
        {"operation": "percentage_change", "metric": "revenue"},
        [{"period": "month:1", "revenue": "50.00"}, {"period": "month:2", "revenue": "50.00"}],
        language, comparison={"difference": "0.00", "percentage_change": "0.00", "direction": "unchanged"},
    )
    assert answer == expected


def test_missing_comparison_names_missing_period_without_implying_zero() -> None:
    answer = format_analysis_answer(
        {"operation": "percentage_change", "metric": "revenue"},
        [{"period": "month:1", "revenue": "50.00"}],
        "tr", outcome="missing_data", comparison={"missing": ["month:2"]},
    )
    assert answer == "Şubat (kayıtlı tüm yıllar) için satış kaydı bulunmadığından karşılaştırma tamamlanamadı."
