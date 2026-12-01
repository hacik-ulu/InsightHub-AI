"""Shared English and Turkish presentation for the API and Streamlit."""

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Literal

Language = Literal["en", "tr"]
Number = int | float | str | Decimal
DEFAULT_LANGUAGE: Language = "en"
LANGUAGE_OPTIONS: dict[Language, str] = {"en": "English (EN)", "tr": "Türkçe (TR)"}

# English text is also the lookup key for existing API error details.
_TURKISH = {
    "Language": "Dil",
    "Business Intelligence": "İş Zekâsı",
    "Workspace": "Çalışma Alanı",
    "Backend: Online": "API: Çevrimiçi",
    "Backend: Offline": "API: Çevrimdışı",
    "Data Quality": "Veri Kalitesi",
    "Validate sales records before they enter your analytics.":
        "Satış kayıtlarını analize almadan önce doğrulayın.",
    "Upload sales data": "Satış verisi yükle",
    "Sales CSV": "Satış CSV dosyası",
    "Analyze Data": "Veriyi Analiz Et",
    "Analyzing sales data...": "Satış verileri analiz ediliyor...",
    "Total Records": "Toplam Kayıt",
    "Valid Records": "Geçerli Kayıt",
    "Invalid Records": "Geçersiz Kayıt",
    "Data Quality Score": "Veri Kalitesi Puanı",
    "Error Details ({count})": "Hata Ayrıntıları ({count})",
    "Cleaned Data Preview ({count})": "Temizlenmiş Veri Önizlemesi ({count})",
    "CSV row": "CSV satırı",
    "Field": "Alan",
    "Validation message": "Doğrulama mesajı",
    "No row errors reported.": "Satır hatası bulunmadı.",
    "No valid records to preview.": "Önizlenecek geçerli kayıt yok.",
    "Order ID": "Sipariş numarası",
    "Order date": "Sipariş tarihi",
    "Product": "Ürün",
    "Category": "Kategori",
    "Region": "Bölge",
    "Units": "Adet",
    "Unit price": "Birim fiyat",
    "Sales Analytics": "Satış Analizi",
    "Revenue and order performance across your analyzed sales.":
        "Analiz edilen satışların ciro ve sipariş performansını inceleyin.",
    "Upload and analyze a sales CSV in Data Quality to see sales analytics.":
        "Satış analizini görmek için Veri Kalitesi sayfasında bir satış CSV dosyası yükleyip analiz edin.",
    "Go to Data Quality": "Veri Kalitesi sayfasına git",
    "No valid sales records were found. Review the errors in Data Quality.":
        "Geçerli satış kaydı bulunamadı. Hataları Veri Kalitesi sayfasında inceleyin.",
    "Sales analytics are unavailable for this report. Reanalyze it in Data Quality.":
        "Bu rapor için satış analizi yok. Dosyayı Veri Kalitesi sayfasında tekrar analiz edin.",
    "Total Revenue": "Toplam Ciro",
    "Total Orders": "Toplam Sipariş",
    "Units Sold": "Satış Adedi",
    "Average Order Value": "Ortalama Sipariş Tutarı",
    "A revenue value exceeds the chart range. See the totals above.":
        "Bir ciro değeri grafik aralığını aşıyor. Yukarıdaki toplamları inceleyin.",
    "Monthly Revenue": "Aylık Ciro",
    "Revenue by Category": "Kategoriye Göre Ciro",
    "Revenue by Region": "Bölgeye Göre Ciro",
    "Top 5 Products": "Ciroya Göre İlk 5 Ürün",
    "Revenue": "Ciro",
    "Revenue (TRY)": "Ciro (TRY)",
    "AI Data Analyst": "Yapay Zekâ Veri Analisti",
    "Ask about saved sales in Turkish or English.": "Kayıtlı satışlar hakkında Türkçe veya İngilizce soru sorun.",
    "Sales question": "Satış sorusu",
    "Ask Analyst": "Analiste Sor",
    "Example questions": "Örnek sorular",
    "What was total revenue?": "Toplam ciro ne kadardı?",
    "What was total revenue in 2025?": "2025 yılında toplam ciro ne kadardı?",
    "Which product sold the most units?": "En çok satan ürün hangisiydi?",
    "Which are the top 3 categories by revenue?": "En çok ciro yapan ilk 3 kategori hangileri?",
    "What percentage of total revenue comes from Marmara?":
        "Marmara bölgesinin toplam cirodaki payı yüzde kaç?",
    "Enter a question to continue.": "Devam etmek için bir soru yazın.",
    "Analyzing your question…": "Sorunuz analiz ediliyor…",
    "Answer": "Yanıt",
    "Month": "Ay",
    "Share (%)": "Pay (%)",
    "Only 50 groups are shown. Add a filter to narrow the result.":
        "İlk 50 grup gösteriliyor. Sonuçları daraltmak için bir filtre ekleyin.",
    "No matching sales records were found.": "Eşleşen satış kaydı bulunamadı.",
    "Total revenue was {amount}.": "Toplam ciro {amount}.",
    "{product} was the best-selling product, with {units} units sold.":
        "En çok satan ürün {product}. Satış adedi {units}.",
    "Top {count} {groups} by {metric}: {labels}.":
        "{metric} göre ilk {count} {groups}: {labels}.",
    "Top {count} {groups} by revenue": "Ciroya göre ilk {count} {groups}",
    "{subject} accounted for {share} of total revenue.":
        "{subject} için toplam cirodaki pay {share}.",
    "The revenue breakdown is in the table below.": "Ciro dökümü aşağıdaki tabloda.",
    "categories": "kategori",
    "regions": "bölge",
    "revenue": "Ciroya",
    "units sold": "Satış adedine",
    "Required column is missing.": "Zorunlu sütun eksik.",
    "Value is missing or blank.": "Değer eksik veya boş.",
    "Expected a valid date in YYYY-MM-DD format.": "YYYY-MM-DD biçiminde geçerli bir tarih girin.",
    "Expected a positive integer.": "Pozitif bir tam sayı girin.",
    "Expected a positive finite number.": "Pozitif ve sonlu bir sayı girin.",
    "Order ID is duplicated.": "Sipariş numarası birden fazla kayıtta kullanılmış.",
    "Missing required columns: {columns}": "Eksik zorunlu sütunlar: {columns}",
    "Upload a CSV file.": "Bir CSV dosyası yükleyin.",
    "CSV file exceeds the 5 MiB limit.": "CSV dosyası 5 MiB sınırını aşıyor.",
    "CSV file is empty.": "CSV dosyası boş.",
    "CSV file contains no records.": "CSV dosyasında kayıt yok.",
    "Malformed CSV. Use UTF-8 and comma separators.": "CSV biçimi geçersiz. UTF-8 ve virgül ayırıcı kullanın.",
    "Sales records could not be saved. Try again later.": "Satış kayıtları kaydedilemedi. Daha sonra tekrar deneyin.",
    "Set API_BASE_URL to the deployed backend HTTPS URL.": "API_BASE_URL değerini yayımlanan API’nin HTTPS adresi olarak ayarlayın.",
    "API access is not configured on the frontend.": "Arayüzde API erişimi yapılandırılmamış.",
    "API access is not configured.": "API erişimi yapılandırılmamış.",
    "API access was denied. Check the application configuration.": "API erişimi reddedildi. Uygulama yapılandırmasını kontrol edin.",
    "The upload timed out.": "Dosya yükleme zaman aşımına uğradı.",
    "The request timed out.": "İstek zaman aşımına uğradı.",
    "Could not reach the backend.": "API’ye bağlanılamadı.",
    "The backend may be waking up. Wait a minute, then try again.":
        "API başlatılıyor olabilir. Bir dakika sonra tekrar deneyin.",
    "The backend is temporarily unavailable (HTTP {status}).": "API geçici olarak kullanılamıyor (HTTP {status}).",
    "The analysis failed (HTTP {status}).": "Analiz başarısız oldu (HTTP {status}).",
    "The AI request failed (HTTP {status}).": "Yapay zekâ isteği başarısız oldu (HTTP {status}).",
    "The backend returned an unexpected analysis response.": "API beklenmeyen bir analiz yanıtı döndürdü.",
    "The backend returned an unexpected answer.": "API beklenmeyen bir yanıt döndürdü.",
    "Too many AI requests. Try again shortly.": "Çok fazla yapay zekâ isteği gönderildi. Biraz sonra tekrar deneyin.",
    "Too many AI requests. Try again in {seconds} seconds.":
        "Çok fazla yapay zekâ isteği gönderildi. {seconds} saniye sonra tekrar deneyin.",
    "The AI analyst configuration is unavailable.": "Yapay zekâ analistinin yapılandırmasına erişilemiyor.",
    "The AI analyst requires GEMINI_API_KEY on the backend.": "Yapay zekâ analisti için API’de GEMINI_API_KEY ayarlanmalı.",
    "The AI service timed out. Try again.": "Yapay zekâ hizmeti zaman aşımına uğradı. Tekrar deneyin.",
    "The AI service is at its usage limit. Try again later.":
        "Yapay zekâ hizmetinin kullanım sınırına ulaşıldı. Daha sonra tekrar deneyin.",
    "The AI service could not analyze the question.": "Yapay zekâ hizmeti soruyu analiz edemedi.",
    "The AI service returned an invalid analysis plan.": "Yapay zekâ hizmeti geçersiz bir analiz planı döndürdü.",
    "This question is not supported. Ask about revenue, best-selling products, or sales trends.":
        "Bu soru desteklenmiyor. Ciro, en çok satan ürünler veya satış eğilimleri hakkında soru sorabilirsiniz.",
    "Sales data is temporarily unavailable.": "Satış verilerine geçici olarak erişilemiyor.",
}

COLUMN_LABELS = {
    "order_id": "Order ID", "order_date": "Order date", "product_name": "Product",
    "category": "Category", "region": "Region", "quantity": "Units",
    "unit_price": "Unit price", "units_sold": "Units Sold", "revenue": "Revenue",
    "month": "Month", "total_revenue": "Total Revenue", "percentage_share": "Share (%)",
}

PLOTLY_TURKISH = {
    "Download plot as a PNG": "Grafiği PNG olarak indir",
    "Zoom": "Yakınlaştırma",
    "Pan": "Kaydır",
    "Box Select": "Dikdörtgen seçimi",
    "Lasso Select": "Serbest seçim",
    "Zoom in": "Yakınlaştır",
    "Zoom out": "Uzaklaştır",
    "Autoscale": "Otomatik ölçekle",
    "Reset axes": "Eksenleri sıfırla",
    "Toggle Spike Lines": "Kılavuz çizgilerini aç veya kapat",
    "Show closest data on hover": "En yakın veri noktasını göster",
    "Compare data on hover": "Veri noktalarını karşılaştır",
}

_SALES_LABELS = {
    "category": {
        "apparel": "Giyim", "electronics": "Elektronik",
        "home & kitchen": "Ev ve Mutfak", "sports & outdoors": "Spor ve Outdoor",
    },
    "region": {
        "marmara": "Marmara", "aegean": "Ege", "central anatolia": "İç Anadolu",
        "mediterranean": "Akdeniz", "black sea": "Karadeniz",
    },
}
_MONTHS = {
    "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
    "tr": "Oca Şub Mar Nis May Haz Tem Ağu Eyl Eki Kas Ara".split(),
}
_SWAP_SEPARATORS = str.maketrans(",.", ".,")


def translate(message: str, language: Language, **values: str) -> str:
    template = _TURKISH.get(message, message) if language == "tr" else message
    return template.format(**values) if values else template


def localize_api_detail(detail: str, language: Language, fallback: str) -> str:
    """Translate known API details and fall back safely for unknown messages."""
    if language == "en":
        return detail
    if detail in _TURKISH or detail in _TURKISH.values():
        return translate(detail, language)
    prefix = "Missing required columns: "
    if detail.startswith(prefix):
        columns = detail.removeprefix(prefix).split(", ")
        labels = [
            f"{translate(COLUMN_LABELS[column], language)} ({column})" if column in COLUMN_LABELS else column
            for column in columns
        ]
        return translate("Missing required columns: {columns}", language, columns=", ".join(labels))
    return fallback


def localize_label(field: str, value: str, language: Language) -> str:
    if language == "tr":
        return _SALES_LABELS.get(field, {}).get(value.casefold(), value)
    return value


def distinct_labels(field: str, values: list[str], language: Language) -> list[str]:
    """Keep different source groups distinct even when their translations collide."""
    labels = [localize_label(field, value, language) for value in values]
    counts = Counter(labels)
    return [
        label if counts[label] == 1 else value
        for value, label in zip(values, labels, strict=True)
    ]


def format_number(value: Number, language: Language, places: int = 0) -> str:
    with localcontext() as context:
        context.rounding = ROUND_HALF_UP
        formatted = f"{Decimal(str(value)):,.{places}f}"
    return formatted.translate(_SWAP_SEPARATORS) if language == "tr" else formatted


def format_currency(value: Number, language: Language) -> str:
    prefix, suffix = currency_affixes(language)
    return f"{prefix}{format_number(value, language, places=2)}{suffix}"


def currency_affixes(language: Language) -> tuple[str, str]:
    return ("", " ₺") if language == "tr" else ("₺", "")


def format_percent(value: Number, language: Language) -> str:
    percent = format_number(value, language, places=2)
    return f"%{percent}" if language == "tr" else f"{percent}%"


def format_month(value: str, language: Language) -> str:
    year, month = value.split("-")
    return f"{_MONTHS[language][int(month) - 1]} {year}"


def format_analysis_answer(
    plan: Mapping[str, object], rows: Sequence[Mapping[str, str]], language: Language,
) -> str:
    """Describe a computed analysis in the requested display language."""
    if not rows:
        return translate("No matching sales records were found.", language)
    first = rows[0]
    operation = plan["operation"]
    if operation == "total_revenue":
        return translate("Total revenue was {amount}.", language,
                         amount=format_currency(first["revenue"], language))
    if operation == "top_product":
        return translate(
            "{product} was the best-selling product, with {units} units sold.", language,
            product=first["product_name"], units=format_number(first["units_sold"], language),
        )
    field = "region" if plan.get("group_by") == "region" else "category"
    groups = translate("regions" if field == "region" else "categories", language)
    if operation == "top_n":
        metric = "units sold" if plan.get("metric") == "units_sold" else "revenue"
        return translate(
            "Top {count} {groups} by {metric}: {labels}.", language,
            count=format_number(len(rows), language), groups=groups, metric=translate(metric, language),
            labels=", ".join(localize_label(field, row[field], language) for row in rows),
        )
    if operation == "percentage_share":
        region = plan.get("region")
        subject = (
            localize_label("region", region, language) if isinstance(region, str) else
            translate("Top {count} {groups} by revenue", language, count=str(plan["top_n"]), groups=groups)
        )
        return translate(
            "{subject} accounted for {share} of total revenue.", language, subject=subject,
            share=format_percent(first["percentage_share"], language),
        )
    return translate("The revenue breakdown is in the table below.", language)
