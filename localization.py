"""Shared English and Turkish presentation for the API and Streamlit."""

from collections import Counter
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Literal

from backend.sales_semantics import MEASURES

Language = Literal["en", "tr"]
Number = int | float | str | Decimal
DEFAULT_LANGUAGE: Language = "en"
LANGUAGE_OPTIONS: dict[Language, str] = {"en": "English (EN)", "tr": "Türkçe (TR)"}
GEMINI_TEMPORARY_NOTICE = (
    "This demo uses the free tier of the Google Gemini API. Your request could not be completed "
    "due to usage limits or temporary service disruptions. Please try again shortly."
)
DATASET_NOTICE = (
    "The application comes preloaded with sample sales data. You can also upload your own CSV file "
    "to analyze your data. Uploaded data is isolated to your session."
)

# English text is also the lookup key for existing API error details.
_TURKISH = {
    DATASET_NOTICE: (
        "Uygulama, varsayılan örnek satış verileriyle kullanıma hazırdır. Dilerseniz kendi CSV dosyanızı "
        "yükleyerek verilerinizi analiz edebilirsiniz. Yüklediğiniz veriler yalnızca sizin oturumunuza özeldir."
    ),
    "Default Sample Dataset": "Varsayılan örnek veri seti",
    "Personal Dataset": "Kişisel veri seti",
    "Return to sample data": "Örnek veriye dön",
    "InsightHub AI is an AI-powered sales analytics demo. It supports sales CSVs in the format below.":
        "InsightHub AI, yapay zekâ destekli bir satış analizi demosudur. Aşağıdaki formata uygun satış CSV dosyalarını destekler.",
    "Supported CSV format": "Desteklenen CSV formatı",
    "Use a UTF-8, comma-separated CSV up to 5 MiB. Include all seven columns and fill every required field. "
    "The demo does not analyze arbitrary CSV columns.":
        "En fazla 5 MiB boyutunda, UTF-8 kodlu ve virgülle ayrılmış bir CSV kullanın. Yedi kolonun tamamını ekleyin "
        "ve zorunlu alanları doldurun. Demo, rastgele kolonlara sahip CSV dosyalarını analiz etmez.",
    "Unique order ID (text).": "Benzersiz sipariş kimliği (metin).",
    "Order date in YYYY-MM-DD format.": "YYYY-MM-DD biçiminde sipariş tarihi.",
    "Product name (text).": "Ürün adı (metin).",
    "Product category (text).": "Ürün kategorisi (metin).",
    "Units sold (positive whole number).": "Satış adedi (pozitif tam sayı).",
    "Unit price (positive finite number, e.g. 12.50).": "Birim fiyat (pozitif ve sonlu sayı, ör. 12.50).",
    "Sales region (text).": "Satış bölgesi (metin).",
    "The personal dataset has expired or is unavailable.": "Kişisel veri setinin süresi doldu veya veri setine erişilemiyor.",
    GEMINI_TEMPORARY_NOTICE: (
        "Bu demo, Google Gemini API'nin ücretsiz kullanım katmanını kullanmaktadır. "
        "Kullanım sınırları veya sağlayıcı kaynaklı geçici hizmet sorunları nedeniyle "
        "isteğiniz tamamlanamadı. Lütfen biraz sonra tekrar deneyin."
    ),
    "Try again": "Tekrar dene",
    **{measure.english: measure.turkish for measure in MEASURES.values()},
    "Which matching name did you mean?": "Bu adlardan hangisini kastettiniz?",
    "Which total should the percentage use?": "Yüzdeyi hangi toplam üzerinden hesaplayayım?",
    "This sales conversation is invalid. Start a new chat.": "Bu satış oturumu geçersiz. Yeni bir sohbet başlatın.",
    "The clarification expired. Please ask the question again.": "Netleştirme süresi doldu. Lütfen sorunuzu yeniden yazın.",
    "The sales conversation is temporarily unavailable.": "Satış sohbeti geçici olarak kullanılamıyor.",
    "The sales database timed out. Try again.": "Satış veritabanı zaman aşımına uğradı. Tekrar deneyin.",
    "Order value": "Sipariş tutarı",
    "Stored sales span {first} through {last}.": "Kayıtlı satışlar {first} ile {last} arasındadır.",
    "The sales dataset has no dated records.": "Satış veri setinde tarihli kayıt yok.",
    "The requested period extends outside the stored date range.":
        "İstenen dönem kayıtlı tarih aralığının dışına taşıyor.",
    "The revenue share uses {amount} in total revenue across the filtered scope.":
        "Ciro payı, filtrelenen kapsamdaki {amount} toplam ciro üzerinden hesaplandı.",
    "The units share uses {amount} units sold across the filtered scope.":
        "Adet payı, filtrelenen kapsamda satılan toplam {amount} adet üzerinden hesaplandı.",
    "Units share is undefined because total units sold is zero.":
        "Toplam satış adedi sıfır olduğundan adet payı hesaplanamıyor.",
    "{current} is compared with {baseline}.":
        "{current}, baz alınan {baseline} ile karşılaştırıldı.",
    "The percentage uses the baseline {metric} of {amount}.":
        "Yüzde hesabında baz alınan {metric} değeri {amount}.",
    "The table shows {count} result rows.": "Tabloda {count} sonuç satırı gösteriliyor.",
    "The table compares {current} with {baseline} for each group.":
        "Tablo her grup için {current} dönemini veya kapsamını {baseline} ile karşılaştırıyor.",
    "The table shows baseline and current values and changes for each group.":
        "Tablo her grup için baz ve güncel değerleri ve değişimleri gösteriyor.",
    "Some comparisons are blank because there are no records or the share denominator is zero.":
        "Kayıt bulunmadığında veya payda sıfır olduğunda bazı karşılaştırmalar boş bırakıldı.",
    "Percentage changes are blank where the baseline is zero.":
        "Baz değer sıfır olduğunda yüzde değişim boş bırakıldı.",
    "Share changes are shown in percentage points.":
        "Pay değişimleri yüzde puan olarak gösteriliyor.",
    "The share denominators are {baseline} for the baseline and {current} for the current scope.":
        "Paydalar baz kapsamda {baseline}, güncel kapsamda {current}.",
    "{metric} (baseline)": "{metric} (baz)",
    "{metric} (current)": "{metric} (güncel)",
    "{metric} (change)": "{metric} (değişim)",
    "{metric} (% change)": "{metric} (% değişim)",
    "{metric} (percentage points)": "{metric} (yüzde puan)",
    "The table shows only {count} rows. Add a filter to narrow the result.":
        "Tabloda yalnızca {count} satır gösteriliyor. Sonucu daraltmak için filtre ekleyin.",
    "Day": "Gün",
    "Quarter": "Çeyrek",
    "Half-year": "Yarıyıl",
    "Unusual change": "Olağan dışı değişim",
    "First period: {first}. Last period: {last}.": "İlk dönem: {first}. Son dönem: {last}.",
    "{metric}: {change} compared with the baseline period or group.": "{metric}: İlk döneme veya gruba göre fark {change}.",
    "Percentage change is undefined at a zero baseline.": "Başlangıç değeri sıfır olduğundan yüzde değişim hesaplanamaz.",
    "{count} observed periods showed an unusual change in {metric}.": "{count} dönemde {metric} için olağan dışı değişim görüldü.",
    "No unusual change was flagged in {metric} over the periods shown.": "Gösterilen dönemlerde {metric} için olağan dışı değişim işaretlenmedi.",
    "There are too few adjacent periods to assess unusual changes.": "Olağan dışı değişimleri değerlendirmek için yeterli ardışık dönem yok.",
    "The observed changes have zero median absolute deviation, so no outlier score was calculated.":
        "Gözlenen değişimlerin medyan mutlak sapması sıfır olduğu için aykırı değer puanı hesaplanmadı.",
    "I could not prepare this analysis. Try specifying the measures, grouping, and dates.":
        "Bu analizi hazırlayamadım. Ölçüleri, gruplamayı ve tarihleri belirtip tekrar deneyebilirsiniz.",
    "New Chat": "Yeni Sohbet",
    "What policy would you like to ask about?": "Hangi politika hakkında soru sormak istersiniz?",
    "Which policy, product, or procedure are you referring to?":
        "Hangi politika, ürün veya prosedürü kastettiğinizi belirtir misiniz?",
    "Knowledge Assistant": "Bilgi Asistanı",
    "Ask about returns, sales targets, or inventory procedures.":
        "İade, satış hedefleri veya envanter prosedürleri hakkında soru sorun.",
    "Policy question": "Politika sorusu",
    "Ask Knowledge Assistant": "Bilgi Asistanına Sor",
    "Searching policy documents…": "Politika dokümanları aranıyor…",
    "Source documents": "Kaynak dokümanlar",
    "How many days do I have to request a standard product return?":
        "Standart ürün iade süresi kaç gündür?",
    "What conditions must be met to return a product?":
        "Ürün iadesi için hangi koşullar sağlanmalıdır?",
    "What happens if sales target attainment falls below 90%?":
        "Satış hedefi gerçekleşme oranı %90'ın altındaysa ne yapılır?",
    "How often are high-turnover items counted?": "Hızlı satılan ürünler ne sıklıkla sayılır?",
    "What should be done if an inventory count reveals a discrepancy?":
        "Stok sayımında fark tespit edilirse ne yapılır?",
    "The policy documents do not contain enough information to answer this question.":
        "Politika dokümanlarında bu soruyu yanıtlamak için yeterli bilgi bulunmuyor.",
    "The Knowledge Assistant is temporarily unavailable.": "Bilgi Asistanı geçici olarak kullanılamıyor.",
    "The Knowledge Assistant is temporarily unavailable. Please try again later.":
        "Bilgi Asistanı geçici olarak kullanılamıyor. Lütfen daha sonra tekrar deneyin.",
    "Language": "Dil",
    "Business Intelligence": "İş Zekâsı",
    "Workspace": "Çalışma Alanı",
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
    "A revenue value exceeds the chart range. See the totals above.":
        "Bir ciro değeri grafik aralığını aşıyor. Yukarıdaki toplamları inceleyin.",
    "Monthly Revenue": "Aylık Ciro",
    "Revenue by Category": "Kategoriye Göre Ciro",
    "Revenue by Region": "Bölgeye Göre Ciro",
    "Top 5 Products": "Ciroya Göre İlk 5 Ürün",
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
    "Scope: {scope}.": "Kapsam: {scope}.",
    "There is not enough information to compare these results.": "Bu sonuçları karşılaştırmak için yeterli bilgi yok.",
    "Total revenue was {amount}.": "Toplam ciro {amount}.",
    "{product} was the best-selling product, with {units} units sold.":
        "En çok satan ürün {product}. Satış adedi {units}.",
    "Top {count} {groups} by revenue": "Ciroya göre ilk {count} {groups}",
    "{subject} accounted for {share} of total revenue.":
        "{subject} için toplam cirodaki pay {share}.",
    "The revenue breakdown is in the table below.": "Ciro dökümü aşağıdaki tabloda.",
    "categories": "kategori",
    "regions": "bölge",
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
    "The upload timed out. Please try again.": "Dosya yükleme tamamlanamadı. Lütfen tekrar deneyin.",
    "The request timed out. Please try again.": "Bekleme süresi doldu. Lütfen tekrar deneyin.",
    "Could not reach the system. Check your connection and try again.":
        "Sisteme ulaşılamadı. Bağlantınızı kontrol edip tekrar deneyin.",
    "The system may still be getting ready. Wait a moment, then try again.":
        "Sistem hazırlanıyor olabilir. Biraz bekleyip tekrar deneyin.",
    "The system is temporarily unavailable. Please try again later.":
        "Sistem geçici olarak kullanılamıyor. Lütfen daha sonra tekrar deneyin.",
    "We couldn't process your file. Check the file and try again.":
        "Dosyanız işlenemedi. Dosyayı kontrol edip tekrar deneyin.",
    "We couldn't answer your question. Please try again.":
        "Sorunuz yanıtlanamadı. Lütfen tekrar deneyin.",
    "The backend returned an unexpected analysis response.": "API beklenmeyen bir analiz yanıtı döndürdü.",
    "The backend returned an unexpected answer.": "API beklenmeyen bir yanıt döndürdü.",
    "Too many AI requests. Try again shortly.": "Çok fazla yapay zekâ isteği gönderildi. Biraz sonra tekrar deneyin.",
    "Too many AI requests. Try again in {seconds} seconds.":
        "Çok fazla yapay zekâ isteği gönderildi. {seconds} saniye sonra tekrar deneyin.",
    "The AI analyst configuration is unavailable.": "Yapay zekâ analistinin yapılandırmasına erişilemiyor.",
    "The AI analyst requires GEMINI_API_KEY on the backend.": "Yapay zekâ analisti için API’de GEMINI_API_KEY ayarlanmalı.",
    "The AI service timed out. Try again.": "Yapay zekâ hizmeti zaman aşımına uğradı. Tekrar deneyin.",
    "The AI service is temporarily unavailable. Try again later.":
        "Yapay zekâ hizmeti geçici olarak kullanılamıyor. Biraz sonra tekrar deneyin.",
    "The AI service is at its usage limit. Try again later.":
        "Yapay zekâ hizmetinin kullanım sınırına ulaşıldı. Daha sonra tekrar deneyin.",
    "The AI service could not analyze the question.": "Yapay zekâ hizmeti soruyu analiz edemedi.",
    "The AI service returned an invalid analysis plan.": "Yapay zekâ hizmeti geçersiz bir analiz planı döndürdü.",
    "This question is not supported. Ask about revenue, best-selling products, or sales trends.":
        "Bu soru desteklenmiyor. Ciro, en çok satan ürünler veya satış eğilimleri hakkında soru sorabilirsiniz.",
    "Sales data is temporarily unavailable.": "Satış verilerine geçici olarak erişilemiyor.",
    "Should I rank by units sold or total revenue?":
        "Sıralamayı satış adedine göre mi, toplam ciroya göre mi yapmamı istersiniz?",
    "Should I find the best product by total revenue or units sold?":
        "En iyi ürünü toplam ciroya göre mi, yoksa satış adedine göre mi belirlememi istersiniz?",
    "Which metric should I use: revenue, units sold, order count, or average order value?":
        "Hangi metriği kullanayım: ciro, satış adedi, sipariş sayısı veya ortalama sipariş tutarı?",
    "Which month, year, or date range should I analyze?":
        "Hangi ayı, yılı veya tarih aralığını analiz etmemi istersiniz?",
    "Which two groups or periods would you like to compare?":
        "Hangi iki grubu veya dönemi karşılaştırmamı istersiniz?",
    "I cannot calculate net profit because sales data does not include costs and expenses. I can analyze total revenue.":
        "Mevcut satış verilerinde maliyet ve gider bilgileri bulunmadığından net kârı hesaplayamıyorum. Ancak toplam cironuzu analiz edebilirim.",
    ("Sales data does not include costs and expenses. I cannot calculate profit or profit margin, or report product cost. "
     "I can rank products by revenue or units sold."):
        ("Satış verilerinde maliyet ve gider bilgileri yok. Bu yüzden kârı, kâr marjını veya ürün maliyetini hesaplayamıyorum. "
         "Ürünleri ciroya veya satış adedine göre sıralayabilirim."),
    "The data needed for this analysis is unavailable.": "Bu analiz için gereken veriler mevcut değil.",
    "Sales forecasting is not supported. I can analyze past sales and monthly changes.":
        "Satış tahmini şu anda desteklenmiyor. Geçmiş satış performansını ve aylık değişimleri analiz edebilirim.",
    "The requested limits or dates are invalid. Use a valid date range and request between 1 and 20 ranked results.":
        "İstenen sınırlar veya tarihler geçersiz. Geçerli bir tarih aralığı ve 1 ile 20 arasında bir sıralama sayısı kullanın.",
    "Enter a valid sales question of up to 500 characters and choose English or Turkish.":
        "En fazla 500 karakterlik geçerli bir satış sorusu yazın ve İngilizce veya Türkçe seçin.",
    "products": "ürün",
    "months": "ay",
    "years": "yıl",
    "Bottom {count} {groups} by revenue": "Ciroya göre en düşük {count} {groups}",
    "Period": "Dönem",
    "Year": "Yıl",
    "{month} (all saved years)": "{month} (kayıtlı tüm yıllar)",
    "{start} to {end}": "{start} ile {end} arası",
    "less than {amount}": "{amount} altında",
    "Revenue share is undefined because total revenue is zero.":
        "Toplam ciro sıfır olduğundan ciro payı hesaplanamıyor.",
    "Revenue Share": "Ciro Payı",
}

COLUMN_LABELS = {
    **{name: measure.english for name, measure in MEASURES.items()},
    "order_id": "Order ID", "order_date": "Order date", "product_name": "Product",
    "category": "Category", "region": "Region", "quantity": "Units",
    "unit_price": "Unit price",
    "month": "Month", "total_revenue": "Total Revenue", "percentage_share": "Share (%)",
    "year": "Year", "period": "Period",
    "day": "Day", "quarter": "Quarter", "half_year": "Half-year", "anomaly_change": "Unusual change",
}
MEASURE_UNITS = {name: measure.unit for name, measure in MEASURES.items()}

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
        "Apparel": "Giyim", "Electronics": "Elektronik",
        "Home & Kitchen": "Ev ve Mutfak", "Sports & Outdoors": "Spor ve Outdoor",
    },
    "region": {
        "Marmara": "Marmara", "Aegean": "Ege", "Central Anatolia": "İç Anadolu",
        "Mediterranean": "Akdeniz", "Black Sea": "Karadeniz",
    },
}
_MONTHS = {
    "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
    "tr": "Oca Şub Mar Nis May Haz Tem Ağu Eyl Eki Kas Ara".split(),
}
_SWAP_SEPARATORS = str.maketrans(",.", ".,")
_FULL_MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "tr": "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split(),
}
_INTENT_MESSAGES = {
    "ranking_metric_required": "Should I rank by units sold or total revenue?",
    "product_ranking_metric_required": "Should I find the best product by total revenue or units sold?",
    "metric_required": "Which metric should I use: revenue, units sold, order count, or average order value?",
    "period_required": "Which month, year, or date range should I analyze?",
    "comparison_targets_required": "Which two groups or periods would you like to compare?",
    "entity_required": "Which matching name did you mean?",
    "denominator_required": "Which total should the percentage use?",
    "net_profit": (
        "Sales data does not include costs and expenses. I cannot calculate profit or profit margin, or report product cost. "
        "I can rank products by revenue or units sold."
    ),
    "forecast": "Sales forecasting is not supported. I can analyze past sales and monthly changes.",
    "invalid_parameters": "The requested limits or dates are invalid. Use a valid date range and request between 1 and 20 ranked results.",
}
_DEFAULT_INTENT = "This question is not supported. Ask about revenue, best-selling products, or sales trends."
_LEGACY_DETAILS = {
    "Set API_BASE_URL to the deployed backend HTTPS URL.": "The system is temporarily unavailable. Please try again later.",
    "API access is not configured on the frontend.": "The system is temporarily unavailable. Please try again later.",
    "API access is not configured.": "The system is temporarily unavailable. Please try again later.",
    "The AI analyst configuration is unavailable.": "The system is temporarily unavailable. Please try again later.",
    "The AI analyst requires GEMINI_API_KEY on the backend.": "The system is temporarily unavailable. Please try again later.",
    "Satış verilerinde maliyet ve gider bilgileri bulunmadığından net kârı hesaplayamıyorum. Toplam ciroyu analiz edebilirim.":
        "I cannot calculate net profit because sales data does not include costs and expenses. I can analyze total revenue.",
}
ANALYSIS_SEPARATOR = "\n\n"
_SUMMARY_METRIC = {
    "revenue": ("total revenue", "toplam ciro"),
    "units_sold": ("units sold", "satış adedi"),
    "order_count": ("order count", "sipariş sayısı"),
    "average_order_value": ("average order value", "ortalama sipariş tutarı"),
    "revenue_share": ("revenue share", "ciro payı"),
}
_SUMMARY_COPY = {
    "en": {
        "ahead": "{higher} had a higher {metric} than {lower} by {amount}.",
        "orders_ahead": "{higher} had {amount} more orders than {lower}.",
        "units_ahead": "{higher} sold {amount} more units than {lower}.",
        "revenue_ahead": "{higher} earned {amount} more in revenue than {lower}.",
        "tie": "{first} and {second} had the same {metric}.",
        "increase": "{metric_start} rose by {amount} in {second} compared with {first}.",
        "decrease": "{metric_start} fell by {amount} in {second} compared with {first}.",
        "unchanged": "{metric_start} was unchanged in {second} compared with {first}.",
        "missing": "There are no sales records for {names} to complete the comparison.",
        "zero": "The percentage change cannot be calculated because {first} started at zero.",
        "top": "{label} led the ranking for {metric} at {amount}.",
        "bottom": "{label} ranked lowest for {metric} at {amount}.",
        "breakdown": "{label} recorded {amount} in {metric}.",
        "units_sold": "{amount} units were sold.",
        "order_count": "There were {amount} orders.",
        "average_order_value": "The average order value was {amount}.",
    },
    "tr": {
        "ahead": "{metric_start}, {higher} için {lower} ile karşılaştırıldığında {amount} daha yüksekti.",
        "orders_ahead": "{higher}, {lower} ile karşılaştırıldığında {amount} daha fazla sipariş aldı.",
        "units_ahead": "{higher}, {lower} ile karşılaştırıldığında {amount} adet daha fazla ürün sattı.",
        "revenue_ahead": "{higher}, {lower} ile karşılaştırıldığında {amount} daha fazla ciro elde etti.",
        "tie": "{first} ve {second} için {metric} aynıydı.",
        "increase": "{second} döneminde {metric}, {first} dönemine göre {amount} arttı.",
        "decrease": "{second} döneminde {metric}, {first} dönemine göre {amount} azaldı.",
        "unchanged": "{second} döneminde {metric}, {first} dönemine göre değişmedi.",
        "increase_month": "{second} ayında {metric}, {first} ayına göre {amount} arttı.",
        "decrease_month": "{second} ayında {metric}, {first} ayına göre {amount} azaldı.",
        "unchanged_month": "{second} ayında {metric}, {first} ayına göre değişmedi.",
        "missing": "{names} için satış kaydı bulunmadığından karşılaştırma tamamlanamadı.",
        "zero": "{first} dönemi sıfırdan başladığı için yüzdelik değişim hesaplanamıyor.",
        "top": "{metric_start} sıralamasında {label}, {amount} ile ilk sırada yer aldı.",
        "bottom": "{metric_start} sıralamasında en düşük değer {label} için {amount} oldu.",
        "breakdown": "{label} için {metric} {amount} oldu.",
        "units_sold": "Toplam {amount} adet ürün satıldı.",
        "order_count": "Toplam {amount} sipariş verildi.",
        "average_order_value": "Ortalama sipariş tutarı {amount} oldu.",
    },
}


_GROUP_FIELDS = {
    "category": ("category", "categories"), "region": ("region", "regions"),
    "product": ("product_name", "products"), "month": ("month", "months"),
    "year": ("year", "years"),
}


def _summary(key: str, language: Language, metric: str, **values: str) -> str:
    name = _SUMMARY_METRIC[metric][1 if language == "tr" else 0]
    return _SUMMARY_COPY[language][key].format(metric=name, metric_start=name.capitalize(), **values)


def translate(message: str, language: Language, **values: str) -> str:
    template = _TURKISH.get(message, message) if language == "tr" else message
    return template.format(**values) if values else template


def localize_api_detail(detail: str, language: Language, fallback: str) -> str:
    """Translate known API details and fall back safely for unknown messages."""
    detail = next((key for key, value in _TURKISH.items() if value == detail), detail)
    detail = _LEGACY_DETAILS.get(detail, detail)
    if detail in _TURKISH:
        return translate(detail, language)
    prefix = "Missing required columns: "
    if detail.startswith(prefix):
        columns = detail.removeprefix(prefix).split(", ")
        if any(column not in COLUMN_LABELS for column in columns):
            return fallback
        labels = [
            f"{translate(COLUMN_LABELS[column], language)} ({column})" if language == "tr" else column
            for column in columns
        ]
        return translate("Missing required columns: {columns}", language, columns=", ".join(labels))
    return fallback


def localize_label(field: str, value: str, language: Language) -> str:
    canonical = canonical_label(field, value)
    return _SALES_LABELS.get(field, {}).get(canonical, canonical) if language == "tr" else canonical


def canonical_label(field: str, value: str) -> str:
    """Resolve known English and Turkish names without rewriting arbitrary labels."""
    normalized = value.casefold()
    for canonical, translated in _SALES_LABELS.get(field, {}).items():
        if normalized in (canonical.casefold(), translated.casefold()):
            return canonical
    return value


def lookup_labels(field: str, value: str) -> tuple[str, ...]:
    """Return bound filter values for the known translations of a supplied name."""
    canonical = canonical_label(field, value)
    translated = _SALES_LABELS.get(field, {}).get(canonical, canonical)
    return tuple(dict.fromkeys((value, canonical, translated)))


def known_labels(field: str) -> tuple[str, ...]:
    """Return canonical names that have known display aliases."""
    return tuple(_SALES_LABELS.get(field, {}))


def month_names(language: Language) -> tuple[str, ...]:
    return tuple(_FULL_MONTHS[language])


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


def format_period(value: str, language: Language) -> str:
    if value.startswith("month:"):
        month = _FULL_MONTHS[language][int(value.removeprefix("month:")) - 1]
        return translate("{month} (all saved years)", language, month=month)
    if "/" in value:
        start, end = value.split("/", 1)
        return translate("{start} to {end}", language, start=start, end=end)
    if value.startswith(("quarter:", "half_year:")):
        kind, number = value.split(":")
        title = translate("Quarter" if kind == "quarter" else "Half-year", language)
        return f"{title} {number}"
    if "-Q" in value or "-H" in value:
        year, suffix = value.split("-")
        title = translate("Quarter" if suffix[0] == "Q" else "Half-year", language)
        return f"{title} {suffix[1:]} · {year}"
    if value.count("-") == 2:
        return value
    return format_month(value, language) if "-" in value else value


def intent_message(reason: object, language: Language) -> str:
    key = _INTENT_MESSAGES.get(reason, _DEFAULT_INTENT) if isinstance(reason, str) else _DEFAULT_INTENT
    return translate(key, language)


def clarification_message(reason: str, options: Sequence[str], language: Language) -> str:
    question = intent_message(reason, language)
    return "\n".join([question, *(f"{index}. {option}" for index, option in enumerate(options, 1))])


def _display_metric(value: str, metric: str, language: Language) -> str:
    if MEASURE_UNITS.get(metric) == "money":
        return format_currency(value, language)
    if MEASURE_UNITS.get(metric) == "percent":
        return format_percent(value, language)
    return format_number(value, language)


def _display_group(field: str, value: str, language: Language) -> str:
    if field in {"month", "period", "quarter", "half_year", "day", "year"}:
        return format_period(value, language)
    return localize_label(field, value, language)


def _with_scope(answer: str, plan: Mapping[str, object], language: Language) -> str:
    month = plan.get("month")
    year = plan.get("year")
    scope = []
    for key, field in (("categories", "category"), ("products", "product_name"), ("regions", "region")):
        values = plan.get(key)
        if isinstance(values, list):
            scope.append(", ".join(localize_label(field, value, language) for value in values))
    semantic = plan.get("semantic")
    if isinstance(semantic, Mapping):
        operators = {"eq": "=", "gt": ">", "gte": "≥", "lt": "<", "lte": "≤"}
        for item in semantic.get("numeric_filters", []):
            field = item["field"]
            label = translate(COLUMN_LABELS.get(field, "Order value"), language)
            value = str(item["value"])
            if field in {"unit_price", "order_value"}:
                value = f"{value} TRY"
            scope.append(f"{label} {operators[item['operator']]} {value}")
    if plan.get("start_date") is not None:
        scope.append(format_period(f"{plan['start_date']}/{plan['end_date']}", language))
    elif isinstance(month, int):
        period = f"{year:04d}-{month:02d}" if isinstance(year, int) else f"month:{month}"
        scope.append(format_period(period, language))
    elif isinstance(plan.get("quarter") or plan.get("half_year"), int):
        quarter = plan.get("quarter")
        kind, prefix, value = ("quarter", "Q", quarter) if quarter else ("half_year", "H", plan["half_year"])
        period = f"{year:04d}-{prefix}{value}" if isinstance(year, int) else f"{kind}:{value}"
        scope.append(format_period(period, language))
    elif isinstance(year, int):
        scope.append(str(year))
    if not scope:
        return answer
    return f"{answer} {translate('Scope: {scope}.', language, scope=' · '.join(scope))}"


def _comparison_answer(
    rows: Sequence[Mapping[str, str]], field: str, metric: str,
    comparison: Mapping[str, object], language: Language, *, percentage_requested: bool,
) -> str:
    missing = comparison.get("missing")
    if isinstance(missing, list) and missing:
        names = ", ".join(_display_group(field, label, language) for label in missing)
        return _summary("missing", language, metric, names=names)

    difference = comparison.get("difference")
    if len(rows) != 2 or not isinstance(difference, str):
        return translate("There is not enough information to compare these results.", language)

    raw_labels = [row[field] for row in rows]
    labels = [_display_group(field, label, language) for label in raw_labels]
    signed_difference = Decimal(difference)
    change = comparison.get("percentage_change")
    direction = comparison.get("direction")
    if direction not in ("increase", "decrease", "unchanged"):
        signed_value = Decimal(change) if isinstance(change, str) and not signed_difference else signed_difference
        direction = "increase" if signed_value > 0 else "decrease" if signed_value < 0 else "unchanged"

    if percentage_requested and comparison.get("zero_baseline"):
        return _summary("zero", language, metric, first=labels[0])
    if percentage_requested and isinstance(change, str):
        amount = Decimal(change).copy_abs()
        percent = format_percent(amount, language)
        if not amount and direction != "unchanged":
            percent = translate("less than {amount}", language, amount=format_percent("0.01", language))
        key = str(direction)
        if all(label.startswith("month:") for label in raw_labels):
            labels = [_FULL_MONTHS[language][int(label.removeprefix("month:")) - 1] for label in raw_labels]
            if language == "tr":
                key += "_month"
        return _summary(key, language, metric, first=labels[0], second=labels[1], amount=percent)

    if direction == "unchanged":
        return _summary("tie", language, metric, first=labels[0], second=labels[1])
    amount = _display_metric(str(signed_difference.copy_abs()), metric, language)
    if not signed_difference and metric in {"revenue", "average_order_value"}:
        amount = translate("less than {amount}", language, amount=format_currency("0.01", language))
    higher, lower = labels if direction == "decrease" else labels[::-1]
    key = "ahead" if field == "period" else {
        "revenue": "revenue_ahead", "order_count": "orders_ahead", "units_sold": "units_ahead",
    }.get(metric, "ahead")
    return _summary(key, language, metric, higher=higher, lower=lower, amount=amount)


def _semantic_answer(
    plan: Mapping[str, object], rows: Sequence[Mapping[str, str]], language: Language,
    changes: Mapping[str, Mapping[str, object]] | None, anomaly_status: str | None,
) -> str:
    if not rows:
        return translate("No matching sales records were found.", language)
    spec = plan.get("semantic")
    if not isinstance(spec, Mapping):
        return translate("No matching sales records were found.", language)
    measures = spec["measures"]
    if spec.get("comparison") and spec.get("dimensions"):
        return _with_scope(translate(
            "The table shows baseline and current values and changes for each group.", language,
        ), plan, language)

    def describe(row: Mapping[str, str]) -> str:
        labels = [_display_group(key, value, language) for key, value in row.items()
                  if key not in MEASURE_UNITS and key != "anomaly_change"]
        values = [f"{translate(COLUMN_LABELS[key], language)} { _display_metric(row[key], key, language)}"
                  for key in measures if key in row]
        return " · ".join((*labels, *values))

    if changes:
        missing = next((entry.get("missing") for entry in changes.values() if entry.get("missing")), None)
        if isinstance(missing, list):
            names = ", ".join(_display_group(next(iter(rows[0])), str(value), language) for value in missing)
            return translate("There are no sales records for {names} to complete the comparison.", language, names=names)
        findings = []
        percentage_only = spec.get("comparison_change") == "percent"
        for name, change in changes.items():
            difference = change.get("difference")
            percent = change.get("percentage_change")
            if percentage_only:
                if not isinstance(percent, str):
                    if change.get("zero_baseline"):
                        findings.append(translate("Percentage change is undefined at a zero baseline.", language))
                    continue
                amount = format_percent(percent, language)
            elif isinstance(difference, str):
                amount = _display_metric(difference, name, language)
                if isinstance(percent, str):
                    amount += f" ({format_percent(percent, language)})"
            else:
                continue
            findings.append(translate(
                "{metric}: {change} compared with the baseline period or group.", language,
                metric=translate(COLUMN_LABELS[name], language), change=amount,
            ))
        return _with_scope(" ".join(findings), plan, language)
    if anomaly_status:
        if anomaly_status == "insufficient_history":
            return translate("There are too few adjacent periods to assess unusual changes.", language)
        if anomaly_status == "zero_dispersion":
            return translate(
                "The observed changes have zero median absolute deviation, so no outlier score was calculated.", language,
            )
        count = sum("anomaly_change" in row for row in rows)
        return translate(
            "{count} observed periods showed an unusual change in {metric}." if count else
            "No unusual change was flagged in {metric} over the periods shown.", language,
            count=str(count), metric=translate(COLUMN_LABELS[spec["anomaly_measure"]], language),
        )
    chronological = not (spec.get("order_by") or spec.get("sort_keys")) and any(
        dimension in {"day", "month", "quarter", "half_year", "year"} for dimension in spec.get("dimensions", [])
    )
    answer = (
        translate("First period: {first}. Last period: {last}.", language, first=describe(rows[0]), last=describe(rows[-1]))
        if chronological and len(rows) > 1 else describe(rows[0])
    )
    return _with_scope(answer, plan, language)


def _base_analysis_answer(
    plan: Mapping[str, object], rows: Sequence[Mapping[str, str]], language: Language,
    *, outcome: str | None = None, comparison: Mapping[str, object] | None = None,
    changes: Mapping[str, Mapping[str, object]] | None = None, anomaly_status: str | None = None,
) -> str:
    """Describe a computed analysis in the requested display language."""
    operation = plan["operation"]
    if operation == "semantic":
        return _semantic_answer(plan, rows, language, changes, anomaly_status)
    if operation in {"clarify", "unsupported"}:
        return intent_message(plan.get("reason"), language)
    if not rows and comparison is None:
        if outcome == "missing_data" and comparison is None:
            return translate("Revenue share is undefined because total revenue is zero.", language)
        return translate("No matching sales records were found.", language)
    group_key = str(plan.get("group_by", "category"))
    field, group_name = _GROUP_FIELDS.get(group_key, _GROUP_FIELDS["category"])
    groups = translate(group_name, language)
    metric = str(plan.get("metric") or "revenue")
    if comparison is not None:
        return _comparison_answer(
            rows, field if operation == "group_comparison" else "period", metric, comparison, language,
            percentage_requested=operation == "percentage_change",
        )
    first = rows[0]
    if operation == "total_revenue" or (operation == "aggregate" and not plan.get("group_by")):
        amount = _display_metric(first[metric], metric, language)
        answer = (
            translate("Total revenue was {amount}.", language, amount=amount) if metric == "revenue" else
            _summary(metric, language, metric, amount=amount)
        )
        return _with_scope(answer, plan, language)
    if operation == "top_product":
        answer = translate(
            "{product} was the best-selling product, with {units} units sold.", language,
            product=first["product_name"], units=format_number(first["units_sold"], language),
        )
        return _with_scope(answer, plan, language)
    if operation == "top_n":
        key = "percentage_share" if metric == "revenue_share" else metric
        answer = _summary(
            "bottom" if plan.get("sort") == "asc" else "top", language, metric,
            label=_display_group(field, first[field], language), amount=_display_metric(first[key], metric, language),
        )
        return _with_scope(answer, plan, language)
    if operation == "percentage_share":
        region = plan.get("region")
        ranked = (
            "Bottom {count} {groups} by revenue" if plan.get("sort") == "asc" else
            "Top {count} {groups} by revenue"
        )
        subject = (
            localize_label("region", region, language) if isinstance(region, str) else
            translate(ranked, language, count=str(plan["top_n"]), groups=groups)
        )
        answer = translate(
            "{subject} accounted for {share} of total revenue.", language, subject=subject,
            share=format_percent(first["percentage_share"], language),
        )
        return _with_scope(answer, plan, language)
    if operation == "aggregate":
        key = "percentage_share" if metric == "revenue_share" else metric
        representative = rows[-1] if field in {"month", "year"} and not plan.get("sort") else first
        answer = _summary(
            "breakdown", language, metric, label=_display_group(field, representative[field], language),
            amount=_display_metric(representative[key], metric, language),
        )
        return _with_scope(answer, plan, language)
    field = {
        "revenue_by_category": "category", "revenue_by_region": "region",
        "monthly_revenue": "month",
    }.get(str(operation))
    if field is not None:
        representative = rows[-1] if field == "month" else first
        label = _display_group(field, representative[field], language)
        amount = format_currency(representative["revenue"], language)
        lead = _summary("breakdown", language, "revenue", label=label, amount=amount)
        return _with_scope(lead, plan, language)
    return translate("The revenue breakdown is in the table below.", language)


def format_analysis_answer(
    plan: Mapping[str, object], rows: Sequence[Mapping[str, str]], language: Language,
    *, outcome: str | None = None, comparison: Mapping[str, object] | None = None,
    changes: Mapping[str, Mapping[str, object]] | None = None, anomaly_status: str | None = None,
    evidence: Mapping[str, object] | None = None, truncated: bool = False,
) -> str:
    """Render the result and its verified scope without a generation call."""
    answer = _base_analysis_answer(
        plan, rows, language, outcome=outcome, comparison=comparison,
        changes=changes, anomaly_status=anomaly_status,
    )
    if evidence is None:
        return answer
    if not rows or anomaly_status or comparison or (changes and any(item.get("missing") for item in changes.values())):
        answer = _with_scope(answer, plan, language)
    notes = [answer]
    spec = plan.get("semantic")
    labels = evidence.get("comparison_labels")
    if rows and isinstance(spec, Mapping) and isinstance(labels, list) and len(labels) == 2:
        comparison_spec = spec.get("comparison")
        field = (
            str(comparison_spec.get("dimension") or "period") if isinstance(comparison_spec, Mapping) else "period"
        )
        notes.append(translate(
            "The table compares {current} with {baseline} for each group.", language,
            baseline=_display_group(field, labels[0], language), current=_display_group(field, labels[1], language),
        ))
        if outcome == "missing_data":
            notes.append(translate(
                "Some comparisons are blank because there are no records or the share denominator is zero.", language,
            ))
        if spec.get("comparison_change") != "absolute" and any(
            MEASURE_UNITS[metric] != "percent" and f"{metric}_baseline" in row
            and f"{metric}_current" in row and Decimal(row[f"{metric}_baseline"]).is_zero()
            for row in rows for metric in spec["measures"]
        ):
            notes.append(translate("Percentage changes are blank where the baseline is zero.", language))
        if any(MEASURE_UNITS[metric] == "percent" for metric in spec["measures"]):
            notes.append(translate("Share changes are shown in percentage points.", language))
    if len(rows) == 2 and (comparison or changes):
        field = next(iter(rows[0]))
        baseline = _display_group(field, rows[0][field], language)
        current = _display_group(field, rows[1][field], language)
        notes.append(translate("{current} is compared with {baseline}.", language, current=current, baseline=baseline))
        metrics = changes or ({str(plan.get("metric") or "revenue"): comparison} if comparison else {})
        for metric, result in metrics.items():
            if result.get("percentage_change") is not None and metric in rows[0]:
                notes.append(translate(
                    "The percentage uses the baseline {metric} of {amount}.", language,
                    metric=translate(COLUMN_LABELS[metric], language),
                    amount=_display_metric(rows[0][metric], metric, language),
                ))
    denominators = evidence.get("denominators")
    if isinstance(denominators, Mapping):
        for metric in ("revenue", "units_sold"):
            baseline = denominators.get(f"{metric}_baseline")
            current = denominators.get(f"{metric}_current")
            if isinstance(baseline, str) and isinstance(current, str):
                notes.append(translate(
                    "The share denominators are {baseline} for the baseline and {current} for the current scope.",
                    language, baseline=_display_metric(baseline, metric, language),
                    current=_display_metric(current, metric, language),
                ))
        for metric, message in (
            ("revenue", "The revenue share uses {amount} in total revenue across the filtered scope."),
            ("units_sold", "The units share uses {amount} units sold across the filtered scope."),
        ):
            value = denominators.get(metric)
            if isinstance(value, str):
                if Decimal(value).is_zero():
                    warning = (
                        "Revenue share is undefined because total revenue is zero." if metric == "revenue"
                        else "Units share is undefined because total units sold is zero."
                    )
                    notes.append(translate(warning, language))
                else:
                    notes.append(translate(message, language, amount=_display_metric(value, metric, language)))
    first, last = evidence.get("dataset_start"), evidence.get("dataset_end")
    if isinstance(first, str) and isinstance(last, str):
        notes.append(translate("Stored sales span {first} through {last}.", language, first=first, last=last))
    else:
        notes.append(translate("The sales dataset has no dated records.", language))
    if evidence.get("outside_date_coverage"):
        notes.append(translate("The requested period extends outside the stored date range.", language))
    if truncated or (len(rows) > 1 and not (comparison or changes)):
        message = (
            "The table shows only {count} rows. Add a filter to narrow the result."
            if truncated else "The table shows {count} result rows."
        )
        notes.append(translate(message, language, count=format_number(len(rows), language)))
    return " ".join(notes)
