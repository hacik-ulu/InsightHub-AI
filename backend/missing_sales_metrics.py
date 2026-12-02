"""Identify missing cost and profit inputs before planning a sales query."""

import re

from localization import Language

TURKISH_REQUEST = re.compile(
    r"\b(?:k[aâ]r(?:l[ıi]\w*|ı\w*|lar\w*)"
    r"|k[aâ]r\s+(?:marj\w*|oran\w*|ettir\w*|getir\w*|etmek|ed\w*|elde\w*|zarar|nedir|ne kadar|hesapla\w*)"
    r"|(?:net|br[uü]t|toplam)\s+k[aâ]r"
    r"|maliyet\w*|giderler\w*|(?:işletme|satış)\s+gider\w*|zarar\s+(?:ettir\w*|ed\w*))\b"
    r"|^k[aâ]r$"
)
ENGLISH_REQUEST = re.compile(
    r"\b(?:profit(?:s|ab(?:le|ly|ility))?|(?:gross|net|operating)\s+(?:margin|income|earnings)"
    r"|(?:products?(?:'s|’s)?|unit|purchase|production|operating|inventory|total)\s+costs?"
    r"|costs?\s+(?:of|per|price)|expenses)\b|^costs?$"
)
METRIC_EXCLUSION = re.compile(
    r"\b(?:k[aâ]r(?:ı| marj\w*)?|maliyet\w*)\s+(?:yerine|değil)\b"
    r"|\b(?:not|instead of|rather than)\s+(?:the\s+)?"
    r"(?:(?:net|gross)\s+)?(?:profits?|profit margins?|costs?)\b"
)
TURKISH_WORDING = re.compile(
    r"[çğıöşü]|\b(?:peki|ya|ve|hangi|nedir|ne kadar|için|icin|göre|gore|ikisini)\b"
)
SCOPE_ONLY = re.compile(
    r"(?:what about |how about |and |for |in |peki |ya |ve )?"
    r"(?:(?:"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r"|ocak|şubat|subat|mart|nisan|mayıs|mayis|haziran|temmuz|ağustos|agustos|eylül|eylul"
    r"|ekim|kasım|kasim|aralık|aralik"
    r")(?:\s+\d{4})?|\d{4}(?:-\d{2}(?:-\d{2})?)?)"
    r"(?:\s+(?:ayında|ayini|ayını|için|icin))?"
    r"|(?:compare (?:both|them|the two)|ikisini karşılaştır)"
    r"|(?:(?:peki |ya )?(?:ürün|kategori|bölge) bazında|(?:and )?by (?:product|category|region))"
)


def _normalize(question: str) -> str:
    return " ".join(question.casefold().replace("\u0307", "").split())


def _explicit_metric(wording: str) -> Language | None:
    wording = METRIC_EXCLUSION.sub("", wording).strip()
    if TURKISH_REQUEST.search(wording):
        return "tr"
    if ENGLISH_REQUEST.search(wording):
        return "tr" if TURKISH_WORDING.search(wording) else "en"
    return None


def missing_metric_language(question: str, context: list[str] | None = None) -> Language | None:
    """Recognize an explicit request or a scope-only continuation of the same metric."""
    wording = _normalize(question).rstrip("?.!").strip()
    language = _explicit_metric(wording)
    if language is not None or not SCOPE_ONLY.fullmatch(wording):
        return language

    # A scope-only turn can inherit a metric, but never cross a newer substantive question.
    for earlier in reversed(context or []):
        previous = _normalize(earlier).rstrip("?.!").strip()
        if not SCOPE_ONLY.fullmatch(previous):
            language = _explicit_metric(previous)
            if language is not None and TURKISH_WORDING.search(wording):
                return "tr"
            if language is not None and wording.startswith(("what ", "how ", "and ", "for ", "in ", "compare ")):
                return "en"
            return language
    return None
