"""Shared presentation components for the InsightHub workspace."""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from localization import (
    DEFAULT_LANGUAGE, Language, format_currency, format_month, format_number,
    format_percent, format_period, localize_label, translate,
)

BLUE = "#2457DC"
NAVY = "#14213D"
MUTED = "#526480"
BORDER = "#E2E9F2"
CHART_COLORS = (BLUE, "#173774", "#477EEA", "#659FE8", "#8CB9F1", "#52689F")
STYLESHEET = Path(__file__).with_name("workspace.css")
LANGUAGE_KEY = "workspace_language"


def current_language() -> Language:
    return "tr" if st.session_state.get(LANGUAGE_KEY) == "tr" else DEFAULT_LANGUAGE


def load_workspace_styles() -> None:
    """Apply the shared stylesheet without injecting JavaScript."""
    st.html(STYLESHEET)


def sidebar_brand(language: Language) -> None:
    """Render a compact InsightHub AI wordmark above the navigation."""
    st.html(
        '<div class="ih-brand">'
        '<span class="ih-mark" aria-hidden="true">IH</span>'
        '<div><strong>InsightHub <span>AI</span></strong>'
        f'<small>{translate("Business Intelligence", language)}</small></div></div>'
    )


def page_heading(key: str, title: str, description: str) -> None:
    """Show a concise title and description for a workspace page."""
    with st.container(key=f"heading-{key}", gap="xxsmall"):
        st.subheader(title, anchor=False)
        st.caption(description)


def metric_card(
    key: str, label: str, value: str, icon: str, *, progress: float | None = None
) -> None:
    """Render a native metric with an optional progress indicator."""
    with st.container(key=f"metric-{key}", border=True, gap="xxsmall"):
        st.metric(label, value, icon=f":material/{icon}:")
        if progress is not None:
            st.progress(progress)


def localized_table(
    rows: Sequence[Mapping[str, object]], language: Language, **options: Any,
) -> None:
    """Give Streamlit numeric cells for sorting and separately formatted display values."""
    frame = pd.DataFrame(rows)
    columns = set(frame.columns)
    formats = {}
    for column in ("category", "region"):
        if column in columns:
            frame[column] = [localize_label(column, value, language) for value in frame[column]]
    if "month" in columns:
        formats["month"] = lambda value: format_month(value, language)
    if "period" in columns:
        formats["period"] = lambda value: format_period(value, language)
    currencies = ("revenue", "total_revenue", "unit_price", "average_order_value")
    for column in (*currencies, "percentage_share", "units_sold", "quantity", "order_count"):
        if column in columns:
            frame[column] = frame[column].map(lambda value: Decimal(str(value)))
    for column in currencies:
        if column in columns:
            formats[column] = lambda value: format_currency(value, language)
    for column in ("row_number", "units_sold", "quantity", "order_count"):
        if column in columns:
            formats[column] = lambda value: format_number(value, language)
    if "percentage_share" in columns:
        formats["percentage_share"] = lambda value: format_percent(value, language)
    st.dataframe(frame.style.format(formats), hide_index=True, **options)
