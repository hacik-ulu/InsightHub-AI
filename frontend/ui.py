"""Shared presentation components for the InsightHub workspace."""

from decimal import Decimal
from pathlib import Path

import streamlit as st

BLUE = "#2457DC"
NAVY = "#14213D"
MUTED = "#526480"
BORDER = "#E2E9F2"
CHART_COLORS = (BLUE, "#173774", "#477EEA", "#659FE8", "#8CB9F1", "#52689F")
STYLESHEET = Path(__file__).with_name("workspace.css")


def load_workspace_styles() -> None:
    """Apply the shared stylesheet without injecting JavaScript."""
    st.html(STYLESHEET)


def sidebar_brand() -> None:
    """Render a compact InsightHub AI wordmark above the navigation."""
    st.html(
        '<div class="ih-brand">'
        '<span class="ih-mark" aria-hidden="true">IH</span>'
        '<div><strong>InsightHub <span>AI</span></strong>'
        '<small>Business Intelligence</small></div></div>'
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


def format_count(count: int) -> str:
    return f"{count:,}"


def format_try(amount: float | str) -> str:
    return f"{Decimal(str(amount)):,.2f} TRY"
