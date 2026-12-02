"""Streamlit workspace for InsightHub AI."""

from functools import partial

import streamlit as st

from frontend.ai_analyst import render_ai_analyst
from frontend.api_client import is_backend_online
from frontend.data_quality import render_data_quality
from frontend.knowledge import render_knowledge
from frontend.sales_analytics import render_sales_analytics
from frontend.ui import LANGUAGE_KEY, current_language, load_workspace_styles, sidebar_brand
from localization import LANGUAGE_OPTIONS, translate


def main() -> None:
    """Render the workspace navigation and the selected section."""
    st.set_page_config(
        page_title="InsightHub AI",
        page_icon=":material/insights:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    language = current_language()
    data_quality = st.Page(
        render_data_quality,
        title=translate("Data Quality", language),
        icon=":material/fact_check:",
        default=True,
    )
    pages = [
        data_quality,
        st.Page(
            partial(render_sales_analytics, data_quality),
            title=translate("Sales Analytics", language),
            icon=":material/monitoring:",
            url_path="sales-analytics",
        ),
        st.Page(
            render_ai_analyst,
            title=translate("AI Data Analyst", language),
            icon=":material/auto_awesome:",
            url_path="ai-data-analyst",
        ),
        st.Page(
            render_knowledge,
            title=translate("Knowledge Assistant", language),
            icon=":material/menu_book:",
            url_path="knowledge-assistant",
        ),
    ]
    selected_page = st.navigation(pages, position="hidden")
    load_workspace_styles()

    with st.sidebar:
        sidebar_brand(language)
        st.divider()
        with st.container(key="sidebar-nav", gap="xxsmall"):
            st.caption(translate("Workspace", language))
            for page in pages:
                st.page_link(page, width="stretch")
        st.selectbox(
            translate("Language", language), tuple(LANGUAGE_OPTIONS),
            format_func=LANGUAGE_OPTIONS.__getitem__, key=LANGUAGE_KEY,
        )
        with st.container(key="sidebar-status", border=True):
            if is_backend_online():
                st.badge(translate("Backend: Online", language), color="green", icon=":material/cloud_done:")
            else:
                st.badge(translate("Backend: Offline", language), color="red", icon=":material/cloud_off:")

    selected_page.run()


if __name__ == "__main__":
    main()
