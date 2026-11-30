"""Streamlit workspace for InsightHub AI."""

from functools import partial

import streamlit as st

from frontend.ai_analyst import render_ai_analyst
from frontend.api_client import is_backend_online
from frontend.data_quality import render_data_quality
from frontend.sales_analytics import render_sales_analytics
from frontend.ui import load_workspace_styles, sidebar_brand


def main() -> None:
    """Render the workspace navigation and the selected section."""
    st.set_page_config(
        page_title="InsightHub AI",
        page_icon=":material/insights:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    data_quality = st.Page(
        render_data_quality,
        title="Data Quality",
        icon=":material/fact_check:",
    )
    pages = [
        data_quality,
        st.Page(
            partial(render_sales_analytics, data_quality),
            title="Sales Analytics",
            icon=":material/monitoring:",
            url_path="sales-analytics",
        ),
        st.Page(
            render_ai_analyst,
            title="AI Data Analyst",
            icon=":material/auto_awesome:",
            url_path="ai-data-analyst",
        ),
    ]
    selected_page = st.navigation(pages, position="hidden")
    load_workspace_styles()

    with st.sidebar:
        sidebar_brand()
        st.divider()
        with st.container(key="sidebar-nav", gap="xxsmall"):
            st.caption("Workspace")
            for page in pages:
                st.page_link(page, width="stretch")
        with st.container(key="sidebar-status", border=True):
            if is_backend_online():
                st.badge("Backend: Online", color="green", icon=":material/cloud_done:")
            else:
                st.badge("Backend: Offline", color="red", icon=":material/cloud_off:")

    selected_page.run()


if __name__ == "__main__":
    main()
