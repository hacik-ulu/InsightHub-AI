"""Streamlit page for questions about sales saved in PostgreSQL."""

import streamlit as st

from frontend.api_client import AnalystRequestError, ask_sales_question
from frontend.ui import page_heading

EXAMPLES = (
    "2025 yılında toplam satış geliri neydi?",
    "En çok satan ürün hangisiydi?",
    "En çok ciro yapan ilk 3 kategori hangileri?",
    "What percentage of total revenue comes from Marmara?",
)


def render_ai_analyst() -> None:
    """Collect a question and present the API's answer and evidence."""
    page_heading(
        "analyst", "AI Data Analyst",
        "Ask about saved sales in Turkish or English.",
    )
    with st.container(border=True, key="analyst-question"):
        with st.form("sales-question"):
            question = st.text_area(
                "Sales question", max_chars=500, placeholder="What was total revenue?",
            )
            submitted = st.form_submit_button(
                "Ask Analyst", type="primary", icon=":material/auto_awesome:",
            )
        with st.expander("Example questions"):
            for example in EXAMPLES:
                st.text(example)

    if not submitted:
        return
    if not question.strip():
        st.warning("Enter a question to continue.")
        return

    try:
        with st.spinner("Analyzing your question…"):
            reply = ask_sales_question(question.strip())
    except AnalystRequestError as error:
        st.error(str(error))
        return

    with st.container(border=True, key="analyst-answer"):
        st.subheader("Answer", anchor=False)
        st.text(reply["answer"])
        for result in [reply["analysis"], *reply.get("additional_analyses", [])]:
            if result["rows"]:
                st.dataframe(
                    result["rows"], hide_index=True,
                    column_config={
                        "revenue": "Revenue (TRY)", "units_sold": "Units sold",
                        "product_name": "Product", "category": "Category",
                        "region": "Region", "month": "Month",
                        "total_revenue": "Total revenue (TRY)",
                        "percentage_share": "Share (%)",
                    },
                )
            if result.get("truncated"):
                st.caption("Only 50 groups are shown. Add a filter to narrow the result.")
