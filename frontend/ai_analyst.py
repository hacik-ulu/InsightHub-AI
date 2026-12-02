"""Streamlit page for questions about sales saved in PostgreSQL."""

import streamlit as st

from frontend.api_client import AnalystReply, ask_sales_question
from frontend.chat import render_chat
from frontend.ui import current_language, localized_table, page_heading
from localization import ANALYSIS_SEPARATOR, COLUMN_LABELS, Language, format_analysis_answer, translate

EXAMPLES = (
    "What was total revenue in 2025?",
    "Which product sold the most units?",
    "Which are the top 3 categories by revenue?",
    "What percentage of total revenue comes from Marmara?",
)


def _display_answer(reply: AnalystReply, language: Language, original_language: Language) -> str:
    """Use the authoritative API answer and relocalize complete cached evidence."""
    if language == original_language:
        return reply["answer"]
    answers = []
    for item in [reply["analysis"], *reply.get("additional_analyses", [])]:
        plan = item.get("plan")
        comparison = item.get("comparison")
        if not plan or (
            item["rows"] and plan.get("operation") in {"group_comparison", "period_comparison", "percentage_change"}
            and not comparison
        ):
            return reply["answer"]
        answers.append(format_analysis_answer(
            plan, item["rows"], language, outcome=item.get("outcome"), comparison=comparison,
        ))
    return ANALYSIS_SEPARATOR.join(answers)


def _render_reply(reply: AnalystReply, language: Language, original_language: Language) -> None:
    """Show the answer and the tables that support it."""
    results = [reply["analysis"], *reply.get("additional_analyses", [])]
    st.text(_display_answer(reply, language, original_language))
    for result in results:
        if result["rows"]:
            localized_table(
                result["rows"], language,
                column_config={key: translate(label, language) for key, label in COLUMN_LABELS.items()},
            )
        if result.get("truncated"):
            st.caption(translate("Only 50 groups are shown. Add a filter to narrow the result.", language))


def render_ai_analyst() -> None:
    """Render the sales conversation and its localized evidence."""
    language = current_language()
    page_heading(
        "analyst", translate("AI Data Analyst", language),
        translate("Ask about saved sales in Turkish or English.", language),
    )
    render_chat(
        "analyst", language, EXAMPLES, "What was total revenue?", "Analyzing your question…",
        ask_sales_question, _render_reply,
    )
