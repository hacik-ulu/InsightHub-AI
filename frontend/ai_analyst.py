"""Streamlit page for questions about sales saved in PostgreSQL."""

from collections.abc import Mapping

import pandas as pd
import streamlit as st

from frontend.api_client import AnalystReply, AnalystResult, ask_sales_question
from frontend.chat import render_chat
from frontend.ui import current_language, localized_table, page_heading
from localization import (
    ANALYSIS_SEPARATOR, COLUMN_LABELS, MEASURE_UNITS, Language, format_analysis_answer, format_period, translate,
)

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
            changes=item.get("changes"), anomaly_status=item.get("anomaly_status"),
        ))
    return ANALYSIS_SEPARATOR.join(answers)


def _render_analysis(result: AnalystResult, language: Language) -> None:
    plan = result.get("plan", {})
    spec = plan.get("semantic")
    units = {}
    if isinstance(spec, Mapping):
        anomaly = spec.get("anomaly_measure")
        if anomaly in MEASURE_UNITS:
            units["anomaly_change"] = MEASURE_UNITS[anomaly]
        dimensions = spec.get("dimensions", [])
        rows = result["rows"]
        if (
            len(rows) > 1 and len(dimensions) == 1 and dimensions[0] in {"day", "month", "quarter", "half_year", "year"}
            and not spec.get("order_by")
        ):
            grain, measure = dimensions[0], spec["measures"][0]
            chart = pd.DataFrame({
                "period": [format_period(row[grain], language) for row in rows],
                "value": [float(row[measure]) for row in rows],
            })
            st.vega_lite_chart(chart, {
                "mark": {"type": "line", "point": True},
                "encoding": {
                    "x": {"field": "period", "type": "ordinal", "sort": None,
                          "title": translate(COLUMN_LABELS[grain], language)},
                    "y": {"field": "value", "type": "quantitative",
                          "title": translate(COLUMN_LABELS[measure], language)},
                },
            })
    localized_table(
        result["rows"], language, units=units,
        column_config={key: translate(label, language) for key, label in COLUMN_LABELS.items()},
    )


def _render_reply(reply: AnalystReply, language: Language, original_language: Language) -> None:
    """Show the answer and the tables that support it."""
    results: list[AnalystResult] = [reply["analysis"], *reply.get("additional_analyses", [])]
    st.text(_display_answer(reply, language, original_language))
    for result in results:
        if result["rows"]:
            _render_analysis(result, language)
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
