"""Streamlit page for questions about sales saved in PostgreSQL."""

from collections.abc import Mapping
from uuid import uuid4

import pandas as pd
import streamlit as st

from conversation import SalesConversation
from frontend.api_client import AnalystReply, AnalystRequestError, AnalystResult, ask_sales_question
from frontend.chat import render_chat
from frontend.sales_session import SALES_SESSION_KEY, active_dataset, reset_sales_dataset
from frontend.ui import current_language, localized_table, page_heading
from localization import (
    ANALYSIS_SEPARATOR, COLUMN_LABELS, MEASURE_UNITS, Language, clarification_message,
    format_analysis_answer, format_period, translate,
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
    clarification = reply.get("clarification")
    answers = []
    for item in [reply["analysis"], *reply.get("additional_analyses", [])]:
        plan = item.get("plan")
        comparison = item.get("comparison")
        if not plan or (
            item["rows"] and plan.get("operation") in {"group_comparison", "period_comparison", "percentage_change"}
            and not comparison
        ):
            return reply["answer"]
        if clarification and plan.get("operation") == "clarify" and plan.get("reason") == clarification["reason"]:
            continue
        answers.append(format_analysis_answer(
            plan, item["rows"], language, outcome=item.get("outcome"), comparison=comparison,
            changes=item.get("changes"), anomaly_status=item.get("anomaly_status"),
            evidence=item.get("evidence"), truncated=item.get("truncated", False),
        ))
    if clarification:
        answers.append(clarification_message(clarification["reason"], clarification["options"], language))
    return ANALYSIS_SEPARATOR.join(answers)


def _render_analysis(result: AnalystResult, language: Language) -> None:
    plan = result.get("plan", {})
    spec = plan.get("semantic")
    units = {}
    labels = {key: translate(label, language) for key, label in COLUMN_LABELS.items()}
    if isinstance(spec, Mapping):
        anomaly = spec.get("anomaly_measure")
        if anomaly in MEASURE_UNITS:
            units["anomaly_change"] = MEASURE_UNITS[anomaly]
        dimensions = spec.get("dimensions", [])
        rows = result["rows"]
        if spec.get("comparison") and dimensions:
            for metric in spec["measures"]:
                unit = MEASURE_UNITS[metric]
                for suffix, label, display_unit in (
                    ("baseline", "{metric} (baseline)", unit),
                    ("current", "{metric} (current)", unit),
                    ("difference", "{metric} (change)", unit),
                    ("percentage_change", "{metric} (% change)", "percent"),
                    ("percentage_points", "{metric} (percentage points)", "decimal"),
                ):
                    key = f"{metric}_{suffix}"
                    labels[key] = translate(label, language, metric=labels[metric])
                    units[key] = display_unit
        if (
            len(rows) > 1 and len(dimensions) == 1 and dimensions[0] in {"day", "month", "quarter", "half_year", "year"}
            and not (spec.get("order_by") or spec.get("sort_keys"))
        ):
            grain, measure = dimensions[0], spec["measures"][0]
            observed = [row for row in rows if grain in row and measure in row]
            if len(observed) > 1:
                chart = pd.DataFrame({
                    "period": [format_period(row[grain], language) for row in observed],
                    "value": [float(row[measure]) for row in observed],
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
        column_config=labels,
    )


def _render_reply(reply: AnalystReply, language: Language, original_language: Language) -> None:
    """Show the answer and the tables that support it."""
    results: list[AnalystResult] = [reply["analysis"], *reply.get("additional_analyses", [])]
    st.text(_display_answer(reply, language, original_language))
    for result in results:
        if result["rows"]:
            _render_analysis(result, language)
        if result.get("truncated") and not result.get("evidence"):
            st.caption(translate("Only 50 groups are shown. Add a filter to narrow the result.", language))


def _ask_in_session(question: str, language: Language, *, context: list[str]) -> AnalystReply:
    session = st.session_state.get(SALES_SESSION_KEY)
    if session is None:
        session = SalesConversation(session_id=uuid4())
        st.session_state[SALES_SESSION_KEY] = session
    try:
        reply = ask_sales_question(question, language, conversation=session, dataset_token=active_dataset())
    except AnalystRequestError as error:
        if error.code == "dataset_expired":
            reset_sales_dataset()
        elif error.code in {"sales_state_expired", "sales_state_invalid"}:
            st.session_state.pop(SALES_SESSION_KEY, None)
        raise
    token = reply.get("conversation_token")
    if isinstance(token, str):
        st.session_state[SALES_SESSION_KEY] = SalesConversation(
            session_id=session.session_id, token=token,
        )
    return reply


def _reset_session() -> None:
    st.session_state.pop(SALES_SESSION_KEY, None)


def render_ai_analyst() -> None:
    """Render the sales conversation and its localized evidence."""
    language = current_language()
    active_dataset()
    page_heading(
        "analyst", translate("AI Data Analyst", language),
        translate("Ask about saved sales in Turkish or English.", language),
    )
    render_chat(
        "analyst", language, EXAMPLES, "What was total revenue?", "Analyzing your question…",
        _ask_in_session, _render_reply, use_question_history=False, reset=_reset_session,
    )
