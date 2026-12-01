"""Streamlit page for questions about sales saved in PostgreSQL."""

import streamlit as st

from frontend.api_client import AnalystReply, AnalystRequestError, ask_sales_question
from frontend.ui import current_language, localized_table, page_heading
from localization import COLUMN_LABELS, format_analysis_answer, translate

EXAMPLES = (
    "What was total revenue in 2025?",
    "Which product sold the most units?",
    "Which are the top 3 categories by revenue?",
    "What percentage of total revenue comes from Marmara?",
)
REPLY_KEY = "analyst_reply"


def render_ai_analyst() -> None:
    """Collect a question and present the API's answer and evidence."""
    language = current_language()
    page_heading(
        "analyst", translate("AI Data Analyst", language),
        translate("Ask about saved sales in Turkish or English.", language),
    )
    with st.container(border=True, key="analyst-question"):
        with st.form("sales-question"):
            question = st.text_area(
                translate("Sales question", language), key="analyst_question", max_chars=500,
                placeholder=translate("What was total revenue?", language),
            )
            submitted = st.form_submit_button(
                translate("Ask Analyst", language), type="primary", icon=":material/auto_awesome:",
            )
        with st.expander(translate("Example questions", language)):
            for example in EXAMPLES:
                st.text(translate(example, language))

    if submitted:
        st.session_state.pop(REPLY_KEY, None)
        if not question.strip():
            st.warning(translate("Enter a question to continue.", language))
            return

        try:
            with st.spinner(translate("Analyzing your question…", language)):
                st.session_state[REPLY_KEY] = ask_sales_question(question.strip(), language)
        except AnalystRequestError as error:
            if error.outcome in {"missing_data", "unsupported"}:
                st.info(str(error))
            else:
                st.error(str(error))
            return

    reply: AnalystReply | None = st.session_state.get(REPLY_KEY)
    if reply is None:
        return

    results = [reply["analysis"], *reply.get("additional_analyses", [])]
    plans = [item.get("plan") for item in results]
    answers = [
        format_analysis_answer(
            plan, item["rows"], language, outcome=item.get("outcome"), comparison=item.get("comparison"),
        )
        for plan, item in zip(plans, results, strict=True) if plan is not None
    ]
    with st.container(border=True, key="analyst-answer"):
        st.subheader(translate("Answer", language), anchor=False)
        st.text("\n".join(answers) if len(answers) == len(results) else reply["answer"])
        for result in results:
            if result["rows"]:
                localized_table(
                    result["rows"], language,
                    column_config={key: translate(label, language) for key, label in COLUMN_LABELS.items()},
                )
            if result.get("truncated"):
                st.caption(translate("Only 50 groups are shown. Add a filter to narrow the result.", language))
