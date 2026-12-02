"""Streamlit page for the synthetic policy corpus."""

import streamlit as st

from frontend.api_client import KnowledgeRequestError, ask_knowledge_question
from frontend.ui import current_language, page_heading
from localization import translate

QUESTION_KEY = "knowledge_question"
EXAMPLES = (
    "How many days do I have to request a standard product return?",
    "What conditions must be met to return a product?",
    "What happens if sales target attainment falls below 90%?",
    "How often are high-turnover items counted?",
    "What should be done if an inventory count reveals a discrepancy?",
)


def _select_example(question: str) -> None:
    """Fill the question field before Streamlit renders the form again."""
    st.session_state[QUESTION_KEY] = question


def render_knowledge() -> None:
    """Ask one policy question and display its answer and source documents."""
    language = current_language()
    page_heading(
        "knowledge", translate("Knowledge Assistant", language),
        translate("Ask about returns, sales targets, or inventory procedures.", language),
    )
    with st.container(border=True, key="knowledge-question"):
        with st.form("policy-question"):
            question = st.text_area(
                translate("Policy question", language), key=QUESTION_KEY, max_chars=500,
            )
            submitted = st.form_submit_button(
                translate("Ask Knowledge Assistant", language), type="primary", icon=":material/search:",
            )
        with st.expander(translate("Example questions", language)):
            for index, example in enumerate(EXAMPLES):
                label = translate(example, language)
                st.button(
                    label, key=f"knowledge_example_{index}", width="stretch",
                    on_click=_select_example, args=(label,),
                )
    if not submitted:
        return
    if not question.strip():
        st.warning(translate("Enter a question to continue.", language))
        return
    try:
        with st.spinner(translate("Searching policy documents…", language)):
            reply = ask_knowledge_question(question.strip(), language)
    except KnowledgeRequestError as error:
        st.error(str(error))
        return

    if reply["status"] == "insufficient_information":
        st.info(reply["answer"])
        return

    with st.container(border=True, key="knowledge-answer"):
        st.subheader(translate("Answer", language), anchor=False)
        st.text(reply["answer"])
        st.caption(translate("Source documents", language))
        documents = {source["document"]: source["title"] for source in reply["sources"]}
        for filename, title in documents.items():
            st.text(f"{title} · {filename}")
