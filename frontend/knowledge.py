"""Streamlit page for the synthetic policy corpus."""

import streamlit as st

from frontend.api_client import KnowledgeRequestError, ask_knowledge_question
from frontend.ui import current_language, page_heading
from localization import translate


def render_knowledge() -> None:
    """Ask one policy question and display its answer and source documents."""
    language = current_language()
    page_heading(
        "knowledge", translate("Knowledge Assistant", language),
        translate("Ask about returns, sales targets, or inventory procedures.", language),
    )
    with st.container(border=True, key="knowledge-question"):
        with st.form("policy-question"):
            question = st.text_area(translate("Policy question", language), max_chars=500)
            submitted = st.form_submit_button(
                translate("Ask Knowledge Assistant", language), type="primary", icon=":material/search:",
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
