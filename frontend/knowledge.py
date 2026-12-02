"""Streamlit page for the synthetic policy corpus."""

import streamlit as st

from frontend.api_client import KnowledgeReply, ask_knowledge_question
from frontend.chat import render_chat
from frontend.ui import current_language, page_heading
from localization import Language, translate

EXAMPLES = (
    "How many days do I have to request a standard product return?",
    "What conditions must be met to return a product?",
    "What happens if sales target attainment falls below 90%?",
    "How often are high-turnover items counted?",
    "What should be done if an inventory count reveals a discrepancy?",
)


def _render_reply(reply: KnowledgeReply, language: Language, _original_language: Language) -> None:
    """Show the source-backed answer in its original language."""
    if reply["status"] == "insufficient_information":
        st.info(reply["answer"])
        return

    st.text(reply["answer"])
    st.caption(translate("Source documents", language))
    documents = {source["document"]: source["title"] for source in reply["sources"]}
    for filename, title in documents.items():
        st.text(f"{title} · {filename}")


def render_knowledge() -> None:
    """Render the policy conversation and its source documents."""
    language = current_language()
    page_heading(
        "knowledge", translate("Knowledge Assistant", language),
        translate("Ask about returns, sales targets, or inventory procedures.", language),
    )
    render_chat(
        "knowledge", language, EXAMPLES, "What policy would you like to ask about?",
        "Searching policy documents…", ask_knowledge_question, _render_reply,
    )
