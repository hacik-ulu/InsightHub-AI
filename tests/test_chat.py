"""Test session-local transcripts and bounds on contextual requests."""

from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from frontend.chat import ChatTurn, recent_questions
from frontend.ui import LANGUAGE_KEY

KNOWLEDGE_REPLY = {"status": "answered", "answer": "Stored excerpt", "sources": []}
ANALYST_REPLY = {
    "answer": "Computed result",
    "analysis": {"status": "ok", "currency": "TRY", "rows": [], "truncated": False},
    "conversation_token": "server-issued-scope",
}


def _open_page(ui: AppTest, title: str) -> None:
    # AppTest's public switch_page only accepts file-based pages.
    ui._page_hash = next(link.proto.page_script_hash for link in ui.sidebar.page_link if link.value == title)
    ui.run()
    assert not ui.exception


def test_histories_survive_reruns_and_are_independent(monkeypatch):
    post = Mock()

    def respond(url, **_):
        return Mock(status_code=200, **{
            "json.return_value": KNOWLEDGE_REPLY if url.endswith("/knowledge/ask") else ANALYST_REPLY,
        })

    post.side_effect = respond
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("frontend.app.is_backend_online", lambda: True)
    ui = AppTest.from_string("from frontend.app import main\nmain()").run()

    _open_page(ui, "AI Data Analyst")
    ui.chat_input[0].set_value("January 2025 revenue?").run()
    ui.chat_input[0].set_value("And February?").run()
    body = post.call_args.kwargs["json"]
    assert set(body) == {"question", "language", "conversation"}
    assert body["question"] == "And February?"
    session_id = post.call_args_list[0].kwargs["json"]["conversation"]["session_id"]
    assert body["conversation"] == {"session_id": session_id, "token": "server-issued-scope"}
    assert [message.proto.name for message in ui.chat_message] == ["user", "assistant"] * 2
    assert [item.value for item in ui.text] == [
        "January 2025 revenue?", "Computed result", "And February?", "Computed result",
    ]

    _open_page(ui, "Knowledge Assistant")
    assert not ui.chat_message
    ui.chat_input[0].set_value("What is the return window?").run()
    assert post.call_args.kwargs["json"] == {"question": "What is the return window?", "language": "en"}
    _open_page(ui, "AI Data Analyst")
    assert len(ui.chat_message) == 4
    ui.button(key="analyst_new_chat").click().run()
    assert not ui.chat_message
    assert len(ui.session_state["knowledge_chat_history"]) == 1

    ui.chat_input[0].set_value("What were total sales?").run()
    assert "context" not in post.call_args.kwargs["json"]
    new_conversation = post.call_args.kwargs["json"]["conversation"]
    assert new_conversation["session_id"] != session_id
    assert "token" not in new_conversation
    _open_page(ui, "Knowledge Assistant")
    assert len(ui.chat_message) == 2
    assert post.call_count == 4


def test_chat_errors_persist_and_separate_browser_sessions_do_not_share_history(monkeypatch):
    post = Mock(side_effect=[
        Mock(status_code=503), Mock(status_code=200, **{"json.return_value": KNOWLEDGE_REPLY}),
    ])
    monkeypatch.setattr("requests.post", post)
    script = "from frontend.knowledge import render_knowledge\nrender_knowledge()"
    ui = AppTest.from_string(script)
    ui.session_state[LANGUAGE_KEY] = "tr"
    ui.run()

    assert ui.button(key="knowledge_new_chat").label == "Yeni Sohbet"
    ui.chat_input[0].set_value("İade koşulları nedir?").run()
    assert "geçici olarak kullanılamıyor" in ui.error[0].value
    ui.run()
    assert post.call_count == 1
    assert len(ui.chat_message) == 2
    assert "geçici olarak kullanılamıyor" in ui.error[0].value
    assert not AppTest.from_string(script).run().chat_message

    ui.chat_input[0].set_value("İade süresi nedir?").run()
    assert post.call_args.kwargs["json"] == {"question": "İade süresi nedir?", "language": "tr"}
    assert len(ui.chat_message) == 4
    assert "Stored excerpt" in [text.value for text in ui.text]


def test_recent_questions_respect_turn_count_and_character_budget():
    def completed(question: str) -> ChatTurn[str]:
        return ChatTurn(question, "en", reply="Assistant content must stay local.")

    assert recent_questions([completed(str(index)) for index in range(6)]) == ["2", "3", "4", "5"]
    older = completed("a" * 500)
    remaining = [completed(letter * 500) for letter in "bcd"]
    failed = ChatTurn("Failed question", "en", error="Transport error")
    assert recent_questions([older, *remaining, failed]) == [turn.question for turn in remaining]


@pytest.mark.parametrize("endpoint", ["/ai/ask", "/knowledge/ask"])
@pytest.mark.parametrize("context", [["x"] * 5, ["a" * 500] * 4, ["a" * 501], ["   "], [{"role": "assistant"}]])
def test_api_validates_context_before_processing(authenticated_client, endpoint, context):
    response = authenticated_client.post(endpoint, json={"question": "What about it?", "context": context})
    assert response.status_code == 422
    assert "context" in response.json()["detail"][0]["loc"]
