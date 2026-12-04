"""Session-local chat rendering and bounded request context for both assistants."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import streamlit as st

from conversation import MAX_CONTEXT_LENGTH, MAX_CONTEXT_QUESTIONS, MAX_QUESTION_LENGTH
from frontend.api_client import ChatRequestError
from localization import Language, translate

MAX_CHAT_TURNS = 30


@dataclass
class ChatTurn[Reply]:
    question: str
    language: Language
    reply: Reply | None = None
    error: str | None = None
    outcome: str | None = None


class AskQuestion[Reply](Protocol):
    def __call__(self, question: str, language: Language, *, context: list[str]) -> Reply: ...


def recent_questions(turns: Sequence[ChatTurn]) -> list[str]:
    """Take a contiguous recent window of user questions from completed requests."""
    selected: list[str] = []
    size = 0
    for turn in reversed(turns):
        if turn.reply is None:
            continue
        size += len(turn.question)
        if len(selected) == MAX_CONTEXT_QUESTIONS or size > MAX_CONTEXT_LENGTH:
            break
        selected.append(turn.question)
    return selected[::-1]


def _clear_chat(history_key: str, input_key: str, reset: Callable[[], None] | None) -> None:
    st.session_state[history_key] = []
    st.session_state[input_key] = ""
    if reset is not None:
        reset()


def _render_assistant[Reply](
    turn: ChatTurn[Reply], language: Language, show_reply: Callable[[Reply, Language, Language], None],
) -> None:
    if turn.reply is not None:
        show_reply(turn.reply, language, turn.language)
    elif turn.error:
        if turn.outcome in {"missing_data", "unsupported"}:
            st.info(turn.error)
        else:
            st.error(turn.error)


def render_chat[Reply](
    page: str,
    language: Language,
    examples: tuple[str, ...],
    placeholder: str,
    loading: str,
    ask: AskQuestion[Reply],
    show_reply: Callable[[Reply, Language, Language], None],
    *,
    use_question_history: bool = True,
    reset: Callable[[], None] | None = None,
) -> None:
    """Render one page's conversation and submit only explicit chat input events."""
    history_key = f"{page}_chat_history"
    input_key = f"{page}_chat_input"
    turns: list[ChatTurn[Reply]] = st.session_state.setdefault(history_key, [])
    with st.container(border=True, key=f"{page}-question"):
        st.button(
            translate("New Chat", language), key=f"{page}_new_chat", icon=":material/add_comment:",
            on_click=_clear_chat, args=(history_key, input_key, reset),
        )
        with st.expander(translate("Example questions", language)):
            for index, example in enumerate(examples):
                label = translate(example, language)
                st.button(
                    label, key=f"{page}_example_{index}", width="stretch",
                    on_click=st.session_state.__setitem__, args=(input_key, label),
                )

    transcript = st.container(key=f"{page}-transcript")
    question = st.chat_input(translate(placeholder, language), key=input_key, max_chars=MAX_QUESTION_LENGTH)
    question = (question or "").strip()
    with transcript:
        # Reserve room for a new turn so the visible and stored history have the same limit.
        displayed = turns[-(MAX_CHAT_TURNS - 1):] if question else turns
        for turn in displayed:
            with st.chat_message("user"):
                st.text(turn.question)
            with st.chat_message("assistant"):
                _render_assistant(turn, language, show_reply)

        if question:
            with st.chat_message("user"):
                st.text(question)
            turn = ChatTurn[Reply](question, language)
            with st.chat_message("assistant"):
                try:
                    with st.spinner(translate(loading, language)):
                        context = recent_questions(turns) if use_question_history else []
                        turn.reply = ask(question, language, context=context)
                except ChatRequestError as error:
                    turn.error = str(error)
                    turn.outcome = error.outcome
                _render_assistant(turn, language, show_reply)
            turns.append(turn)
            del turns[:-MAX_CHAT_TURNS]
