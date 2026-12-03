"""Shared limits and validation for optional conversation context."""

from typing import Annotated

from pydantic import UUID4, AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

MAX_QUESTION_LENGTH = 500
MAX_CONTEXT_QUESTIONS = 4
MAX_CONTEXT_LENGTH = 1600
MAX_SALES_TOKEN_LENGTH = 196608
SALES_READ_TIMEOUT_SECONDS = 30

QuestionText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)
]


def _validate_context_size(questions: list[str]) -> list[str]:
    if sum(map(len, questions)) > MAX_CONTEXT_LENGTH:
        raise ValueError("Conversation context exceeds the character limit.")
    return questions


ConversationContext = Annotated[
    list[QuestionText], Field(max_length=MAX_CONTEXT_QUESTIONS), AfterValidator(_validate_context_size)
]


class SalesConversation(BaseModel):
    """Transport for one browser session's backend-issued sales state."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID4
    token: Annotated[
        str, StringConstraints(min_length=1, max_length=MAX_SALES_TOKEN_LENGTH),
    ] | None = None
