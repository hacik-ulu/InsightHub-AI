"""Shared limits and validation for optional conversation context."""

from typing import Annotated

from pydantic import AfterValidator, Field, StringConstraints

MAX_QUESTION_LENGTH = 500
MAX_CONTEXT_QUESTIONS = 4
MAX_CONTEXT_LENGTH = 1600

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
