"""PostgreSQL storage and exact cosine search for the knowledge corpus."""

import json
from dataclasses import dataclass

from sqlalchemy import text

from backend import database
from localization import Language

EMBEDDING_DIMENSION = 768

_SCHEMA = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE IF NOT EXISTS knowledge_documents (
        filename text PRIMARY KEY,
        content_hash text NOT NULL UNIQUE,
        embedding_model text NOT NULL
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS knowledge_chunks (
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        filename text NOT NULL REFERENCES knowledge_documents(filename) ON DELETE CASCADE,
        position integer NOT NULL,
        language text NOT NULL CHECK (language IN ('en', 'tr')),
        title text NOT NULL,
        passage text NOT NULL,
        embedding vector({EMBEDDING_DIMENSION}) NOT NULL,
        UNIQUE (filename, position)
    )
    """,
)


@dataclass(frozen=True)
class Passage:
    id: int
    filename: str
    title: str
    passage: str


def initialize_knowledge() -> str:
    """Enable pgvector and create only the knowledge tables."""
    with database.session_scope() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(716034282)"))
        for statement in _SCHEMA:
            session.execute(text(statement))
        return session.execute(text(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        )).scalar_one()


def retrieve_passages(
    vector: list[float], model: str, language: Language, *, minimum: float, limit: int,
) -> list[Passage]:
    """Return the nearest passages above the configured cosine similarity floor."""
    statement = text("""
        SELECT c.id, c.filename, c.title, c.passage
        FROM knowledge_chunks AS c
        JOIN knowledge_documents AS d ON d.filename = c.filename
        WHERE d.embedding_model = :model AND c.language = :language
          AND (c.embedding <=> CAST(:vector AS vector)) <= :distance
        ORDER BY (c.embedding <=> CAST(:vector AS vector)), c.id
        LIMIT :limit
    """)
    with database.session_scope() as session:
        rows = session.execute(statement, {
            "vector": json.dumps(vector, allow_nan=False), "model": model,
            "language": language, "distance": 1 - minimum, "limit": limit,
        })
        return [Passage(**row) for row in rows.mappings()]
