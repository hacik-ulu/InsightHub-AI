"""Load the bundled, bilingual synthetic policy corpus into PostgreSQL."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend import database
from backend.knowledge import EMBEDDING_MODEL, KnowledgeError, embed_texts, knowledge_client
from backend.knowledge_store import initialize_knowledge
from localization import Language

POLICY_DIRECTORY = Path(__file__).resolve().parents[1] / "sample_data" / "knowledge"
CHUNK_LIMIT = 900
CHUNK_VERSION = 1
LANGUAGES: tuple[Language, ...] = ("en", "tr")


@dataclass(frozen=True)
class DocumentChunk:
    language: Language
    title: str
    passage: str


def chunk_document(content: str) -> list[DocumentChunk]:
    """Split each language section into bounded policy paragraphs in file order."""
    chunks: list[DocumentChunk] = []
    sections = content.strip().split("\n## ")
    if len(sections) != 3 or not sections[0].startswith("# "):
        raise ValueError("Expected a title and English and Turkish sections.")
    for language, section in zip(LANGUAGES, sections[1:], strict=True):
        heading, _, body = section.partition("\n")
        prefix = f"{language} | "
        title = heading.removeprefix(prefix).strip()
        if not heading.startswith(prefix) or not title or not body.strip():
            raise ValueError("Expected a localized section title and policy text.")
        for paragraph in body.strip().split("\n\n"):
            remaining = " ".join(paragraph.split())
            while len(remaining) > CHUNK_LIMIT:
                split = remaining.rfind(" ", 0, CHUNK_LIMIT + 1)
                cut = split if split > 0 else CHUNK_LIMIT
                chunks.append(DocumentChunk(language, title, remaining[:cut]))
                remaining = remaining[cut:].lstrip()
            if remaining:
                chunks.append(DocumentChunk(language, title, remaining))
    return chunks


def ingest_document(path: Path) -> bool:
    """Atomically insert or refresh a policy, skipping duplicate embedding work."""
    content = path.read_text(encoding="utf-8")
    chunks = chunk_document(content)
    digest = hashlib.sha256(
        f"{CHUNK_VERSION}\n{content.strip()}".encode("utf-8")
    ).hexdigest()
    with database.session_scope() as session:
        # Serialize writers so concurrent imports check duplicates before their API call.
        session.execute(text("LOCK TABLE knowledge_documents IN SHARE ROW EXCLUSIVE MODE"))
        known = session.execute(text("""
            SELECT filename, content_hash, embedding_model
            FROM knowledge_documents
            WHERE filename = :filename OR content_hash = :digest
        """), {"filename": path.name, "digest": digest}).mappings().all()
        if any(row["content_hash"] == digest and (
            row["filename"] != path.name or row["embedding_model"] == EMBEDDING_MODEL
        ) for row in known):
            return False

        with knowledge_client() as client:
            vectors = embed_texts(client, [
                f"title: {chunk.title} | text: {chunk.passage}" for chunk in chunks
            ])

        session.execute(text("""
            INSERT INTO knowledge_documents (filename, content_hash, embedding_model)
            VALUES (:filename, :digest, :model)
            ON CONFLICT (filename) DO UPDATE
            SET content_hash = EXCLUDED.content_hash, embedding_model = EXCLUDED.embedding_model
        """), {"filename": path.name, "digest": digest, "model": EMBEDDING_MODEL})
        session.execute(text(
            "DELETE FROM knowledge_chunks WHERE filename = :filename"
        ), {"filename": path.name})
        session.execute(text("""
            INSERT INTO knowledge_chunks (filename, position, language, title, passage, embedding)
            VALUES (:filename, :position, :language, :title, :passage, CAST(:embedding AS vector))
        """), [
            {
                "filename": path.name, "position": position, "language": chunk.language,
                "title": chunk.title, "passage": chunk.passage, "embedding": str(vector),
            }
            for position, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ])
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema-only", action="store_true", help="Create tables without calling Gemini.")
    options = parser.parse_args()
    try:
        version = initialize_knowledge()
        print(f"pgvector {version}; knowledge schema ready.")
        if not options.schema_only:
            for path in sorted(POLICY_DIRECTORY.glob("*.md")):
                result = "indexed" if ingest_document(path) else "already indexed"
                print(f"{path.name}: {result}")
    except (database.DatabaseConfigurationError, SQLAlchemyError, OSError, ValueError, KnowledgeError):
        parser.exit(1, "Knowledge indexing failed. Check database access, policy files and Gemini configuration.\n")


if __name__ == "__main__":
    main()
