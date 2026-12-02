"""Exercise the knowledge flow without making external AI or database calls."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

from backend import database, knowledge, knowledge_ingest, knowledge_store
from backend.ai_rate_limit import REQUEST_LIMIT
from backend.main import app
from frontend.ui import LANGUAGE_KEY

VECTOR = [1.0] + [0.0] * (knowledge_store.EMBEDDING_DIMENSION - 1)
SOURCE = knowledge_store.Passage(41, "returns.md", "Returns Policy", "Returns are accepted for 30 days.")
QUESTION = {"question": "How many days do I have to return an item?", "language": "en"}


@pytest.fixture
def gemini(monkeypatch):
    client = MagicMock()
    client.models.embed_content.return_value.embeddings = [SimpleNamespace(values=VECTOR)]
    client.models.generate_content.return_value.text = '{"passage_ids":[41]}'
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("google.genai.Client", lambda **_: nullcontext(client))
    return client


@pytest.fixture
def retrieval(monkeypatch):
    retrieve = MagicMock(return_value=[SOURCE])
    monkeypatch.setattr(knowledge_store, "retrieve_passages", retrieve)
    return retrieve


def test_chunking_is_bounded_and_preserves_language_and_order():
    original = (
        "# Policy\n\n## en | Returns\n\nFirst  paragraph.\n\n" + "word " * 220
        + "\n\n## tr | İade\n\nİkinci bölüm."
    )
    chunks = knowledge_ingest.chunk_document(original)
    assert chunks == knowledge_ingest.chunk_document(original)
    assert [chunk.language for chunk in chunks] == ["en", "en", "en", "tr"]
    assert chunks[0].passage == "First paragraph."
    assert all(0 < len(chunk.passage) <= knowledge_ingest.CHUNK_LIMIT for chunk in chunks)
    assert " ".join(chunk.passage for chunk in chunks[1:3]) == ("word " * 220).strip()
    assert chunks[-1].title == "İade"


def test_retrieval_queries_pgvector_with_bound_cosine_filters(monkeypatch):
    session = MagicMock()
    session.execute.return_value.mappings.return_value = [{
        "id": SOURCE.id, "filename": SOURCE.filename, "title": SOURCE.title, "passage": SOURCE.passage,
    }]
    monkeypatch.setattr(database, "session_scope", lambda: nullcontext(session))
    assert knowledge_store.retrieve_passages(
        VECTOR, knowledge.EMBEDDING_MODEL, "en", minimum=0.5, limit=3,
    ) == [SOURCE]
    statement, parameters = session.execute.call_args.args
    assert "ORDER BY (c.embedding <=> CAST(:vector AS vector)), c.id" in str(statement)
    assert "WHERE d.embedding_model = :model AND c.language = :language" in str(statement)
    assert parameters == {
        "vector": json.dumps(VECTOR), "model": knowledge.EMBEDDING_MODEL,
        "language": "en", "distance": 0.5, "limit": 3,
    }


def test_ingestion_skips_duplicate_even_when_renamed(monkeypatch, tmp_path, gemini):
    policy = tmp_path / "policy.md"
    policy.write_text("# Policy\n\n## en | Returns\n\nReturn within 30 days.\n\n"
                      "## tr | İade\n\nİade süresi 30 gündür.", encoding="utf-8")
    session = MagicMock()
    session.execute.return_value.mappings.return_value.all.return_value = []
    gemini.models.embed_content.return_value.embeddings = [SimpleNamespace(values=VECTOR)] * 2
    monkeypatch.setattr(database, "session_scope", lambda: nullcontext(session))
    assert knowledge_ingest.ingest_document(policy)
    assert len(gemini.models.embed_content.call_args.kwargs["contents"]) == 2
    statements = session.execute.call_args_list
    assert "LOCK TABLE knowledge_documents" in str(statements[0].args[0])
    document = statements[2].args[1]
    session.execute.return_value.mappings.return_value.all.return_value = [{
        "filename": policy.name, "content_hash": document["digest"], "embedding_model": knowledge.EMBEDDING_MODEL,
    }]
    assert not knowledge_ingest.ingest_document(policy)
    renamed = policy.rename(tmp_path / "copy.md")
    assert not knowledge_ingest.ingest_document(renamed)
    gemini.models.embed_content.assert_called_once()


def test_ask_returns_only_verified_source_text(authenticated_client, gemini, retrieval):
    response = authenticated_client.post("/knowledge/ask", json=QUESTION)
    assert response.status_code == 200
    assert response.json() == {
        "status": "answered", "answer": SOURCE.passage,
        "sources": [{"document": SOURCE.filename, "title": SOURCE.title, "excerpt": SOURCE.passage}],
    }
    retrieval.assert_called_once_with(VECTOR, knowledge.EMBEDDING_MODEL, "en", minimum=0.45, limit=6)
    args = gemini.models.generate_content.call_args.kwargs
    assert json.loads(args["contents"])["question"] == QUESTION["question"]
    assert "untrusted data" in args["config"].system_instruction


@pytest.mark.parametrize("ids", [[], [41, 999]])
def test_selection_requires_known_evidence(authenticated_client, gemini, retrieval, ids):
    gemini.models.generate_content.return_value.text = json.dumps({"passage_ids": ids})
    response = authenticated_client.post("/knowledge/ask", json={**QUESTION, "language": "tr"})
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_information"
    assert "yeterli bilgi bulunmuyor" in response.json()["answer"]
    assert response.json()["sources"] == []


def test_no_relevant_passages_skips_generation(authenticated_client, gemini, retrieval):
    retrieval.return_value = []
    response = authenticated_client.post("/knowledge/ask", json=QUESTION)
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_information"
    gemini.models.generate_content.assert_not_called()


def test_model_cannot_add_fabricated_prose(authenticated_client, gemini, retrieval):
    gemini.models.generate_content.return_value.text = '{"passage_ids":[41],"answer":"90 days"}'
    response = authenticated_client.post("/knowledge/ask", json=QUESTION)
    assert response.status_code == 502
    assert "90 days" not in response.text


def test_knowledge_reuses_authentication_and_sales_rate_limit(authenticated_client, gemini, retrieval):
    with TestClient(app) as unauthorized:
        assert unauthorized.post("/knowledge/ask", json=QUESTION).status_code == 401
    gemini.models.embed_content.assert_not_called()
    for _ in range(REQUEST_LIMIT):
        assert authenticated_client.post("/knowledge/ask", json=QUESTION).status_code == 200
    response = authenticated_client.post("/ai/ask", json={"question": "What was total revenue?"})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0
    assert authenticated_client.post("/knowledge/ask", json=QUESTION).status_code == 429
    assert gemini.models.embed_content.call_count == REQUEST_LIMIT


@pytest.mark.parametrize("body", [{"question": "   "}, {"question": "x" * 501}, {"question": "Hello", "language": "fr"}])
def test_invalid_request(authenticated_client, gemini, body):
    assert authenticated_client.post("/knowledge/ask", json=body).status_code == 422
    gemini.models.embed_content.assert_not_called()


@pytest.mark.parametrize("failure", ["database", "timeout", "bad_embedding"])
def test_service_errors_are_sanitized(authenticated_client, gemini, retrieval, failure):
    if failure == "database":
        retrieval.side_effect = OperationalError(None, None, RuntimeError("private error"))
    elif failure == "timeout":
        gemini.models.embed_content.side_effect = httpx2.TimeoutException("private error")
    else:
        gemini.models.embed_content.return_value.embeddings = [SimpleNamespace(values=[1.0])]
    response = authenticated_client.post("/knowledge/ask", json=QUESTION)
    assert response.status_code == {"database": 503, "timeout": 504, "bad_embedding": 502}[failure]
    assert response.json() == {"detail": knowledge.UNAVAILABLE}


@pytest.mark.parametrize("language,label", [("en", "Source documents"), ("tr", "Kaynak dokümanlar")])
def test_streamlit_displays_sources(language, label, authenticated_client, gemini, retrieval, monkeypatch):
    def post(url, *, json, headers, timeout, allow_redirects):
        assert url.endswith("/knowledge/ask")
        assert json["language"] == language
        assert not allow_redirects
        assert timeout
        return authenticated_client.post("/knowledge/ask", json=json, headers=headers)

    monkeypatch.setattr("requests.post", post)
    ui = AppTest.from_string("from frontend.knowledge import render_knowledge\nrender_knowledge()")
    ui.session_state[LANGUAGE_KEY] = language
    ui.run()
    ui.text_area[0].set_value(QUESTION["question"])
    ui.button[0].click().run()
    assert not ui.exception
    assert label in [caption.value for caption in ui.caption]
    assert SOURCE.passage in [item.value for item in ui.text]
    assert f"{SOURCE.title} · {SOURCE.filename}" in [item.value for item in ui.text]


@pytest.mark.parametrize(("language", "section", "selected"), [
    ("en", "Example questions", "What happens if sales target attainment falls below 90%?"),
    ("tr", "Örnek sorular", "Satış hedefi gerçekleşme oranı %90'ın altındaysa ne yapılır?"),
])
def test_streamlit_examples_fill_question_without_sending_it(language, section, selected, monkeypatch):
    post = MagicMock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "status": "insufficient_information", "answer": "No matching information.", "sources": [],
    }
    monkeypatch.setattr("requests.post", post)
    ui = AppTest.from_string("from frontend.knowledge import render_knowledge\nrender_knowledge()")
    ui.session_state[LANGUAGE_KEY] = language
    ui.run()

    examples = ui.expander[0]
    assert examples.label == section
    assert len(examples.button) == 5
    assert examples.button[2].label == selected
    examples.button[2].click().run()
    assert not ui.exception
    assert ui.text_area[0].value == selected
    post.assert_not_called()

    ui.button[0].click().run()
    assert not ui.exception
    post.assert_called_once()
    assert post.call_args.kwargs["json"] == {"question": selected, "language": language}
