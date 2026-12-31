from unittest.mock import Mock, patch

import psycopg
from fastapi.testclient import TestClient
from langchain_google_genai._common import GoogleGenerativeAIError

from app.api import rag
from app.main import app

client = TestClient(app)


def test_retrieve_response_has_expected_structure():
    result = [rag.RetrievedChunk(
        text="FastAPI is a Python web framework.",
        source="app/docs/python.txt",
        chunk_index=1,
        score=0.82,
    )]
    with patch("app.api.rag.retrieve_chunks", return_value=result) as retrieve:
        response = client.post(
            "/api/v1/rag/retrieve",
            json={"query": "  Build an API with Python  ", "top_k": 3},
        )

    retrieve.assert_called_once_with("Build an API with Python", 3)
    assert response.status_code == 200
    assert response.json() == [{
        "text": "FastAPI is a Python web framework.",
        "source": "app/docs/python.txt",
        "chunk_index": 1,
        "score": 0.82,
    }]


def test_blank_and_whitespace_queries_are_rejected():
    for query in ("", "   ", "\t\n"):
        response = client.post("/api/v1/rag/retrieve", json={"query": query})
        assert response.status_code == 422


def test_no_match_returns_empty_list_and_applies_relevance_cutoff(monkeypatch):
    connection = Mock()
    connection.__enter__ = Mock(return_value=connection)
    connection.__exit__ = Mock(return_value=False)
    connection.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr(rag.psycopg, "connect", Mock(return_value=connection))
    monkeypatch.setattr(rag, "register_vector", Mock())
    monkeypatch.setattr(rag, "_embeddings", lambda _task: Mock(embed_query=lambda _query: [0.0, 1.0]))

    assert rag.retrieve_chunks("unrelated question") == []
    sql = connection.execute.call_args.args[0]
    params = connection.execute.call_args.args[1]
    assert "WHERE 1 - (embedding <=> %s) >= %s" in sql
    assert params[2] == rag.MIN_RELEVANCE_SCORE
    with patch("app.api.rag.retrieve_chunks", return_value=[]):
        response = client.post(
            "/api/v1/rag/retrieve", json={"query": "unrelated question"}
        )
    assert response.status_code == 200
    assert response.json() == []


def test_embedding_failure_is_returned_as_service_unavailable(monkeypatch):
    monkeypatch.setattr(
        rag,
        "_embeddings",
        Mock(side_effect=GoogleGenerativeAIError("provider unavailable")),
    )
    response = client.post(
        "/api/v1/rag/retrieve", json={"query": "Python API"}
    )
    assert response.status_code == 503
    assert response.json() == {
        "detail": "RAG storage or embedding service is unavailable"
    }


def test_database_failure_is_returned_as_service_unavailable(monkeypatch):
    monkeypatch.setattr(
        rag,
        "_embeddings",
        lambda _task: Mock(embed_query=lambda _query: [0.0, 1.0]),
    )
    monkeypatch.setattr(
        rag.psycopg,
        "connect",
        Mock(side_effect=psycopg.OperationalError("database unavailable")),
    )
    response = client.post(
        "/api/v1/rag/retrieve", json={"query": "Python API"}
    )
    assert response.status_code == 503
    assert response.json() == {
        "detail": "RAG storage or embedding service is unavailable"
    }
