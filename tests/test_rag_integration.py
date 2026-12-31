"""Opt-in checks against the persistent pgvector database and Gemini."""

import os

import psycopg
import pytest
from fastapi.testclient import TestClient
from pgvector.psycopg import register_vector

from app.api import rag
from app.main import app

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_RAG_INTEGRATION") != "1",
        reason="set RUN_RAG_INTEGRATION=1 to use PostgreSQL and Gemini",
    ),
]


def test_existing_python_document_is_retrievable_after_database_restart():
    source = str(rag.SAMPLE_DOCUMENT)
    with psycopg.connect(rag._database_url()) as connection:
        register_vector(connection)
        persisted = connection.execute(
            f"""SELECT count(*), min(vector_dims(embedding)), max(vector_dims(embedding)),
                       bool_and(metadata->>'source' = source)
                FROM {rag.TABLE} WHERE source = %s""",
            (source,),
        ).fetchone()

    assert persisted[0] > 0, "sample document chunks were not found after restart"
    assert persisted[1:3] == (rag.EMBEDDING_DIMENSIONS, rag.EMBEDDING_DIMENSIONS)
    assert persisted[3] is True, "source metadata did not survive the database restart"

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/retrieve",
            json={"query": "How do I build an API with Python?", "top_k": 3},
        )

    assert response.status_code == 200, response.text
    results = response.json()
    assert results, "the Python document was not retrieved"
    assert all(set(item) == {"text", "source", "chunk_index", "score"} for item in results)
    assert any(item["source"] == source for item in results)
    assert all(0 <= item["chunk_index"] < persisted[0] for item in results)
    assert all(item["score"] >= rag.MIN_RELEVANCE_SCORE for item in results)


def test_unrelated_query_returns_no_matches():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/rag/retrieve",
            json={"query": "A recipe for chocolate cake frosting", "top_k": 3},
        )

    assert response.status_code == 200, response.text
    assert response.json() == []
