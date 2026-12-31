"""Persist the sample document's chunks and retrieve them with pgvector.

Set DATABASE_URL to a PostgreSQL connection string with the pgvector extension
available, then run ``python -m app.api.rag --ingest`` to index the sample.
"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector import Vector
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field, field_validator

load_dotenv()

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])
SAMPLE_DOCUMENT = Path(__file__).resolve().parents[1] / "docs" / "python.txt"
TABLE = "rag_chunks"
EMBEDDING_DIMENSIONS = 3072
MIN_RELEVANCE_SCORE = 0.55


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class RetrievedChunk(BaseModel):
    text: str
    source: str
    chunk_index: int
    score: float


def _database_url() -> str:
    value = os.getenv("DATABASE_URL")
    if not value:
        raise RuntimeError("Set DATABASE_URL to a PostgreSQL connection string.")
    return value


def _embeddings(task_type: str) -> GoogleGenerativeAIEmbeddings:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY to generate embeddings.")
    return GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001", google_api_key=api_key, task_type=task_type
    )


def _chunks() -> list[Document]:
    document = Document(
        page_content=SAMPLE_DOCUMENT.read_text(encoding="utf-8"),
        metadata={"source": str(SAMPLE_DOCUMENT)},
    )
    return RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=20
    ).split_documents([document])


def ingest_sample_document() -> int:
    """Create the vector table and upsert all chunks from the sample document."""
    chunks = _chunks()
    vectors = _embeddings("RETRIEVAL_DOCUMENT").embed_documents(
        [chunk.page_content for chunk in chunks]
    )
    if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
        raise RuntimeError(f"Expected {EMBEDDING_DIMENSIONS}-dimension embeddings.")

    with psycopg.connect(_database_url()) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # Registration looks up the extension's vector type, so it must run
        # after CREATE EXTENSION has made that type available in this database.
        register_vector(connection)
        connection.execute(
            f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                id BIGSERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                embedding VECTOR({EMBEDDING_DIMENSIONS}) NOT NULL,
                UNIQUE (source, chunk_index)
            )"""
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            connection.execute(
                f"""INSERT INTO {TABLE}
                    (source, chunk_index, content, metadata, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (source, chunk_index) DO UPDATE SET
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding""",
                (chunk.metadata["source"], index, chunk.page_content,
                 psycopg.types.json.Jsonb(chunk.metadata), Vector(vector)),
            )
    return len(chunks)


def retrieve_chunks(query: str, top_k: int = 5) -> list[RetrievedChunk]:
    vector = _embeddings("RETRIEVAL_QUERY").embed_query(query)
    with psycopg.connect(_database_url()) as connection:
        register_vector(connection)
        rows = connection.execute(
            f"""SELECT content, source, chunk_index,
                       1 - (embedding <=> %s) AS score
                FROM {TABLE}
                WHERE 1 - (embedding <=> %s) >= %s
                ORDER BY embedding <=> %s
                LIMIT %s""",
            (Vector(vector), Vector(vector), MIN_RELEVANCE_SCORE,
             Vector(vector), top_k),
        ).fetchall()
    return [
        RetrievedChunk(text=row[0], source=row[1], chunk_index=row[2], score=float(row[3]))
        for row in rows
    ]


@router.post("/retrieve", response_model=list[RetrievedChunk])
def retrieve(request: RetrievalRequest) -> list[RetrievedChunk]:
    try:
        return retrieve_chunks(request.query, request.top_k)
    except (RuntimeError, psycopg.Error, GoogleGenerativeAIError) as exc:
        raise HTTPException(status_code=503, detail="RAG storage or embedding service is unavailable") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Index the sample document in pgvector")
    parser.add_argument("--ingest", action="store_true", help="persist sample document chunks")
    args = parser.parse_args()
    if not args.ingest:
        parser.error("pass --ingest")
    print(f"Persisted {ingest_sample_document()} chunks from {SAMPLE_DOCUMENT}")
