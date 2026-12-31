# ai-backend-platform
A production-oriented AI backend platform demonstrating LLM integration, RAG pipelines, AI agents, streaming, asynchronous processing, and scalable backend architecture using Python, FastAPI, LangChain and LangGraph.

## Run the API

Install the dependencies and start the development server from the project root:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

## Index and retrieve the sample document

RAG uses PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension. You do not need to install PostgreSQL directly: `docker compose up -d db` starts a local pgvector database using `compose.yaml`. Add `DATABASE_URL=postgresql://postgres:postgres@localhost:5432/ai_backend` and your `GEMINI_API_KEY` to `.env`. You can also point `DATABASE_URL` to a hosted PostgreSQL database with pgvector enabled.

Index (or refresh) the chunks from `app/docs/python.txt`:

```bash
python -m app.api.rag --ingest
```

The command is safe to repeat: it updates the sample document's existing chunks. Start the API and retrieve the top matches:

```bash
uvicorn app.main:app --reload
curl -X POST http://127.0.0.1:8000/api/v1/rag/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"How do I build an API with Python?","top_k":3}'
```

The response contains chunk text, source path, chunk index, and cosine similarity score.

Run the RAG unit checks with:

```bash
python -m pytest -q
```

After restarting the PostgreSQL service, run the live persistence and retrieval
checks (requires the database and Gemini API key configured in `.env`):

```bash
docker compose restart db
```

In PowerShell, run the live persistence and retrieval checks (requires the
database and Gemini API key configured in `.env`):

```powershell
$env:RUN_RAG_INTEGRATION = "1"
.\.venv\Scripts\python.exe -m pytest -q tests/test_rag_integration.py
```

The integration checks verify persisted vector dimensions and source metadata,
retrieve the existing Python document, and confirm that a query below the
relevance threshold returns an empty list.

## Stream chat responses

Send a JSON request to `POST /api/v1/chat/stream` to receive server-sent events.
Each generated text chunk is sent as a `data` event containing a `response` value.
If the provider fails after streaming begins, the response ends with an `error` event.

```bash
curl -N http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello!"}'
```
