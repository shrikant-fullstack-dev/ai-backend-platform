# ai-backend-platform
A production-oriented AI backend platform demonstrating LLM integration, RAG pipelines, AI agents, streaming, asynchronous processing, and scalable backend architecture using Python, FastAPI, LangChain and LangGraph.

## Run the API

Install the dependencies and start the development server from the project root:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`, with interactive documentation at `http://127.0.0.1:8000/docs`.

## Stream chat responses

Send a JSON request to `POST /api/v1/chat/stream` to receive server-sent events.
Each generated text chunk is sent as a `data` event containing a `response` value.
If the provider fails after streaming begins, the response ends with an `error` event.

```bash
curl -N http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello!"}'
```
