from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from app.main import app

client = TestClient(app)


def test_default_chat_model(monkeypatch):
    from app.api.chat import get_chat_model

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert get_chat_model.__wrapped__().model.removeprefix("models/") == "gemini-3.1-flash-lite"


def test_chat_in_docs():
    schema = client.get("/openapi.json").json()
    assert "post" in schema["paths"]["/chat"]
    assert "post" in schema["paths"]["/api/v1/chat/stream"]


def test_chat():
    with patch("app.api.chat.get_chat_model") as model:
        model.return_value.ainvoke = AsyncMock(return_value=AIMessage(content="Hi!"))
        response = client.post("/chat", json={"input": "Hello!"})
        model.return_value.ainvoke.assert_awaited_once_with("Hello!")
    assert response.status_code == 200
    assert response.json() == {"response": "Hi!"}


def test_stream_chat_returns_incremental_sse_chunks():
    class Model:
        async def astream(self, prompt):
            assert prompt == "Hello!"
            yield AIMessageChunk(content="Hel")
            yield AIMessageChunk(content="lo!")

    with patch("app.api.chat.get_chat_model", return_value=Model()):
        response = client.post("/api/v1/chat/stream", json={"input": "Hello!"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'data: {"response": "Hel"}\n\n'
        'data: {"response": "lo!"}\n\n'
    )


def test_stream_chat_reports_provider_failure_before_streaming():
    with patch(
        "app.api.chat.get_chat_model",
        side_effect=HTTPException(status_code=503, detail="Provider is unavailable"),
    ):
        response = client.post("/api/v1/chat/stream", json={"input": "Hello!"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Provider is unavailable"}


def test_stream_chat_reports_failure_before_first_chunk():
    class Model:
        async def astream(self, prompt):
            if prompt == "Hello!":
                raise RuntimeError("provider details")
            yield AIMessageChunk(content="unreachable")

    with patch("app.api.chat.get_chat_model", return_value=Model()):
        response = client.post("/api/v1/chat/stream", json={"input": "Hello!"})

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Chat provider failed before streaming started"
    }


def test_stream_chat_sends_error_event_after_partial_response():
    class Model:
        async def astream(self, prompt):
            yield AIMessageChunk(content="Partial")
            raise RuntimeError("provider details")

    with patch("app.api.chat.get_chat_model", return_value=Model()):
        response = client.post("/api/v1/chat/stream", json={"input": "Hello!"})

    assert response.status_code == 200
    assert response.text == (
        'data: {"response": "Partial"}\n\n'
        "event: error\n"
        'data: {"error": "Chat provider failed while streaming"}\n\n'
    )
