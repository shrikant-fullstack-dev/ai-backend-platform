from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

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


def test_chat():
    with patch("app.api.chat.get_chat_model") as model:
        model.return_value.ainvoke = AsyncMock(return_value=AIMessage(content="Hi!"))
        response = client.post("/chat", json={"input": "Hello!"})
        model.return_value.ainvoke.assert_awaited_once_with("Hello!")
    assert response.status_code == 200
    assert response.json() == {"response": "Hi!"}
